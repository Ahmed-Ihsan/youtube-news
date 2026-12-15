#!/usr/bin/env python3
"""واجهة ويب محلية لـ latest.py — بدون مكتبات خارجية.

    python3 server.py                      # http://127.0.0.1:8765 (من config.toml)
    python3 server.py 9000 --open          # منفذ آخر وفتح المتصفح
    python3 server.py --log-level DEBUG --log-format json
    python3 server.py --print-config       # يعرض الإعداد النهائي ثم يخرج
"""
import argparse, json, logging, re, signal, sys, threading, time, webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import ai
import cluster
import config
import llm
import rag
import digest
import db
import latest
import logsetup
import mute
import summarize
import titlenlp

log = logging.getLogger("tally.server")
http_log = logging.getLogger("tally.http")

WEB = config.ROOT / "web"
ENTRY_RE = re.compile(r"^(@[\w.\-]{1,100}|UC[\w-]{22}|https://(www\.)?youtube\.com/[\w@./\-]{1,150})$")

SEEN_FILE = config.ROOT / ".seen.json"
SEEN_TTL = 180 * 86400   # ننسى المشاهَد بعد ~6 أشهر (خرج من نافذة RSS منذ زمن)
VID_RE = re.compile(r"^[\w-]{11}$")
MUTE_FILE = config.ROOT / ".mute.json"

lock = threading.Lock()
fetch_lock = threading.Lock()
ids = {}
seen = {}   # video_id -> وقت التعليم (ثوانٍ)
muted = dict(mute.EMPTY)   # {"words": [...], "channels": [...]}


def load_seen():
    try:
        raw = json.loads(SEEN_FILE.read_text())
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as ex:
        log.warning("ignoring unreadable seen file", extra={"error": str(ex)})
        return {}
    cut = time.time() - SEEN_TTL
    return {k: t for k, t in raw.items() if isinstance(t, (int, float)) and t >= cut and VID_RE.match(k)}


def save_seen():
    """يُستدعى والقفل ممسوك. كتابة ذرّية كما في save_ids."""
    try:
        tmp = SEEN_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(seen))
        tmp.replace(SEEN_FILE)
    except OSError as ex:
        log.warning("could not save seen file", extra={"error": str(ex)})


def mark_seen(vids, value):
    with lock:
        for v in vids:
            if value:
                seen.setdefault(v, time.time())
            else:
                seen.pop(v, None)
        save_seen()


def read_entries():
    path = config.current().channels_file
    return latest.read_channels(path) if path.exists() else []


def refresh_entry(entry, fetch=True):
    """يحدّث قناة في القاعدة إن كانت أقدم من cache_ttl، ويعيد {entry, id, name, error?}.
    fetch=False: لا شبكة أبداً، نكتفي بما في القاعدة (للتحميل الفوري)."""
    cfg = config.current()
    t0 = time.perf_counter()
    cid, name = None, entry
    try:
        if fetch:
            cid = latest.resolve(entry, ids)
        else:
            with lock:
                cid = ids.get(entry)
            if not cid:
                return {"entry": entry, "name": entry}
        st = db.get_state(cid)
        name = (st or {}).get("name") or entry
        if fetch and not (st and time.time() - st["fetched_at"] < cfg.cache_ttl):
            vids = latest.feed(cid, cfg.per_channel)
            name = vids[0]["channel"] if vids else name
            db.save_fetch(cid, name, vids)
            log.info("channel fetched", extra={"entry": entry, "count": len(vids),
                                               "ms": round((time.perf_counter() - t0) * 1000)})
        else:
            log.debug("db hit", extra={"entry": entry})
        return {"entry": entry, "id": cid, "name": name}
    except HTTPError as ex:
        msg = "Channel not found. Check the handle or link." if ex.code == 404 else f"YouTube answered {ex.code}."
        log.warning("channel failed", extra={"entry": entry, "http_status": ex.code})
    except Exception as ex:
        msg = f"Could not load this channel ({type(ex).__name__})."
        log.warning("channel failed", extra={"entry": entry, "error": f"{type(ex).__name__}: {ex}"})
        log.debug("details", exc_info=True)
    # فشل الجلب: ما في القاعدة من تاريخ هذه القناة يبقى ظاهراً
    res = {"entry": entry, "name": name, "error": msg}
    if cid:
        res["id"] = cid
    return res


def attach_facts(videos, cfg):
    """يرفق facts التحليل بكل فيديو ويعيد حقل nlp للاستجابة. أي فشل يُسجَّل ولا يُسقط القائمة (ميزة إضافية)."""
    if not cfg.nlp_enabled:
        return {"enabled": False}
    try:
        facts = titlenlp.ensure_facts([v["id"] for v in videos], rules=titlenlp.get_rules(cfg.nlp_rules))
    except titlenlp.RulesError as ex:
        log.error("title rules unusable: %s", ex)
        facts = None
    except Exception:
        log.exception("title analysis failed")
        facts = None
    if facts is None:
        for v in videos:
            v.pop("facts", None)
        return {"enabled": False}
    for v in videos:
        if facts.get(v["id"]):
            v["facts"] = facts[v["id"]]
    return {"enabled": True, "clickbait_threshold": cfg.nlp_clickbait_threshold}


_stories_memo = {"key": None, "value": None}


def cached_stories(videos, vecs, cfg):
    """TF-IDF + المعنى. التجميع يكلّف ثوانٍ على آلاف الفيديوهات ولا يتغير ما لم تتغير العناوين أو التضمينات،
    فنحفظ آخر نتيجة بمفتاح من (المعرّف، العنوان) لكل فيديو وعدد المتجهات والعتبة."""
    # المتجهات تُعاد حسابها (ترجمة تصل بعد التضمين الأول) دون تغيّر عددها: نضيف بصمة محتوى رخيصة
    vsig = round(sum(float(x[:3].sum()) for x in vecs.values()), 5) if vecs else 0.0
    key = (hash(tuple((v["id"], v["title"]) for v in videos)), len(vecs), vsig, cfg.ai_semantic_threshold)
    with lock:
        if _stories_memo["key"] == key:
            return _stories_memo["value"]
    found = cluster.stories(videos)
    if vecs:
        try:
            found = cluster.semantic_stories(videos, vecs, found, cfg.ai_semantic_threshold)
        except Exception:   # المعنى تحسين فوق TF-IDF: فشله يُبقي نتيجة TF-IDF
            log.exception("semantic clustering failed")
    with lock:
        _stories_memo.update(key=key, value=found)
    return found


def collect(fetch=True):
    """fetch=False يعيد ما في القاعدة فوراً بلا أي طلب شبكة (يظهر قبل اكتمال التحديث)."""
    cfg = config.current()
    t0 = time.perf_counter()
    items, dup = [], set()
    for c in read_entries():
        if c["entry"].lower() not in dup:   # نفس القناة في قسمين: الأول يغلب
            dup.add(c["entry"].lower())
            items.append(c)
    if fetch:
        with fetch_lock:   # تحديثان متزامنان (تلقائي + يدوي) لا يجلبان القنوات مرتين
            with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
                results = list(ex.map(lambda c: refresh_entry(c["entry"]), items))
        with lock:
            latest.save_ids(cfg.ids_cache, ids)
    else:
        results = [refresh_entry(c["entry"], fetch=False) for c in items]

    cutoff = time.time() - cfg.retention_days * 86400
    if fetch:
        db.prune(cutoff)
    section_of = {}
    for c, r in zip(items, results):
        if r.get("id"):
            section_of.setdefault(r["id"], c["section"])
    # الوصف يبقى في الخادم (للتلخيص) ولا يُرسل للمتصفح
    videos = [{**v, "section": section_of[v["channel_id"]]} for v in db.videos_since(cutoff)
              if v["channel_id"] in section_of]
    channels = []
    for c, r in zip(items, results):
        ch = {k: r[k] for k in ("entry", "id", "name", "error") if k in r}
        if c["label"] and ("error" in r or "id" not in r):
            ch["name"] = c["label"]
        channels.append({**ch, "section": c["section"]})
    nlp = attach_facts(videos, cfg)
    enrich = ai.annotate(videos, cfg)   # قراءة من القاعدة فقط: ترجمة/تصنيف/تضمين/اهتمام جاهزة سلفاً
    try:
        found = cached_stories(videos, enrich["vecs"], cfg)
        story_of = {i: sid for sid, members in found.items() for i in members}
    except Exception:   # التجميع ميزة إضافية: لا نُسقط القائمة بسببه
        log.exception("clustering failed")
        story_of = {}
    for v in videos:   # "Echo" لفيديو من القصة نفسها تغطية متزامنة لا تكرار
        e = (v.get("ai") or {}).get("echo")
        if e and story_of.get(v["id"]) and story_of.get(e["id"]) == story_of[v["id"]]:
            del v["ai"]["echo"]
    ai.schedule(videos)
    with lock:
        rules = dict(muted)
    is_muted = mute.matcher(rules)
    for v in videos:
        if v["id"] in story_of:
            v["story"] = story_of[v["id"]]
        why = is_muted(v)
        if why:
            v["muted"] = why
    sections = list(dict.fromkeys(c["section"] for c in items))
    failed = sum(1 for r in results if "error" in r)
    log.info("collected", extra={"channels": len(results), "sections": len(sections), "failed": failed,
                                 "videos": len(videos), "stories": len(set(story_of.values())),
                                 "fetched": fetch, "ms": round((time.perf_counter() - t0) * 1000)})
    with lock:
        seen_ids = list(seen)
    updated = time.time()
    if not fetch:   # آخر جلب فعلي بدل الآن
        sts = db.states(r["id"] for r in results if r.get("id"))
        updated = max((s["fetched_at"] for s in sts.values()), default=0.0)
    return {"updated": updated, "cached": not fetch, "sections": sections, "channels": channels,
            "videos": videos, "seen": seen_ids, "mute": rules, "summaries": summarize.all_done(), "nlp": nlp,
            "ai": enrich["meta"],
            "insights": ai.cached_insights([x["id"] for x in videos]) if enrich["meta"].get("enabled") else {}}


def find_video(vid):
    return db.get_video(vid) or {}


SECTION_RE = re.compile(r"^[^\[\]\n#]{1,40}$")


def add_entry(entry, section, label=""):
    """يضيف قناة تحت قسم. يقبل @handle أو UC... أو رابط، أو اسم القناة (يُبحث عنه). يعيد رسالة خطأ أو None."""
    path = config.current().channels_file
    section = (section or "Unsorted").strip()
    if not SECTION_RE.match(section):
        return "Section names must be 1-40 characters, without [ ] or #."
    if not ENTRY_RE.match(entry):
        if len(entry) > 80 or "\n" in entry:
            return "Use a @handle, a channel ID starting with UC, or a youtube.com link."
        try:  # اسم عادي: نبحث عنه ونقبل فقط التطابق الواضح
            hit = latest.find_channel(entry)
        except Exception:
            log.warning("channel search failed", extra={"query": entry}, exc_info=True)
            return "Could not search YouTube right now. Try the @handle instead."
        if not hit or hit[2] == "weak":
            return f"No channel named “{entry}” found. Try its @handle."
        entry, label = hit[0], hit[1]
    if entry.lower() in (c["entry"].lower() for c in read_entries()):
        return "This channel is already in the list."
    # نتحقق قبل الكتابة: معرّف غير موجود أو رابط خاطئ لا يُضاف ثم يفشل عند كل تحديث
    try:
        with lock:
            cache = dict(ids)
        cid = latest.resolve(entry, cache)
        vids = latest.feed(cid, 1)
    except HTTPError as ex:
        if ex.code == 404:
            return "Channel not found. Check the handle or link."
        log.warning("channel check failed", extra={"entry": entry, "http_status": ex.code})
        return f"YouTube answered {ex.code}. Try again later."
    except ValueError:
        return "Channel not found. Check the handle or link."
    except Exception as ex:
        log.warning("channel check failed", extra={"entry": entry, "error": f"{type(ex).__name__}: {ex}"})
        return "Could not reach YouTube to check this channel. Try again."
    with lock:
        known = {ids.get(c["entry"]) for c in read_entries()}
        ids[entry] = cid
    if cid in known:   # نفس القناة مكتوبة بصيغة أخرى (@handle مقابل UC... أو رابط)
        return "This channel is already in the list."
    if not label and vids:
        label = vids[0]["channel"]
    label = " ".join(str(label).replace("#", " ").split())[:80]
    new = f"{entry}  # {label}" if label else entry
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    header = next((i for i, l in enumerate(lines) if l.strip().lower() == f"[{section.lower()}]"), None)
    if header is None:
        lines += ["", f"[{section}]", new]
    else:  # بعد آخر سطر غير فارغ في القسم
        end = header + 1
        while end < len(lines) and not re.fullmatch(r"\[.+\]", lines[end].strip()):
            end += 1
        while end > header + 1 and not lines[end - 1].strip():
            end -= 1
        lines.insert(end, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("channel added", extra={"entry": entry, "section": section})
    return None


def remove_entry(entry):
    path = config.current().channels_file
    lines = path.read_text(encoding="utf-8").splitlines()
    keep = [l for l in lines if l.strip().startswith("[") or l.strip().startswith("#") or
            l.split("#")[0].strip() != entry]
    path.write_text("\n".join(keep) + "\n", encoding="utf-8")
    log.info("channel removed", extra={"entry": entry})


class Handler(BaseHTTPRequestHandler):
    # ---- تسجيل الطلبات ----
    def handle_one_request(self):
        self._t0 = time.perf_counter()
        super().handle_one_request()

    def log_request(self, code="-", size="-"):
        ms = round((time.perf_counter() - getattr(self, "_t0", time.perf_counter())) * 1000)
        http_log.info("%s %s -> %s", self.command, self.path, code, extra={"ms": ms})

    def log_message(self, fmt, *args):  # أخطاء البروتوكول (طلب تالف...)
        http_log.warning(fmt % args if args else fmt, extra={"client": self.client_address[0]})

    # ---- أمان ----
    def safe(self):
        # يمنع مواقع أخرى من استدعاء الخادم المحلي (CSRF / DNS rebinding)
        host = (self.headers.get("Host") or "").split(":")[0]
        origin = self.headers.get("Origin")
        # يُقبل أيضاً العنوان الذي يستمع عليه الخادم (مثل IP الشبكة المحلية عند --host)
        allowed = {"127.0.0.1", "localhost", config.current().host}
        ok = host in allowed and (not origin or urlparse(origin).netloc == self.headers.get("Host"))
        if not ok:
            http_log.warning("request rejected", extra={"host": host, "origin": origin})
        return ok

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def guarded(self, fn):
        if not self.safe():
            return self.send(403, {"error": "forbidden"})
        try:
            fn()
        except Exception:
            log.exception("unhandled error", extra={"path": self.path})
            try:
                self.send(500, {"error": "Something went wrong. Check the server log."})
            except Exception:
                pass

    # ---- المسارات ----
    def do_GET(self):
        self.guarded(self._get)

    def do_POST(self):
        self.guarded(self._post)

    def do_DELETE(self):
        self.guarded(self._delete)

    def _get(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self.send(200, (WEB / "index.html").read_bytes(), "text/html")
        if path == "/digest":
            f = digest.latest_file(config.current())
            if not f:
                return self.send(404, "No digest yet. Press “Build digest” in Tally, or run: python3 digest.py".encode(),
                                 "text/plain")
            return self.send(200, f.read_bytes(), "text/html")
        if path == "/api/digest":
            return self.send(200, {"running": digest_running.locked(),
                                   "latest": digest.latest_file(config.current()) is not None})
        if path == "/api/videos":
            cached = (parse_qs(urlparse(self.path).query).get("cached") or [""])[0] == "1"
            return self.send(200, collect(fetch=not cached))
        if path == "/api/summary":
            want = [i for i in (parse_qs(urlparse(self.path).query).get("ids") or [""])[0].split(",")
                    if summarize.KEY_RE.match(i)][:50]
            return self.send(200, summarize.status(want))
        if path == "/api/insights":
            want = [i for i in (parse_qs(urlparse(self.path).query).get("ids") or [""])[0].split(",")
                    if VID_RE.match(i)][:50]
            return self.send(200, ai.insights_status(want))
        if path == "/api/ai":
            return self.send(200, {"enabled": ai.enabled(), **ai.status()})
        self.send(404, {"error": "not found"})

    def _json_body(self, limit=4096):
        n = max(0, int(self.headers.get("Content-Length") or 0))
        return json.loads(self.rfile.read(min(n, limit)))

    def _post(self):
        path = urlparse(self.path).path
        if path == "/api/insights":
            try:
                body = self._json_body()
                vid = str(body["id"])
                if not VID_RE.match(vid):
                    raise ValueError("bad id")
            except Exception:
                return self.send(400, {"error": "Send {\"id\": \"<video id>\"}."})
            if not ai.enabled():
                return self.send(400, {"error": "The local AI layer is disabled (ai.enabled = 0)."})
            ai.enqueue_insights(vid, refresh=bool(body.get("refresh")))
            return self.send(200, ai.insights_status([vid]).get(vid, {"state": "queued"}))
        if path == "/api/event":
            try:
                body = self._json_body()
                vid, action = str(body["id"]), str(body["action"])
                if not VID_RE.match(vid) or action not in ("open", "like", "dislike"):
                    raise ValueError("bad event")
            except Exception:
                return self.send(400, {"error": "Send {\"id\": \"<video id>\", \"action\": \"open|like|dislike\"}."})
            if db.get_video(vid):
                db.event_add(vid, action)
            return self.send(200, {"ok": True})
        if path == "/api/ask":
            try:
                q = str(self._json_body()["q"])
            except Exception:
                return self.send(400, {"error": "Send {\"q\": \"your question\"}."})
            if not ai.enabled():
                return self.send(400, {"error": "The local AI layer is disabled (ai.enabled = 0)."})
            try:
                return self.send(200, rag.ask(q))
            except llm.LLMError as ex:
                return self.send(503 if "Ollama" in str(ex) or ex.missing else 400, {"error": str(ex)})
        if path == "/api/digest":
            if digest_running.locked():
                return self.send(200, {"state": "running"})
            threading.Thread(target=lambda: self._digest_job(), daemon=True).start()
            return self.send(200, {"state": "started"})
        if path == "/api/summary":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 2048)))
                story = body.get("story")
                if story is not None:
                    story = str(story)
                    ids = [str(i) for i in body["ids"]][:12]
                    if not summarize.VID_RE.match(story) or not all(summarize.VID_RE.match(i) for i in ids):
                        raise ValueError("bad id")
                else:
                    vid = str(body["id"])
                    if not summarize.VID_RE.match(vid):
                        raise ValueError("bad id")
            except Exception:
                return self.send(400, {"error": "Send {\"id\": \"<video id>\"} or {\"story\": \"<id>\", \"ids\": [\"<video id>\", ...]}."})
            if story is not None:
                # بيانات الأعضاء من القاعدة (لا نثق بعناوين المتصفح)، بترتيب الأقدم أولاً كما أُرسلت
                members = [m for m in map(db.get_video, ids) if m]
                if len(members) < 2:
                    return self.send(400, {"error": "This story's videos are no longer in the database."})
                summarize.enqueue_story(story, members, refresh=bool(body.get("refresh")))
                key = "story:" + story
                return self.send(200, summarize.status([key]).get(key, {"state": "queued"}))
            v = find_video(vid)
            summarize.enqueue(vid, v.get("title", ""), v.get("channel", ""), v.get("description", ""))
            return self.send(200, summarize.status([vid]).get(vid, {"state": "queued"}))
        if path == "/api/seen":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 16384)))
                vids = [str(i) for i in body["ids"]][:500]
                value = bool(body.get("seen", True))
                if not all(VID_RE.match(i) for i in vids):
                    raise ValueError("bad id")
            except Exception:
                return self.send(400, {"error": "Send a JSON body like {\"ids\": [\"<video id>\"], \"seen\": true}."})
            mark_seen(vids, value)
            return self.send(200, {"ok": True})
        if path == "/api/mute":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                rules = mute.clean(json.loads(self.rfile.read(min(n, 32768))))
            except Exception:
                return self.send(400, {"error": "Send a JSON body like {\"words\": [\"GTA\"], \"channels\": [\"UC...\"]}."})
            with lock:
                muted.clear()
                muted.update(rules)
                try:
                    mute.save(MUTE_FILE, rules)
                except OSError as ex:
                    log.warning("could not save mute file", extra={"error": str(ex)})
            log.info("mute list updated", extra={"words": len(rules["words"]), "channels": len(rules["channels"])})
            return self.send(200, rules)
        if path != "/api/channels":
            return self.send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 2048)))
            entry, section = str(body["entry"]).strip(), str(body.get("section") or "")
        except Exception:
            return self.send(400, {"error": "Send a JSON body like {\"entry\": \"@handle\", \"section\": \"AI\"}."})
        err = add_entry(entry, section)
        self.send(400 if err else 200, {"error": err} if err else {"ok": True})

    @staticmethod
    def _digest_job():
        try:
            run_digest()
        except Exception:
            log.exception("digest failed")

    def _delete(self):
        u = urlparse(self.path)
        if u.path != "/api/channels":
            return self.send(404, {"error": "not found"})
        remove_entry((parse_qs(u.query).get("entry") or [""])[0])
        self.send(200, {"ok": True})


def parse_args():
    ap = argparse.ArgumentParser(description="Tally: local web UI for the latest YouTube uploads.")
    ap.add_argument("port", nargs="?", type=int, help="port (default from config)")
    ap.add_argument("--host")
    ap.add_argument("--config", help="path to a config TOML file")
    ap.add_argument("--log-level", type=str.upper, choices=config.LOG_LEVELS)
    ap.add_argument("--log-format", choices=config.LOG_FORMATS)
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--print-config", action="store_true", help="show the final settings and exit")
    return ap.parse_args()


def init(cfg, with_worker=True):
    """تهيئة الحالة المشتركة (الخادم وdigest.py): معرّفات القنوات، المشاهَد، القاعدة، الملخصات."""
    ids.update(latest.load_ids(cfg.ids_cache))
    seen.update(load_seen())
    muted.update(mute.load(MUTE_FILE))
    db.open_db(cfg.db)
    log.info("database ready", extra=db.stats())
    if with_worker:
        summarize.start()
        ai.start()
    else:
        summarize.load()


digest_running = threading.Lock()


def run_digest():
    """يبني النشرة الآن. يعيد False إن كانت نشرة أخرى قيد البناء."""
    if not digest_running.acquire(blocking=False):
        return False
    try:
        digest.run(collect)
    finally:
        digest_running.release()
    return True


def main():
    a = parse_args()
    overrides = {k: v for k, v in {"port": a.port, "host": a.host,
                                   "log_level": a.log_level, "log_format": a.log_format}.items() if v is not None}
    try:
        cfg = config.load(a.config, overrides)
    except config.ConfigError as ex:
        sys.exit(f"Config error: {ex}")
    if a.print_config:
        print(json.dumps(config.as_dict(cfg), indent=2))
        return

    logsetup.setup(cfg)
    init(cfg)
    if cfg.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("listening beyond loopback; requests with other Host headers are rejected", extra={"host": cfg.host})

    try:
        srv = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    except OSError as ex:
        log.error("cannot bind", extra={"host": cfg.host, "port": cfg.port, "error": str(ex)})
        sys.exit(1)
    url = f"http://{cfg.host}:{cfg.port}"
    log.info("Tally started", extra={"url": url, "log_level": cfg.log_level, "log_file": str(cfg.log_file or "-")})
    if a.open:
        webbrowser.open(url)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # إيقاف نظيف عند kill
    stop_sched = digest.start_scheduler(run_digest)
    try:
        srv.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        stop_sched.set()
        srv.server_close()
        db.close()
        log.info("Tally stopped")


if __name__ == "__main__":
    main()
