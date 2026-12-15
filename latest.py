#!/usr/bin/env python3
"""أحدث فيديوهات قنوات يوتيوب — بدون API وبدون تسجيل دخول (عبر RSS). مكتبات بايثون القياسية فقط.

الاستخدام:
    python3 latest.py                 # يقرأ channels.txt
    python3 latest.py -n 3 -t 30      # 3 فيديوهات لكل قناة، الإجمالي 30
    python3 latest.py --hours 24      # آخر 24 ساعة فقط
    python3 latest.py --json          # إخراج JSON
    python3 latest.py -v              # تفاصيل التسجيل (DEBUG)
الإعدادات من config.toml / TALLY_* / --config (انظر config.py).
"""
import argparse, json, logging, re, sys, time, urllib.parse, urllib.request, zlib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

import config
import logsetup

HERE = config.ROOT
log = logging.getLogger("tally.latest")
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en", "Accept-Encoding": "gzip",
           "Cookie": "CONSENT=YES+1; SOCS=CAI"}
NS = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015",
      "m": "http://search.yahoo.com/mrss/"}


def _stream(url, timeout, size=65536):
    """أجزاء الاستجابة بعد فكّ gzip أثناء التدفق (الضغط يقلّل الحجم 2-5 أضعاف، ويمكن التوقف مبكرًا)."""
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS) if r.headers.get("Content-Encoding") == "gzip" else None
        while True:
            chunk = r.read(size)
            if not chunk:
                break
            yield d.decompress(chunk) if d else chunk
        tail = d.flush() if d else b""
        if tail:
            yield tail


def get(url, timeout=None):
    timeout = timeout or config.current().http_timeout
    t0 = time.perf_counter()
    body = b"".join(_stream(url, timeout)).decode("utf-8", "replace")
    log.debug("GET %s", url, extra={"bytes": len(body), "ms": round((time.perf_counter() - t0) * 1000)})
    return body


def resolve(entry, cache):
    """يحوّل (UC... | @handle | رابط) إلى channel_id، مع تخزين مؤقت."""
    entry = entry.strip()
    if entry in cache:
        return cache[entry]
    m = re.search(r"/channel/(UC[\w-]{22})", entry) or re.fullmatch(r"(UC[\w-]{22})", entry)
    if m:
        cid = m.group(1)
    else:
        t0 = time.perf_counter()
        url = entry if entry.startswith("http") else "https://www.youtube.com/" + (
            entry if entry.startswith("@") else "@" + entry)
        url = urllib.parse.quote(url, safe=":/@%?=&")  # معرّفات عربية مثل @ذوالفقارالمغربي
        # الصفحة ~3MB؛ المعرّف يظهر في أول <head>، فنقرأ أجزاء صغيرة ونتوقف عند أول تطابق
        pat = re.compile(r'channel/(UC[\w-]{22})|"(?:channelId|externalId)":"(UC[\w-]{22})"')
        cid, buf = None, ""
        stream = _stream(url, config.current().http_timeout)
        try:
            for chunk in stream:
                buf += chunk.decode("utf-8", "replace")
                m = pat.search(buf)
                if m:
                    cid = m.group(1) or m.group(2)
                    break
                if len(buf) > 1_500_000:
                    break
        finally:
            stream.close()
        if not cid:
            raise ValueError("channel id not found in page")
        log.info("resolved channel", extra={"entry": entry, "channel_id": cid,
                                            "ms": round((time.perf_counter() - t0) * 1000)})
    cache[entry] = cid
    return cid


def _norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def search_channels(query, limit=6):
    """مرشّحو القنوات من بحث يوتيوب (بدون API): قائمة (channel_id, title) بترتيب النتائج."""
    url = "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": query, "sp": "EgIQAg=="})
    pat = re.compile(r'"channelRenderer":\{"channelId":"(UC[\w-]{22})","title":\{"simpleText":"((?:[^"\\]|\\.)*)"')
    found, buf = [], ""
    stream = _stream(url, config.current().http_timeout * 2)
    try:
        for chunk in stream:
            buf += chunk.decode("utf-8", "replace")
            found = []
            for m in pat.finditer(buf):
                try:
                    found.append((m.group(1), json.loads('"' + m.group(2) + '"')))
                except ValueError:
                    found.append((m.group(1), m.group(2)))
            if len(found) >= limit or len(buf) > 2_000_000:
                break
    finally:
        stream.close()
    return found[:limit]


def find_channel(name):
    """(channel_id, title, confidence) لأفضل قناة تطابق الاسم، أو None. confidence: exact | close | weak."""
    cands = search_channels(name)
    n = _norm(name)
    for cid, title in cands:
        if _norm(title) == n:
            return cid, title, "exact"
    for cid, title in cands:
        t = _norm(title)
        if n and t and (n in t or t in n):
            return cid, title, "close"
    return (*cands[0], "weak") if cands else None


def feed(cid, n):
    root = ET.fromstring(get(f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}"))
    channel = root.findtext("a:author/a:name", "", NS)
    out = []
    for e in root.findall("a:entry", NS)[:n]:
        out.append({
            "channel": channel,
            "channel_id": cid,
            "id": e.findtext("yt:videoId", "", NS),
            "title": e.findtext("a:title", "", NS),
            "url": e.find("a:link", NS).get("href"),
            "published": e.findtext("a:published", "", NS),
            "description": e.findtext("m:group/m:description", "", NS),
        })
    return out


def read_channels(path):
    """يقرأ channels.txt. أسطر [اسم القسم] تبدأ قسمًا، وكل سطر قناة بالشكل: ENTRY  # الاسم.
    يعيد [{section, entry, label}] بترتيب الملف."""
    out, section = [], "Unsorted"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"\[(.+)\]", line)
        if m:
            section = m.group(1).strip()
            continue
        entry, _, label = line.partition("#")
        out.append({"section": section, "entry": entry.strip(), "label": label.strip()})
    return out


def load_ids(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as ex:
        log.warning("ignoring unreadable id cache", extra={"path": str(path), "error": str(ex)})
        return {}


def save_ids(path, ids):
    """كتابة ذرّية: ملف مؤقت ثم استبدال، فلا يتلف الملف عند انقطاع الكتابة."""
    try:
        ids.update({k: v for k, v in load_ids(path).items() if k not in ids})  # دمج ما أضافته عملية أخرى
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(ids, ensure_ascii=False))
        tmp.replace(path)
    except OSError as ex:
        log.warning("could not save id cache", extra={"path": str(path), "error": str(ex)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--file", help="channels file (default: from config)")
    ap.add_argument("-n", type=int, default=5, help="فيديوهات لكل قناة (الحد 15)")
    ap.add_argument("-t", "--total", type=int, default=30, help="الإجمالي المعروض")
    ap.add_argument("--hours", type=float, help="فقط ما نُشر خلال X ساعة")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--config", help="path to a config TOML file")
    ap.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging")
    a = ap.parse_args()

    try:
        cfg = config.load(a.config)
    except config.ConfigError as ex:
        sys.exit(f"Config error: {ex}")
    # الشاشة نظيفة افتراضيًا: تحذيرات فقط، إلا مع -v
    logsetup.setup(cfg, level="DEBUG" if a.verbose else "WARNING")

    path = Path(a.file) if a.file else cfg.channels_file
    try:
        entries = [c["entry"] for c in read_channels(path)]
    except OSError as ex:
        sys.exit(f"Cannot read channels file: {ex}")
    ids = load_ids(cfg.ids_cache)

    def work(entry):
        try:
            return feed(resolve(entry, ids), min(a.n, cfg.per_channel))
        except Exception as ex:
            log.warning("channel failed", extra={"entry": entry, "error": f"{type(ex).__name__}: {ex}"})
            return []

    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        videos = [v for res in ex.map(work, entries) for v in res]
    save_ids(cfg.ids_cache, ids)

    if a.hours:
        cut = datetime.now(timezone.utc) - timedelta(hours=a.hours)
        videos = [v for v in videos if datetime.fromisoformat(v["published"]) >= cut]
    videos.sort(key=lambda v: v["published"], reverse=True)
    videos = videos[: a.total]

    if a.json:
        print(json.dumps(videos, ensure_ascii=False, indent=2))
        return
    for v in videos:
        d = datetime.fromisoformat(v["published"]).astimezone().strftime("%Y-%m-%d %H:%M")
        print(f"{d}  [{v['channel']}] {v['title']}\n    {v['url']}")


if __name__ == "__main__":
    main()
