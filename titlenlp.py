#!/usr/bin/env python3
"""تحليل عناوين الفيديوهات بالقواعد (المرحلة 1): لغة، نوع، clickbait، كيانات، أرقام، مواضيع، ترويج، رعاية.

بلا مكتبات ولا نماذج. القواعد والقاموس في titlenlp.toml (بيانات لا كود). النتائج تُخزَّن في db.title_facts
فيُحسب كل عنوان مرة واحدة، ويُعاد حسابه إن تغيّر العنوان أو الوصف أو القواعد أو VERSION.
"""
import hashlib, json, logging, re, threading, time, tomllib, unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import db

log = logging.getLogger("tally.nlp")

VERSION = 1   # نسخة المحلّل: رفعها يُبطل الحقائق المخزّنة

# ---------------- التطبيع ----------------
_STRIP = re.compile("[‎‏‪-‮⁦-⁩ً-ْـ]")
_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", **{chr(0x0660 + i): str(i) for i in range(10)}})


def norm(s):
    """بلا رموز اتجاه/تشكيل/تطويل؛ أ/إ/آ=ا، ى=ي؛ الأرقام الهندية لاتينية. الهمزتان ؤ وئ وحرف ة تبقى."""
    return _STRIP.sub("", unicodedata.normalize("NFKC", s)).translate(_TRANS)


def fold(s):
    return norm(s).casefold()


# ---------------- المصطلحات ----------------
_PREFIXES = "(?:بال|وال|فال|كال|لل|ال|و|ف|ب|ل|ك)?"
_ARABIC = re.compile("[؀-ۿ]")
_B_LEFT, _B_RIGHT = r"(?<![^\W_])", r"(?![^\W_])"


@dataclass(frozen=True)
class Term:
    text: str
    cs: bool                 # حساس لحالة الأحرف: يُطابَق على norm بدل fold
    pattern: re.Pattern

    def search(self, s):
        return self.pattern.search(s)


def term_pattern(term):
    np_ = term.startswith("np:")       # بلا سوابق عربية (ابل ≠ كابل/بابل، خصم ≠ الخصم)
    term = term[3:] if np_ else term
    cs = term.startswith("cs:")
    text = norm(term[3:] if cs else term).strip()
    text = text if cs else text.casefold()
    ws = text.split()
    body = "".join(r"(?:\S+\s+){1,3}" if w == "*" else re.escape(w) + (r"\s+" if i < len(ws) - 1 else "")
                   for i, w in enumerate(ws))   # "*" بين كلمتين = من كلمة إلى ثلاث
    if _ARABIC.search(text) and not np_:
        alts = [_PREFIXES + body]
        if text.startswith("ال"):   # للذكاء = لل + ذكاء
            alts.append(r"(?:ولل|فلل|لل)" + r"\s+".join(re.escape(w) for w in text[2:].split()))
        core = "(?:" + "|".join(alts) + ")"
    else:
        core = body
    return Term(text, cs, re.compile(_B_LEFT + core + _B_RIGHT))


# ---------------- القواعد ----------------
class RulesError(Exception):
    pass


@dataclass(frozen=True)
class Entity:
    name: str
    type: str
    topic: str
    weak_release: bool
    terms: tuple


@dataclass(frozen=True)
class Rules:
    entities: tuple
    alias_index: tuple          # ((Term, Entity), ...) الأطول أولاً
    topics: dict
    kinds: dict                 # kind -> {"words"|"strong"|"weak": [Term]}
    cb_weights: dict
    cb_words: dict              # hype_word / curiosity / death_question -> [Term]
    cb_emoji: str
    promo: tuple
    sponsored: tuple            # [re.Pattern]
    sponsored_exclude: tuple
    es_stop: frozenset
    digest: str                 # sha1 لبايتات الملف


def _terms(words):
    return [term_pattern(w) for w in words]


def load_rules(path):
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as ex:
        raise RulesError(f"{path}: {ex}") from None
    try:
        ents, index = [], []
        for name, e in data["entities"].items():
            ent = Entity(name, e["type"], e.get("topic", ""), bool(e.get("weak_release", True)),
                         tuple(_terms(e["aliases"])))
            ents.append(ent)
            index += [(t, ent) for t in ent.terms]
        index.sort(key=lambda p: -len(p[0].text))
        kinds = {k: {sub: _terms(ws) for sub, ws in v.items()} for k, v in data["kinds"].items()}
        cb = data["clickbait"]
        return Rules(
            entities=tuple(ents), alias_index=tuple(index),
            topics={t: _terms(v["words"]) for t, v in data["topics"].items()},
            kinds=kinds,
            cb_weights={k: float(w) for k, w in cb["weights"].items()},
            cb_words={k: _terms(ws) for k, ws in cb["words"].items()},
            cb_emoji=cb["emoji"],
            promo=tuple(_terms(data["promo"]["words"])),
            sponsored=tuple(re.compile(p, re.I) for p in data["sponsored"]["patterns"]),
            sponsored_exclude=tuple(re.compile(p, re.I) for p in data["sponsored"]["exclude"]),
            es_stop=frozenset(fold(w) for w in data["lang"]["es_stop"]),
            digest=hashlib.sha1(raw).hexdigest())
    except (KeyError, TypeError, ValueError, AttributeError, re.error) as ex:
        raise RulesError(f"{path}: invalid rules ({type(ex).__name__}: {ex})") from None


_cache = {}
_cache_lock = threading.Lock()


def get_rules(path):
    """يحمّل القواعد مرة، ويعيد تحميلها إن تغيّر وقت تعديل الملف. الفشل لا يُخزَّن."""
    path = Path(path)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError as ex:
        raise RulesError(f"{path}: {ex}") from None
    with _cache_lock:
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
    rules = load_rules(path)
    with _cache_lock:
        _cache[path] = (mtime, rules)
    return rules


# ---------------- التحليل ----------------
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_VERSION = re.compile(r"(?<![\w.])(?:[vV]\s?\d+(?:\.\d+)+|[A-Za-z]{1,4}-?\d+(?:\.\d+)+|\d+\.\d+\.\d+(?:\.\d+)*)(?!\w)")
_PRICE = re.compile(r"(?:[$€£]\s?\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?\s?(?:[$€£]|دولار|ريال|جنيه|درهم|dollars?\b|USD\b|EUR\b))")
_PERCENT = re.compile(r"\d+(?:\.\d+)?%")
_DATE = re.compile(r"(?<!\d)(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})(?!\d)")
_LIST = re.compile(r"(?<!\w)(?:top\s+\d+|best\s+\d+|\d+\s+(?:things|ways|tips|tricks|reasons|apps|tools)|افضل\s+\d+)(?!\w)", re.I)
_NUM_KINDS = (("version", _VERSION), ("price", _PRICE), ("percent", _PERCENT), ("date", _DATE), ("list", _LIST))


def _lang(nm, fl, rules):
    ar = len(_ARABIC.findall(nm))
    lat = len(_LATIN.findall(nm))
    if ar + lat == 0:
        return "other"
    ratio = ar / (ar + lat)
    if ratio >= 0.7:
        return "ar"
    if ratio > 0.1:
        return "mixed"
    if re.search("[ñ¿¡]", fl) or sum(1 for w in re.findall(r"\w+", fl) if w in rules.es_stop) >= 2:
        return "es"
    return "en"


def _entities(nm, fl, rules):
    """يعيد (الكيانات، مواضع المطابقات). الأطول أولاً، والمقطع المطابَق لا يُستهلك مرتين."""
    src = nm if len(nm) == len(fl) else fl
    spans, found, seen = [], [], set()
    for term, ent in rules.alias_index:
        if ent.name in seen:
            continue
        m = term.search(nm if term.cs else fl)
        while m and any(m.start() < e and s < m.end() for s, e in spans):
            m = term.pattern.search(nm if term.cs else fl, m.end())
        if m:
            spans.append(m.span())
            seen.add(ent.name)
            found.append((m.start(), {"name": ent.name, "type": ent.type, "hit": src[m.start():m.end()]}, ent))
    found.sort(key=lambda f: f[0])
    return found, spans


def _numbers(nm):
    out, taken = [], []
    for kind, pat in _NUM_KINDS:
        for m in pat.finditer(nm):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append(m.span())
            out.append((m.start(), {"type": kind, "text": m.group(0).strip()}))
    return [n for _, n in sorted(out, key=lambda x: x[0])]


def _any(terms, nm, fl):
    return any(t.search(nm if t.cs else fl) for t in terms)


_PUNCT = re.compile(r"!!|\?!|!\?|\.\.\.!")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019]*")


def _clickbait(title, nm, fl, found, spans, rules):
    sig = []
    words = [m for m in _LATIN_WORD.finditer(nm)
             if not any(m.start() < e and s < m.end() for s, e in spans)]
    checked = [m for m in words if len(m.group()) >= 2]
    if len(checked) >= 3 and all(m.group().isupper() for m in checked):
        sig.append("all_caps_title")   # أسلوب قناة كامل: يحجب caps (نفس الإشارة) ولا يكفي وحده ليكون clickbait
    elif sum(1 for m in words if len(m.group()) > 4 and m.group().isupper()) >= 2:
        sig.append("caps")
    if _PUNCT.search(title):
        sig.append("punct")
    for name in ("hype_word", "curiosity"):
        if _any(rules.cb_words.get(name, ()), nm, fl):
            sig.append(name)
    if sum(title.count(c) for c in rules.cb_emoji) >= 2:
        sig.append("emoji")
    for t in rules.cb_words.get("death_question", ()):
        m = t.search(nm if t.cs else fl)
        if m and found and ("*" not in t.text or any(m.start() <= a and b <= m.end() for a, b in spans)):
            sig.append("death_question")
            break
    keep = 1.0
    for s in sig:
        keep *= 1.0 - rules.cb_weights.get(s, 0.0)
    return round(1.0 - keep, 2), sig


def _kind(title, nm, fl, short, found, nums, promo, rules):
    words = lambda kind, sub="words": rules.kinds.get(kind, {}).get(sub, ())
    has = lambda kind, sub="words": _any(words(kind, sub), nm, fl)
    if not any(c.isalpha() for c in nm) or (
            short and len(nm.split()) <= 3 and not found and not nums):
        return "noise"
    if has("live"):
        return "live"
    if promo:
        return "promo"
    if has("comparison"):
        return "comparison"
    if has("release", "strong"):
        return "release"
    if has("release", "weak") and (any(e.weak_release for _, _, e in found)
                                   or any(n["type"] == "version" for n in nums)):
        return "release"
    if has("tutorial"):
        return "tutorial"
    if has("review") or any(n["type"] == "list" for n in nums):
        return "review"
    if has("opinion") or title.rstrip().endswith(("?", "\u061f")):
        return "opinion"
    return "other"


def _sponsored(description, rules):
    text = norm(description or "").replace("\u2019", "'")
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):   # الاستثناء يسري على الجملة لا السطر كله
        if any(p.search(sentence) for p in rules.sponsored) and not any(p.search(sentence) for p in rules.sponsored_exclude):
            return True
    return False


def analyze(title, description="", short=False, rules=None):
    """حقائق العنوان. دالة نقية وحتمية ولا ترمي استثناءً على أي نص."""
    if rules is None:
        import config
        rules = get_rules(config.current().nlp_rules)
    title = (title or "")[:500]   # عناوين يوتيوب ≤ 100 حرف؛ السقف يمنع regex تربيعي على نص ضخم
    nm = norm(title)
    fl = nm.casefold()
    found, spans = _entities(nm, fl, rules)
    ents = [e for _, e, _ in found]
    nums = _numbers(nm)
    promo = _any(rules.promo, nm, fl)
    cb, cb_signals = _clickbait(title, nm, fl, found, spans, rules)
    tags = {ent.topic for _, _, ent in found if ent.topic}
    tags |= {t for t, terms in rules.topics.items() if any(x.search(nm if x.cs else fl) for x in terms)}
    return {
        "v": VERSION,
        "lang": _lang(nm, fl, rules),
        "kind": _kind(title, nm, fl, short, found, nums, promo, rules),
        "cb": cb,
        "cb_signals": cb_signals,
        "promo": promo,
        "sponsored": _sponsored(description, rules),
        "ents": ents,
        "nums": nums,
        "topics": [t for t in rules.topics if t in tags] + sorted(tags - set(rules.topics)),
    }


def compact(facts):
    """يحذف القيم الفارغة (تُفسَّر عند القراءة كقيمها الافتراضية) ويبقي v دائماً."""
    return {k: v for k, v in facts.items() if k == "v" or v}


# ---------------- التخزين ----------------
def src_hash(title, description, rules_digest):
    """بصمة مدخلات التحليل: تتغير بتغيّر العنوان أو الوصف أو القواعد. دالة واحدة للخادم و--backfill."""
    return hashlib.sha1(f"{rules_digest}\x1f{title}\x1f{description}".encode("utf-8")).hexdigest()


def ensure_facts(ids, rules=None):
    """يحسب حقائق الفيديوهات القديمة/الناقصة فقط ويخزّنها، ويعيد {id: facts} لكل ما هو معروف في القاعدة."""
    return _ensure(ids, rules)[0]


def _ensure(ids, rules=None):
    """كـ ensure_facts لكن يعيد أيضاً عدد ما حُلّل فعلاً: (facts, analyzed)."""
    if rules is None:
        import config
        rules = get_rules(config.current().nlp_rules)
    t0 = time.perf_counter()
    out, rows = {}, []
    for r in db.facts_inputs(ids):
        h = src_hash(r["title"], r["description"], rules.digest)
        if r["facts"] is not None and r["version"] == VERSION and r["src_hash"] == h:
            out[r["id"]] = json.loads(r["facts"])
            continue
        f = compact(analyze(r["title"], r["description"], r["short"], rules))
        out[r["id"]] = f
        rows.append((r["id"], VERSION, h, json.dumps(f, ensure_ascii=False, separators=(",", ":"))))
    if rows:
        db.save_facts(rows)
        log.info("title facts", extra={"analyzed": len(rows), "total": len(out),
                                       "ms": round((time.perf_counter() - t0) * 1000)})
    return out, len(rows)


# ---------------- سطر الأوامر ----------------
def _report(rows, facts, threshold):
    import random
    from collections import Counter
    n = len(facts) or 1
    title = {r["id"]: r["title"] for r in rows}
    by_kind = Counter(f.get("kind", "other") for f in facts.values())
    print(f"videos: {len(facts)}")
    print("\nkind:", ", ".join(f"{k} {c} ({c * 100 // n}%)" for k, c in by_kind.most_common()))
    print("lang:", ", ".join(f"{k} {c}" for k, c in Counter(f.get("lang", "other") for f in facts.values()).most_common()))
    bait = sum(1 for f in facts.values() if f.get("cb", 0) >= threshold)
    print(f"clickbait (cb >= {threshold}): {bait} ({bait * 100 // n}%)   promo: {sum(1 for f in facts.values() if f.get('promo'))}"
          f"   sponsored: {sum(1 for f in facts.values() if f.get('sponsored'))}")
    print("\ntop entities:", ", ".join(f"{k} {c}" for k, c in Counter(e["name"] for f in facts.values() for e in f.get("ents", ())).most_common(20)))
    print("top topics:", ", ".join(f"{k} {c}" for k, c in Counter(t for f in facts.values() for t in f.get("topics", ())).most_common(10)))
    print("\ntop 20 clickbait:")
    for i, f in sorted(facts.items(), key=lambda kv: -kv[1].get("cb", 0))[:20]:
        print(f"  {f.get('cb', 0):.2f} {','.join(f.get('cb_signals', ()))}: {title[i]}")
    rnd = random.Random(0)
    for kind in by_kind:
        ids = [i for i, f in facts.items() if f.get("kind", "other") == kind]
        print(f"\nsample {kind}:")
        for i in rnd.sample(ids, min(10, len(ids))):
            print("  ", title[i])


def main(argv=None):
    import argparse, json, sys
    import config
    ap = argparse.ArgumentParser(description="تحليل عناوين Tally")
    ap.add_argument("--config", help="ملف إعداد آخر")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--backfill", action="store_true", help="حلّل كل ما في القاعدة")
    g.add_argument("--report", action="store_true", help="توزيع النتائج لمعايرة القواعد")
    g.add_argument("--explain", metavar="TITLE", help="اعرض حقائق عنوان واحد")
    args = ap.parse_args(argv)
    try:
        cfg = config.load(args.config)
        rules = get_rules(cfg.nlp_rules)
    except (config.ConfigError, RulesError) as ex:
        print(ex, file=sys.stderr)
        return 2
    if args.explain is not None:
        print(json.dumps(analyze(args.explain, "", False, rules), ensure_ascii=False, indent=2))
        return 0
    db.open_db(cfg.db)
    try:
        ids = [v["id"] for v in db.videos_since(0)]
        t0 = time.perf_counter()
        facts, analyzed = _ensure(ids, rules)
        print(f"analyzed {analyzed} of {len(facts)} in {round((time.perf_counter() - t0) * 1000)} ms")
        if args.report:
            _report(db.facts_inputs(ids), facts, cfg.nlp_clickbait_threshold)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
