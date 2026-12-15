"""قائمة الكتم: كلمات/عبارات وقنوات تُخفى من الواجهة والنشرة.

الكلمة تُطابَق كما في titlenlp (حدود كلمات، تطبيع عربي، سوابق و/ف/ب/ل/ال)، وتُطابَق أيضاً
مع أسماء الكيانات المكتشفة، فكتم "Gemini" يكتم "جيميني" لأن القاموس يعرف أنهما الكيان نفسه.
"""
import json, logging, re

import titlenlp

log = logging.getLogger("tally.mute")

EMPTY = {"words": [], "channels": []}
MAX_WORDS, MAX_CHANNELS, MAX_LEN = 200, 200, 60
CHANNEL_RE = re.compile(r"^UC[\w-]{22}$")


def clean(raw):
    """يتحقق من القائمة ويطبّعها (بلا تكرار، بترتيب الإدخال). ValueError إن لم تكن قاموساً."""
    if not isinstance(raw, dict):
        raise ValueError("mute list must be an object")
    words, keys = [], set()
    for w in raw.get("words") or []:
        if not isinstance(w, str):
            continue
        w = " ".join(w.split())
        k = titlenlp.fold(w)
        if w and len(w) <= MAX_LEN and k not in keys:
            keys.add(k)
            words.append(w)
    chans = list(dict.fromkeys(c for c in raw.get("channels") or [] if isinstance(c, str) and CHANNEL_RE.match(c)))
    return {"words": words[:MAX_WORDS], "channels": chans[:MAX_CHANNELS]}


def load(path):
    try:
        return clean(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return {"words": [], "channels": []}
    except (ValueError, OSError) as ex:
        log.warning("ignoring unreadable mute file", extra={"error": str(ex)})
        return {"words": [], "channels": []}


def save(path, rules):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def matcher(rules):
    """يعيد دالة video -> "channel" | "word" | None."""
    chans = set(rules.get("channels", []))
    terms = [titlenlp.term_pattern(w) for w in rules.get("words", [])]
    names = {titlenlp.fold(w) for w in rules.get("words", [])}

    def match(v):
        if v.get("channel_id") in chans:
            return "channel"
        if not terms:
            return None
        title = titlenlp.fold(v.get("title") or "")
        if any(t.search(title) for t in terms):
            return "word"
        ents = (v.get("facts") or {}).get("ents") or []
        if any(titlenlp.fold(e.get("name", "")) in names for e in ents):
            return "word"
        return None

    return match
