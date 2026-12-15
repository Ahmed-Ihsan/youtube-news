"""تجميع الفيديوهات المتشابهة (نفس الخبر تغطيه عدة قنوات).

TF-IDF على كلمات العنوان وثنائياتها + تشابه جيب التمام مع مركز كل مجموعة. بلا مكتبات ولا نماذج:
سريع ويعمل على كل الفيديوهات في كل تحديث. القصة = مجموعة فيها قناتان مختلفتان على الأقل.
"""
import math, re
from collections import Counter, deque
from datetime import datetime

THRESHOLD = 0.30       # أدنى تشابه مع مركز المجموعة للانضمام إليها
WINDOW_H = 72          # أقصى فارق زمني بين الفيديو وأقدم فيديو في المجموعة
MIN_SHARED = 2         # أقل عدد رموز مشتركة (كلمات/ثنائيات) مع المجموعة

STOP = set("""a an the and or but of to in on for with at by from as is are was were be been it its this that these those
you your we our i my me how what why when who which do does did can could will would should not no vs versus
new now just get got more most all any into out up down over about than then so very full free best top
video videos part tutorial guide course review explained explain complete beginner beginners step
really work works working make makes making use using used built build thing things actually first look here still
every never need needs want know going let one two way ways why-not real truly simple easy hard better good great
و في من على عن إلى الى هذا هذه ذلك التي الذي هو هي ما لا مع كيف لماذا""".split())


def _stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def tokens(title):
    words = [_stem(w) for w in re.findall(r"[^\W_]+(?:\.[^\W_]+)*", title.casefold())]
    words = [w for w in words if len(w) > 1 and w not in STOP]
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def _ts(v):
    return datetime.fromisoformat(v["published"]).timestamp()


def _norm(vec):
    n = math.sqrt(sum(x * x for x in vec.values())) or 1.0
    return {k: x / n for k, x in vec.items()}


def _cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def stories(videos, threshold=THRESHOLD, window_h=WINDOW_H):
    """{story_id: [video_id, ...]} لكل مجموعة فيها قناتان على الأقل (Shorts مستثناة).
    story_id هو معرّف أقدم فيديو فيها (ثابت ما دام الفيديو ضمن RSS)."""
    vids = [v for v in videos if not v.get("short") and v.get("title")]
    toks = {v["id"]: tokens(v["title"]) for v in vids}
    df = Counter(t for ts in toks.values() for t in set(ts))
    n = len(vids) or 1
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    vecs = {}
    for v in vids:
        tf = Counter(toks[v["id"]])
        vecs[v["id"]] = _norm({t: c * idf[t] for t, c in tf.items()})

    clusters = []   # كل المجموعات (للنتيجة)
    active = deque()   # المجموعات داخل النافذة الزمنية فقط؛ مرتبة بـ t0 لأن الفيديوهات تُعالَج بترتيب الزمن
    for v in sorted(vids, key=_ts):
        vec, t = vecs[v["id"]], _ts(v)
        while active and t - active[0]["t0"] > window_h * 3600:
            active.popleft()
        best, best_sim = None, 0.0
        for c in active:
            shared = sum(1 for k in vec if c["terms"].get(k))
            if shared < MIN_SHARED:
                continue
            sim = _cos(vec, c["centroid"])
            if sim > best_sim:
                best, best_sim = c, sim
        if best and best_sim >= threshold:
            best["members"].append(v)
            for k, x in vec.items():
                best["sum"][k] += x
                best["terms"][k] += 1
            best["centroid"] = _norm(best["sum"])
        else:
            c = {"t0": t, "members": [v], "sum": Counter(vec), "terms": Counter(vec.keys()), "centroid": vec}
            clusters.append(c)
            active.append(c)

    out = {}
    for c in clusters:
        if len({m["channel_id"] for m in c["members"]}) >= 2:
            out[c["members"][0]["id"]] = [m["id"] for m in c["members"]]
    return out


# ---------------- التجميع بالمعنى (تضمينات) ----------------
def semantic_stories(videos, vecs, base, threshold=0.62, window_h=WINDOW_H, max_size=12):
    """يدمج مجموعات المعنى مع نتيجة stories() (TF-IDF) ويعيد {story_id: [video_id, ...]} بنفس الشكل.

    vecs: {video_id: متجه مطبّع numpy}. تجميع جشع على مركز كل مجموعة داخل نافذة زمنية، ثم اتحاد (union-find)
    مع مجموعات TF-IDF. دمج يُنتج مجموعة أكبر من max_size يُتخطّى (حماية من سلاسل تلتهم كل شيء).
    فيديو بلا متجه يبقى كما قرره TF-IDF. القصة = قناتان مختلفتان على الأقل، ومعرّفها أقدم فيديو فيها."""
    import numpy as np
    vids = [v for v in videos if not v.get("short") and v.get("title")]
    by_id = {v["id"]: v for v in vids}
    parent = {i: i for i in by_id}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    size = {i: 1 for i in by_id}

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            size[ra] += size.pop(rb)

    for ids in base.values():
        ids = [i for i in ids if i in by_id]
        for i in ids[1:]:
            union(ids[0], i)

    # تجميع جشع بالمعنى
    clusters, active = [], deque()
    for v in sorted((v for v in vids if v["id"] in vecs), key=_ts):
        vec, t = vecs[v["id"]], _ts(v)
        while active and t - active[0]["t0"] > window_h * 3600:
            active.popleft()
        best, best_sim = None, 0.0
        for c in active:
            sim = float(c["centroid"] @ vec)
            if sim > best_sim:
                best, best_sim = c, sim
        if best is not None and best_sim >= threshold:
            best["ids"].append(v["id"])
            best["sum"] = best["sum"] + vec
            n = float(np.linalg.norm(best["sum"])) or 1.0
            best["centroid"] = best["sum"] / n
        else:
            c = {"t0": t, "ids": [v["id"]], "sum": vec.copy(), "centroid": vec}
            clusters.append(c)
            active.append(c)

    for c in clusters:
        ids = c["ids"]
        if len(ids) < 2:
            continue
        roots = {find(i) for i in ids}
        if len(roots) > 1 and sum(size[r] for r in roots) > max_size:
            continue
        for i in ids[1:]:
            union(ids[0], i)

    comps = {}
    for i in by_id:
        comps.setdefault(find(i), []).append(by_id[i])
    out = {}
    for ms in comps.values():
        if len({m["channel_id"] for m in ms}) >= 2:
            ms.sort(key=_ts)
            # معرّف القصة يبقى معرّف أقدم قصة TF-IDF داخلها (ثابت بين الأدوار فلا تضيع ملخصاتها المحفوظة)،
            # وإلا فأقدم فيديو. انضمام فيديو أقدم بالمعنى لا يغيّر المعرّف.
            ids = {m["id"] for m in ms}
            old_keys = [by_id[k] for k in base if k in ids]
            sid = min(old_keys, key=_ts)["id"] if old_keys else ms[0]["id"]
            out[sid] = [m["id"] for m in ms]
    return out
