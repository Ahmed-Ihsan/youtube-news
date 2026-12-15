"""تفضيلاتك بلا تدريب: متجه اهتمام = متوسط تضمينات ما فتحته/أعجبك مطروحاً منه ما رفضته، مع تقادم زمني.

الدرجة النهائية لكل فيديو "رتبة مئوية" 0-100 بين فيديوهات الرد نفسه، فلا تتأثر بمقياس نموذج التضمين.
لا تعمل قبل MIN_POSITIVE فيديوهات إيجابية (متجه من فيديو واحد ضجيج)."""
import numpy as np

HALF_LIFE_DAYS = 14.0
WEIGHTS = {"open": 1.0, "like": 2.0, "dislike": -2.0}
MIN_POSITIVE = 3
MIN_EVENTS_FOR_LOW = 10


def profile(vecs, events, now):
    """vecs: {id: متجه مطبّع}. events: [{video_id, action, ts}]. يعيد (متجه مطبّع | None, عدد الإيجابي)."""
    per = {}   # لكل فيديو مجموع أوزان مقلّم: تكرار فتح الفيديو نفسه لا يضخّمه
    for e in events:
        w = WEIGHTS.get(e["action"])
        if w is None or e["video_id"] not in vecs:
            continue
        age = max(0.0, now - e["ts"]) / 86400.0
        per[e["video_id"]] = per.get(e["video_id"], 0.0) + w * 0.5 ** (age / HALF_LIFE_DAYS)
    pos = sum(1 for w in per.values() if w > 0.05)
    if pos < MIN_POSITIVE:
        return None, pos
    acc = np.zeros_like(next(iter(vecs.values())), dtype=np.float32)
    for vid, w in per.items():
        acc += max(-2.0, min(3.0, w)) * vecs[vid]
    n = float(np.linalg.norm(acc))
    return (acc / n if n > 1e-6 else None), pos


def fits(vecs, prof, ids):
    """{id: رتبة مئوية 0-100} للمعرّفات التي لها متجه (الأعلى = أقرب لاهتمامك)."""
    ids = [i for i in ids if i in vecs]
    if prof is None or len(ids) < 5:
        return {}
    sims = np.array([float(vecs[i] @ prof) for i in ids])
    order = sims.argsort().argsort()          # رتبة كل عنصر
    return {i: int(round(100 * r / (len(ids) - 1))) for i, r in zip(ids, order)}
