"""قاعدة بيانات Tally (SQLite من المكتبة القياسية).

- videos: كل فيديو جُلب يبقى (يتجاوز نافذة RSS البالغة 15 فيديو لكل قناة).
- channel_state: اسم القناة ووقت آخر جلب ناجح (يوتيوب يعلن max-age=900 للخلاصة، ولا يدعم ETag).
اتصال واحد مع قفل: العمليات صغيرة وسريعة، وWAL يجعل القراءة لا تنتظر الكتابة.
"""
import logging, sqlite3, threading, time
from datetime import datetime

log = logging.getLogger("tally.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id           TEXT PRIMARY KEY,
    channel_id   TEXT NOT NULL,
    channel      TEXT NOT NULL,
    title        TEXT NOT NULL,
    url          TEXT NOT NULL,
    published    TEXT NOT NULL,
    published_ts REAL NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    short        INTEGER NOT NULL DEFAULT 0,
    first_seen   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS videos_pub ON videos(published_ts);
CREATE INDEX IF NOT EXISTS videos_channel ON videos(channel_id, published_ts);
CREATE TABLE IF NOT EXISTS title_facts (
    video_id    TEXT PRIMARY KEY,
    version     INTEGER NOT NULL,
    src_hash    TEXT NOT NULL,
    facts       TEXT NOT NULL,
    analyzed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS ai_items (
    video_id TEXT NOT NULL,
    task     TEXT NOT NULL,          -- translate | classify | insights
    src_hash TEXT NOT NULL,
    model    TEXT NOT NULL,
    payload  TEXT NOT NULL,          -- JSON
    at       REAL NOT NULL,
    PRIMARY KEY (video_id, task)
);
CREATE TABLE IF NOT EXISTS embeddings (
    video_id TEXT PRIMARY KEY,
    model    TEXT NOT NULL,
    src_hash TEXT NOT NULL,
    vec      BLOB NOT NULL           -- float32، مطبّع (طوله 1)
);
CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    action   TEXT NOT NULL,          -- open | like | dislike
    ts       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS channel_state (
    channel_id    TEXT PRIMARY KEY,
    name          TEXT NOT NULL DEFAULT '',
    fetched_at    REAL NOT NULL DEFAULT 0
);
"""

_lock = threading.RLock()
_conn = None


def open_db(path):
    global _conn
    with _lock:
        if _conn:
            _conn.close()
        _conn = sqlite3.connect(str(path), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute("PRAGMA busy_timeout=5000")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def close():
    global _conn
    with _lock:
        if _conn:
            _conn.close()
            _conn = None


def _ts(iso):
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return 0.0


def get_state(cid):
    with _lock:
        r = _conn.execute("SELECT * FROM channel_state WHERE channel_id=?", (cid,)).fetchone()
    return dict(r) if r else None


def states(cids):
    """{channel_id: state} لعدة قنوات في استعلام واحد."""
    with _lock:
        rows = _conn.execute("SELECT * FROM channel_state").fetchall()
    want = set(cids)
    return {r["channel_id"]: dict(r) for r in rows if r["channel_id"] in want}


def save_fetch(cid, name, videos):
    """يحفظ نتيجة جلب ناجح. العنوان والوصف يُحدَّثان إن عدّلهما صاحب القناة (لا يُمسّ تاريخ النشر)."""
    now = time.time()
    with _lock:
        for v in videos:
            _conn.execute(
                """INSERT INTO videos(id, channel_id, channel, title, url, published, published_ts, description, short, first_seen)
                   VALUES(?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET title=excluded.title, channel=excluded.channel,
                       description=excluded.description""",
                (v["id"], cid, v["channel"], v["title"], v["url"], v["published"], _ts(v["published"]),
                 v.get("description") or "", int("/shorts/" in v["url"]), now))
        _conn.execute("""INSERT INTO channel_state(channel_id, name, fetched_at) VALUES(?,?,?)
                         ON CONFLICT(channel_id) DO UPDATE SET name=excluded.name, fetched_at=excluded.fetched_at""",
                      (cid, name, now))
        _conn.commit()
    return len(videos)


def videos_since(cutoff_ts, with_description=False):
    cols = "id, channel_id, channel, title, url, published, short, first_seen" + (", description" if with_description else "")
    with _lock:
        rows = _conn.execute(f"SELECT {cols} FROM videos WHERE published_ts >= ? ORDER BY published_ts DESC",
                             (cutoff_ts,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["short"] = bool(d["short"])
        out.append(d)
    return out


def get_video(vid):
    with _lock:
        r = _conn.execute("SELECT id, channel_id, channel, title, description FROM videos WHERE id=?", (vid,)).fetchone()
    return dict(r) if r else None


def facts_inputs(ids):
    """مدخلات تحليل العناوين مع ما خُزّن سابقاً (LEFT JOIN): id, title, description, short, version, src_hash, facts."""
    ids, out = list(ids), []
    with _lock:
        for i in range(0, len(ids), 500):   # حد متغيرات SQLite
            chunk = ids[i:i + 500]
            rows = _conn.execute(
                "SELECT v.id, v.title, v.description, v.short, f.version, f.src_hash, f.facts "
                "FROM videos v LEFT JOIN title_facts f ON f.video_id = v.id "
                f"WHERE v.id IN ({','.join('?' * len(chunk))})", chunk).fetchall()
            out += [{**dict(r), "short": bool(r["short"])} for r in rows]
    return out


def save_facts(rows):
    """rows: [(video_id, version, src_hash, facts_json)] في معاملة واحدة (upsert)."""
    now = time.time()
    with _lock:
        _conn.executemany(
            """INSERT INTO title_facts(video_id, version, src_hash, facts, analyzed_at) VALUES(?,?,?,?,?)
               ON CONFLICT(video_id) DO UPDATE SET version=excluded.version, src_hash=excluded.src_hash,
                   facts=excluded.facts, analyzed_at=excluded.analyzed_at""",
            [(vid, ver, h, f, now) for vid, ver, h, f in rows])
        _conn.commit()


def prune(cutoff_ts):
    with _lock:
        n = _conn.execute("DELETE FROM videos WHERE published_ts < ?", (cutoff_ts,)).rowcount
        _conn.execute("DELETE FROM title_facts WHERE video_id NOT IN (SELECT id FROM videos)")
        _conn.execute("DELETE FROM ai_items WHERE video_id NOT IN (SELECT id FROM videos)")
        _conn.execute("DELETE FROM embeddings WHERE video_id NOT IN (SELECT id FROM videos)")
        _conn.commit()
    if n:
        log.info("pruned old videos", extra={"count": n})
    return n


def stats():
    with _lock:
        v = _conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
        c = _conn.execute("SELECT COUNT(*) FROM channel_state").fetchone()[0]
    return {"videos": v, "channels": c}


# ---------------- الذكاء المحلي ----------------
def _chunks(ids, n=500):
    ids = list(ids)
    for i in range(0, len(ids), n):   # حد متغيرات SQLite
        yield ids[i:i + n]


def ai_get(task, ids):
    """{video_id: {src_hash, model, payload(str)}} لما خُزّن لهذه المهمة."""
    out = {}
    with _lock:
        for chunk in _chunks(ids):
            rows = _conn.execute(
                f"SELECT video_id, src_hash, model, payload FROM ai_items WHERE task=? AND video_id IN ({','.join('?' * len(chunk))})",
                [task, *chunk]).fetchall()
            out.update({r["video_id"]: {"src_hash": r["src_hash"], "model": r["model"], "payload": r["payload"]} for r in rows})
    return out


def ai_put(task, rows):
    """rows: [(video_id, src_hash, model, payload_json)]."""
    now = time.time()
    with _lock:
        _conn.executemany(
            """INSERT INTO ai_items(video_id, task, src_hash, model, payload, at) VALUES(?,?,?,?,?,?)
               ON CONFLICT(video_id, task) DO UPDATE SET src_hash=excluded.src_hash, model=excluded.model,
                   payload=excluded.payload, at=excluded.at""",
            [(vid, task, h, m, p, now) for vid, h, m, p in rows])
        _conn.commit()


def emb_get(ids=None, since_ts=None):
    """[(video_id, model, src_hash, bytes)] إما لمعرّفات محددة أو لكل فيديوهات نشرت بعد since_ts."""
    with _lock:
        if ids is not None:
            out = []
            for chunk in _chunks(ids):
                out += _conn.execute(
                    f"SELECT video_id, model, src_hash, vec FROM embeddings WHERE video_id IN ({','.join('?' * len(chunk))})",
                    chunk).fetchall()
        else:
            out = _conn.execute(
                "SELECT e.video_id, e.model, e.src_hash, e.vec FROM embeddings e JOIN videos v ON v.id = e.video_id "
                "WHERE v.published_ts >= ?", (since_ts or 0,)).fetchall()
    return [(r[0], r[1], r[2], r[3]) for r in out]


def emb_put(rows):
    """rows: [(video_id, model, src_hash, vec_bytes)]."""
    with _lock:
        _conn.executemany(
            """INSERT INTO embeddings(video_id, model, src_hash, vec) VALUES(?,?,?,?)
               ON CONFLICT(video_id) DO UPDATE SET model=excluded.model, src_hash=excluded.src_hash, vec=excluded.vec""",
            rows)
        _conn.commit()


def event_add(video_id, action):
    with _lock:
        _conn.execute("INSERT INTO events(video_id, action, ts) VALUES(?,?,?)", (video_id, action, time.time()))
        _conn.commit()


def events_recent(limit=400):
    """آخر الأحداث (الأحدث أولاً) مع بقاء الفيديو في القاعدة."""
    with _lock:
        rows = _conn.execute(
            "SELECT e.video_id, e.action, e.ts FROM events e JOIN videos v ON v.id = e.video_id "
            "ORDER BY e.id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def videos_by_ids(ids):
    """فيديوهات (بالوصف) بالمعرّفات؛ ترتيب غير مضمون."""
    out = []
    with _lock:
        for chunk in _chunks(ids):
            out += [dict(r) for r in _conn.execute(
                "SELECT id, channel_id, channel, title, url, published, short, description FROM videos "
                f"WHERE id IN ({','.join('?' * len(chunk))})", chunk).fetchall()]
    return out
