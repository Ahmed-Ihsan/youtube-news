import tempfile, time, unittest
from pathlib import Path

import db


def v(i, pub, title="T", url=None):
    return {"id": f"v{i:010d}", "channel": "Chan", "title": title, "published": pub,
            "url": url or f"https://www.youtube.com/watch?v={i}", "description": "d"}


class DbTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db.open_db(Path(self.tmp.name) / "t.db")

    def tearDown(self):
        db.close()
        self.tmp.cleanup()

    def test_save_is_idempotent_and_updates_title(self):
        db.save_fetch("UC1", "Chan", [v(1, "2026-12-01T10:00:00+00:00")])
        db.save_fetch("UC1", "Chan", [v(1, "2026-12-01T10:00:00+00:00", title="Renamed")])
        rows = db.videos_since(0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["title"], "Renamed")

    def test_history_outlives_the_rss_window(self):
        db.save_fetch("UC1", "Chan", [v(1, "2026-11-01T10:00:00+00:00")])
        db.save_fetch("UC1", "Chan", [v(2, "2026-12-01T10:00:00+00:00")])   # الجلب الثاني لا يحوي الأول
        self.assertEqual({r["id"] for r in db.videos_since(0)}, {v(1, "")["id"], v(2, "")["id"]})

    def test_shorts_flag_and_order_newest_first(self):
        db.save_fetch("UC1", "Chan", [v(1, "2026-12-01T10:00:00+00:00"),
                                      v(2, "2026-12-02T10:00:00+00:00", url="https://www.youtube.com/shorts/x")])
        rows = db.videos_since(0)
        self.assertEqual([r["short"] for r in rows], [True, False])

    def test_prune_and_state(self):
        db.save_fetch("UC1", "Chan", [v(1, "2020-01-01T00:00:00+00:00"), v(2, "2026-12-01T10:00:00+00:00")])
        self.assertEqual(db.prune(time.time() - 86400 * 45), 1)
        self.assertEqual(db.stats()["videos"], 1)
        self.assertEqual(db.get_state("UC1")["name"], "Chan")
        self.assertIsNone(db.get_state("nope"))

    def test_description_available_for_summaries(self):
        db.save_fetch("UC1", "Chan", [v(1, "2026-12-01T10:00:00+00:00")])
        self.assertEqual(db.get_video(v(1, "")["id"])["description"], "d")

    def test_facts_roundtrip_and_prune_orphans(self):
        a, b = v(1, "")["id"], v(2, "")["id"]
        db.save_fetch("UC1", "Chan", [v(1, "2020-01-01T00:00:00+00:00"), v(2, "2026-12-01T10:00:00+00:00")])
        db.save_facts([(a, 1, "h1", "{}"), (b, 1, "h2", '{"v":1}')])
        row = db.facts_inputs([b])[0]
        self.assertEqual((row["version"], row["src_hash"], row["facts"], row["description"], row["short"]),
                         (1, "h2", '{"v":1}', "d", False))
        self.assertEqual(db.facts_inputs(["nope"]), [])
        self.assertEqual(db.prune(time.time() - 86400 * 45), 1)          # يعيد عدد الفيديوهات فقط
        self.assertEqual(db._conn.execute("SELECT COUNT(*) FROM title_facts").fetchone()[0], 1)

    def test_facts_inputs_without_facts_and_upsert(self):
        a = v(1, "")["id"]
        db.save_fetch("UC1", "Chan", [v(1, "2026-12-01T10:00:00+00:00")])
        self.assertIsNone(db.facts_inputs([a])[0]["facts"])
        db.save_facts([(a, 1, "h", "{}")])
        db.save_facts([(a, 2, "h2", '{"v":2}')])
        self.assertEqual((db.facts_inputs([a])[0]["version"], db.facts_inputs([a])[0]["facts"]), (2, '{"v":2}'))


if __name__ == "__main__":
    unittest.main()
