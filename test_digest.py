import json, threading, time, unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest import mock

import digest

NOW = datetime(2026, 12, 3, 8, 0, tzinfo=timezone.utc).timestamp()
CFG = SimpleNamespace(digest_hours=24, digest_top=2, digest_per_section=2, digest_summarize=1,
                    digest_dir="/nonexistent-tally-digests", ai_enabled=0)
SUM = {"points": ["point one", "point two"], "verdict": "worth it"}


def vid(i, ch, hours_ago=1, section="AI", story=None, short=False, title=None):
    pub = datetime.fromtimestamp(NOW, timezone.utc) - timedelta(hours=hours_ago)
    v = {"id": f"v{i:010d}", "title": title or f"Title {i}", "channel": f"Chan {ch}", "channel_id": ch,
         "published": pub.isoformat(), "short": short, "section": section}
    if story:
        v["story"] = story
    return v


def data(videos, seen=()):
    return {"videos": sorted(videos, key=lambda v: v["published"], reverse=True), "seen": list(seen),
            "sections": ["AI", "Dev"]}


class BuildTests(unittest.TestCase):
    def build(self, d, cfg=CFG):
        with mock.patch.object(digest, "_story_summary", return_value=(SUM, None)):
            return digest.build(d, cfg, now=NOW)

    def test_story_needs_two_channels_and_ranks_by_channels(self):
        d = self.build(data([vid(1, "A", story="s1", hours_ago=5), vid(2, "B", story="s1"),
                             vid(3, "C", story="s2", hours_ago=3), vid(4, "C", story="s2"),   # قناة واحدة
                             vid(5, "A", story="s3"), vid(6, "B", story="s3"), vid(7, "D", story="s3")]))
        self.assertEqual([s["id"] for s in d["stories"]], ["s3", "s1"])
        self.assertEqual(d["stories"][0]["channels"], 3)

    def test_excludes_seen_shorts_and_old(self):
        v = [vid(1, "A"), vid(2, "B"), vid(3, "C", short=True), vid(4, "D", hours_ago=30)]
        d = self.build(data(v, seen=[vid(2, "B")["id"]]))
        self.assertEqual(d["total"], 1)
        self.assertEqual(d["sections"][0]["videos"][0]["id"], vid(1, "A")["id"])

    def test_excludes_muted(self):
        v = [vid(1, "A"), {**vid(2, "B"), "muted": "word"}]
        d = self.build(data(v))
        self.assertEqual(d["total"], 1)
        self.assertEqual(d["sections"][0]["videos"][0]["id"], vid(1, "A")["id"])

    def test_top_story_members_not_repeated_in_sections_and_per_section_cap(self):
        v = [vid(1, "A", story="s1"), vid(2, "B", story="s1")] + [vid(10 + i, "X", section="Dev", hours_ago=2 + i) for i in range(5)]
        d = self.build(data(v))
        self.assertEqual([s["name"] for s in d["sections"]], ["Dev"])
        self.assertEqual((len(d["sections"][0]["videos"]), d["sections"][0]["more"]), (2, 3))

    def test_empty(self):
        d = self.build(data([]))
        self.assertIn("all caught up", digest.render_html(d))
        self.assertEqual(len(digest.render_messages(d)), 1)


class RenderTests(unittest.TestCase):
    def d(self, title):
        with mock.patch.object(digest, "_story_summary", return_value=({"points": [title], "verdict": title}, None)):
            return digest.build(data([vid(1, "A", story="s1", title=title), vid(2, "B", story="s1", title=title),
                                      vid(3, "C", title=title)]), CFG, now=NOW)

    def test_html_escapes_untrusted_text(self):
        page = digest.render_html(self.d("<script>alert(1)</script> & \"q\""))
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)

    def test_links_are_built_from_ids_only(self):
        page = digest.render_html(self.d("x"))
        self.assertIn("https://www.youtube.com/watch?v=v0000000001", page)

    def test_telegram_messages_escape_and_respect_limit(self):
        many = [vid(100 + i, "A", section="AI", title="t" * 150) for i in range(60)]
        cfg = SimpleNamespace(digest_hours=24, digest_top=2, digest_per_section=60, digest_summarize=0,
                              digest_dir="/nonexistent-tally-digests", ai_enabled=0)
        d = digest.build(data(many), cfg, now=NOW, generate=False)
        msgs = digest.render_messages(d)
        self.assertGreater(len(msgs), 1)
        self.assertTrue(all(len(m) <= digest.TG_LIMIT for m in msgs))
        self.assertNotIn("<script", "\n".join(digest.render_messages(self.d("<script>"))))


class SendTests(unittest.TestCase):
    def serve(self, status=200, body=b'{"ok": true}'):
        got = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(status); self.send_header("Content-Length", str(len(body))); self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close); self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_port}", got

    def test_sends_each_message_as_html(self):
        api, got = self.serve()
        digest.send_telegram(["one", "two"], "123", "SECRET", api=api)
        self.assertEqual([g[1]["text"] for g in got], ["one", "two"])
        self.assertEqual(got[0][1]["parse_mode"], "HTML")
        self.assertEqual(got[0][0], "/botSECRET/sendMessage")

    def test_errors_never_contain_the_token(self):
        api, _ = self.serve(status=401, body=b"{}")
        with self.assertRaises(digest.DigestError) as cm:
            digest.send_telegram(["x"], "123", "SECRET", api=api)
        self.assertNotIn("SECRET", str(cm.exception))
        with self.assertRaises(digest.DigestError) as cm:
            digest.send_telegram(["x"], "123", "SECRET", api="http://127.0.0.1:1")
        self.assertNotIn("SECRET", str(cm.exception))


class ScheduleTests(unittest.TestCase):
    def test_seconds_until(self):
        now = datetime(2026, 12, 3, 7, 0, 0)
        self.assertEqual(digest.seconds_until("07:30", now), 1800)
        self.assertEqual(digest.seconds_until("06:00", now), 23 * 3600)   # غداً
        self.assertEqual(digest.seconds_until("07:00", now), 24 * 3600)   # الآن بالضبط = غداً


if __name__ == "__main__":
    unittest.main()
