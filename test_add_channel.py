import tempfile, unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import config, latest, server

UC = "UC" + "a" * 22


class AddChannel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / "channels.txt"
        self.file.write_text("[AI]\n@existing  # Existing\n", encoding="utf-8")
        cfg = config.Config(**{**config.Config().__dict__, "channels_file": self.file})
        p = mock.patch.object(config, "current", return_value=cfg)
        p.start(); self.addCleanup(p.stop)
        server.ids.clear(); server.ids["@existing"] = "UC" + "e" * 22
        self.addCleanup(server.ids.clear)

    def add(self, entry, section="AI", resolve=UC, feed=None):
        feed = feed if feed is not None else [{"channel": "Nice Channel"}]
        r = mock.patch.object(latest, "resolve", side_effect=resolve if isinstance(resolve, Exception) else (lambda e, c: resolve))
        f = mock.patch.object(latest, "feed", side_effect=feed if isinstance(feed, Exception) else (lambda cid, n: feed))
        with r, f:
            return server.add_entry(entry, section)

    def test_adds_handle_with_label_under_section(self):
        self.assertIsNone(self.add("@newone"))
        text = self.file.read_text(encoding="utf-8")
        self.assertIn("@newone  # Nice Channel", text)
        self.assertLess(text.index("[AI]"), text.index("@newone"))
        self.assertEqual(server.ids["@newone"], UC)

    def test_new_section_is_created(self):
        self.assertIsNone(self.add("@newone", "Systems"))
        self.assertIn("[Systems]\n@newone", self.file.read_text(encoding="utf-8"))

    def test_missing_handle_is_rejected_and_not_written(self):
        err = self.add("@ghost", resolve=HTTPError("u", 404, "nf", {}, None))
        self.assertIn("not found", err)
        self.assertNotIn("@ghost", self.file.read_text(encoding="utf-8"))

    def test_invalid_channel_id_rejected_by_feed_check(self):
        err = self.add(UC, feed=HTTPError("u", 404, "nf", {}, None))
        self.assertIn("not found", err)

    def test_same_channel_in_another_form_is_duplicate(self):
        err = self.add("https://www.youtube.com/@existing-alias", resolve="UC" + "e" * 22)
        self.assertIn("already", err)

    def test_network_failure_is_reported_not_written(self):
        err = self.add("@newone", resolve=OSError("down"))
        self.assertIn("Could not reach", err)
        self.assertNotIn("@newone", self.file.read_text(encoding="utf-8"))

    def test_bad_section_and_exact_duplicate(self):
        self.assertIn("Section", self.add("@newone", "[x]"))
        self.assertIn("already", self.add("@Existing"))

    def test_label_cannot_inject_comment_or_newline(self):
        self.assertIsNone(self.add("@newone", feed=[{"channel": "Evil # name\n[Hack]"}]))
        text = self.file.read_text(encoding="utf-8")
        self.assertNotIn("\n[Hack]", text)
        self.assertEqual(text.count("#"), 2)


if __name__ == "__main__":
    unittest.main()
