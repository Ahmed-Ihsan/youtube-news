import unittest
from unittest import mock

import summarize

REPLY = "• a\n• b\n• c\nVerdict: worth it"


def m(i, ch, desc="x" * 300):
    return {"id": f"v{i:010d}", "title": f"T{i}", "channel": f"Chan {ch}", "channel_id": ch, "description": desc}


class StoryTests(unittest.TestCase):
    def run_story(self, members, fetch=None, reply=REPLY):
        fetch = fetch or (lambda vid, d="": ("text " * 100, "captions"))
        with mock.patch.object(summarize, "fetch_text", fetch), \
             mock.patch.object(summarize, "_ask", return_value=reply) as ask:
            return summarize.summarize_story(members), ask

    def test_one_video_per_channel_capped_at_four(self):
        members = [m(1, "A"), m(2, "A"), m(3, "B"), m(4, "C"), m(5, "D"), m(6, "E")]
        out, ask = self.run_story(members)
        self.assertEqual([s["id"] for s in out["sources"]], [m(i, "")["id"] for i in (1, 3, 4, 5)])
        self.assertEqual(out["source"], "story")
        self.assertEqual(out["members"], [x["id"] for x in members])   # كل الأعضاء، لاكتشاف الانضمام لاحقاً
        self.assertNotIn("T2", ask.call_args[0][0])

    def test_member_without_text_is_skipped(self):
        def fetch(vid, d=""):
            if vid == m(1, "")["id"]:
                raise summarize.SummaryError("none")
            return "text " * 100, "description"
        out, _ = self.run_story([m(1, "A"), m(2, "B")], fetch)
        self.assertEqual(out["videos"], 1)

    def test_all_members_without_text_is_an_error(self):
        def fetch(vid, d=""):
            raise summarize.SummaryError("none")
        with self.assertRaises(summarize.SummaryError):
            self.run_story([m(1, "A"), m(2, "B")], fetch)

    def test_status_prefers_running_job_over_old_summary(self):
        summarize._done["story:AAAAAAAAAAA"] = {"points": ["x"]}
        summarize._jobs["story:AAAAAAAAAAA"] = {"state": "running"}
        try:
            self.assertEqual(summarize.status(["story:AAAAAAAAAAA"])["story:AAAAAAAAAAA"]["state"], "running")
        finally:
            summarize._done.clear(); summarize._jobs.clear()

    def test_parse_drops_empty_bullets(self):
        out = summarize.parse("•\n• \n• real point\nVerdict: ok")
        self.assertEqual(out["points"], ["real point"])
        with self.assertRaises(summarize.SummaryError):
            summarize.parse("•\n• \nVerdict: ok")

    def test_parse_unwraps_copied_template_brackets(self):
        out = summarize.parse("• <first point>\n• <second point\n• third <b> inside\nVerdict: <worth it>")
        self.assertEqual(out["points"], ["first point", "second point", "third <b> inside"])
        self.assertEqual(out["verdict"], "worth it")

    def test_key_validation(self):
        self.assertTrue(summarize.KEY_RE.match("story:yvRe_5c4ypc"))
        self.assertTrue(summarize.KEY_RE.match("yvRe_5c4ypc"))
        self.assertFalse(summarize.KEY_RE.match("story:short"))
        self.assertFalse(summarize.KEY_RE.match("../../etc/passwd"))


if __name__ == "__main__":
    unittest.main()
