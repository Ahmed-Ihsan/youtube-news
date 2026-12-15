import tempfile, unittest
from pathlib import Path

import mute


def v(title, cid="UC1", ents=()):
    return {"id": "x", "title": title, "channel_id": cid,
            "facts": {"ents": [{"name": e, "type": "product"} for e in ents]}}


class MatchTests(unittest.TestCase):
    def test_word_latin_whole_word_case_insensitive(self):
        m = mute.matcher({"words": ["gta"], "channels": []})
        self.assertEqual(m(v("New GTA 6 trailer")), "word")
        self.assertIsNone(m(v("Gtamax review")))

    def test_word_arabic_with_prefixes_and_hamza(self):
        m = mute.matcher({"words": ["إيفون"], "channels": []})
        self.assertEqual(m(v("مراجعة والايفون الجديد")), "word")

    def test_phrase(self):
        m = mute.matcher({"words": ["clash royale"], "channels": []})
        self.assertEqual(m(v("Best Clash  Royale deck")), "word")

    def test_entity_alias_in_other_language(self):
        m = mute.matcher({"words": ["Gemini"], "channels": []})
        self.assertEqual(m(v("جيميني الجديد", ents=["Gemini"])), "word")

    def test_channel(self):
        m = mute.matcher({"words": [], "channels": ["UC9"]})
        self.assertEqual(m(v("anything", cid="UC9")), "channel")
        self.assertIsNone(m(v("anything", cid="UC1")))

    def test_empty_rules_match_nothing(self):
        self.assertIsNone(mute.matcher(mute.EMPTY)(v("GTA")))


class CleanTests(unittest.TestCase):
    def test_dedupes_trims_and_rejects_junk(self):
        r = mute.clean({"words": [" GTA ", "gta", "", 5, "x" * 200], "channels": ["UC" + "a" * 22, "bad id"]})
        self.assertEqual(r, {"words": ["GTA"], "channels": ["UC" + "a" * 22]})

    def test_rejects_non_dict(self):
        with self.assertRaises(ValueError):
            mute.clean(["gta"])


class FileTests(unittest.TestCase):
    def test_roundtrip_and_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            self.assertEqual(mute.load(p), mute.EMPTY)
            mute.save(p, {"words": ["GTA"], "channels": []})
            self.assertEqual(mute.load(p), {"words": ["GTA"], "channels": []})
            p.write_text("{not json")
            self.assertEqual(mute.load(p), mute.EMPTY)


if __name__ == "__main__":
    unittest.main()
