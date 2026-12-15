import unittest
from datetime import datetime, timedelta, timezone

import cluster

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def vid(i, title, ch, hours=0, short=False):
    return {"id": f"v{i:010d}", "title": title, "channel": ch, "channel_id": ch, "short": short,
            "published": (T0 + timedelta(hours=hours)).isoformat()}


class ClusterTests(unittest.TestCase):
    def test_same_story_different_channels_group(self):
        s = cluster.stories([vid(1, "GPT-6.2 Astra Is INSANE", "A"), vid(2, "GPT 6.2 Astra vs Claude", "B", 2),
                             vid(3, "How to bake bread at home", "C", 1)])
        self.assertEqual(list(s.values()), [[vid(1, "", "")["id"], vid(2, "", "")["id"]]])

    def test_same_channel_only_is_not_a_story(self):
        self.assertEqual(cluster.stories([vid(1, "GPT-6.2 Astra review", "A"), vid(2, "GPT-6.2 Astra review part 2", "A", 1)]), {})

    def test_shorts_are_ignored(self):
        self.assertEqual(cluster.stories([vid(1, "GPT-6.2 Astra review", "A"), vid(2, "GPT-6.2 Astra review", "B", 1, short=True)]), {})

    def test_far_apart_in_time_do_not_group(self):
        self.assertEqual(cluster.stories([vid(1, "GPT-6.2 Astra review", "A"), vid(2, "GPT-6.2 Astra review", "B", 24 * 10)]), {})

    def test_unrelated_titles_do_not_group(self):
        self.assertEqual(cluster.stories([vid(1, "Learn Rust in one hour", "A"), vid(2, "Gemini 4 Neon launch event", "B", 1)]), {})

    def test_generic_words_alone_do_not_make_a_story(self):
        # انحدار: "really" و"work" وحدهما ضمّتا فيديوهين لا علاقة بينهما
        self.assertEqual(cluster.stories([vid(1, "How a Container Really Works (Built from Scratch)", "A"),
                                          vid(2, "Can Data Centers Really Work in Space?", "B", 1)]), {})

    def test_empty(self):
        self.assertEqual(cluster.stories([]), {})


if __name__ == "__main__":
    unittest.main()
