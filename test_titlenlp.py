import contextlib, dataclasses, io, json, os, shutil, tempfile, time, unittest
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

import config
import db
import titlenlp
from titlenlp import RulesError, fold, load_rules, norm, term_pattern

PROJECT_RULES = config.ROOT / "titlenlp.toml"


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, body):
        p = Path(self.tmp.name) / "r.toml"
        p.write_text(body, encoding="utf-8")
        return p

    def test_norm_strips_marks_and_digits(self):
        self.assertEqual(norm("‏أَحْمَـد ٢٠٢٦"), "احمد 2026")
        self.assertEqual(norm("مدرسة إلى"), "مدرسة الي")      # ة تبقى، ى→ي، إ→ا

    def test_arabic_prefixes(self):
        p = term_pattern("الذكاء الاصطناعي")
        for s in ("بالذكاء الاصطناعي", "للذكاء الاصطناعي", "والذكاء الاصطناعي", "الذكاء  الاصطناعي"):
            self.assertTrue(p.search(fold(s)), s)
        self.assertTrue(term_pattern("كلود").search(fold("لكلود")))
        self.assertFalse(term_pattern("كلود").search(fold("كلودي")))

    def test_latin_boundaries_and_cs(self):
        self.assertFalse(term_pattern("Go").search(fold("Google")))
        t = term_pattern("cs:Go")
        self.assertTrue(t.cs)
        self.assertTrue(t.search(norm("Learn Go fast")))
        self.assertFalse(t.search(norm("go home")))

    def test_load_rules_errors(self):
        with self.assertRaises(RulesError):
            load_rules(Path(self.tmp.name) / "missing.toml")
        with self.assertRaises(RulesError):
            load_rules(self.write("[entities\n"))

    def test_project_rules_file_loads(self):
        r = load_rules(PROJECT_RULES)
        self.assertTrue(r.entities and r.digest)

    def test_get_rules_cache_follows_mtime(self):
        p = self.write(PROJECT_RULES.read_text(encoding="utf-8"))
        os.utime(p, ns=(1, 1))
        a = titlenlp.get_rules(p)
        self.assertIs(titlenlp.get_rules(p), a)
        os.utime(p, ns=(2, 2))
        self.assertIsNot(titlenlp.get_rules(p), a)


class ExtractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules(PROJECT_RULES)

    def a(self, title, desc="", **kw):
        return titlenlp.analyze(title, desc, rules=self.rules, **kw)

    def test_lang(self):
        cases = {"شرح الذكاء الاصطناعي": "ar", "How to use Claude": "en",
                 "Así Programo con IA Cuando Nadie Me Paga": "es",
                 "أفضل 6 هواتف للتصوير في الفئة المتوسطة 2026 (300–600 دولار)": "ar",
                 "شرح Claude Code بالعربي للمبتدئين": "mixed", "🔥🔥": "other", "": "other"}
        for t, want in cases.items():
            self.assertEqual(self.a(t)["lang"], want, t)

    def test_latin_entity_inside_arabic(self):
        self.assertEqual([e["name"] for e in self.a("شرح Claude Code بالعربي")["ents"]], ["Claude Code"])

    def test_arabic_alias_with_prefix(self):
        e = self.a("تجربتي مع كلود")["ents"][0]
        self.assertEqual((e["name"], e["hit"]), ("Claude", "كلود"))

    def test_numbers(self):
        nums = self.a("New Tripo AI H3.5 for $300, 40% faster — 28-11-2026 Top 10")["nums"]
        self.assertEqual({(n["type"], n["text"]) for n in nums},
                         {("version", "H3.5"), ("price", "$300"), ("percent", "40%"),
                          ("date", "28-11-2026"), ("list", "Top 10")})
        self.assertEqual(self.a("Best phones 2026")["nums"], [])

    def test_topics_from_entities_and_words(self):
        self.assertIn("ai", self.a("Claude is here")["topics"])
        self.assertIn("gaming", self.a("سيارتي الجديدة في قراند 6")["topics"])
        self.assertIn("programming", self.a("Learn python fast")["topics"])

    def test_never_raises_and_fast(self):
        t0 = time.perf_counter()
        self.a("x" * 2000 + " 🔥" * 50)
        self.assertLess(time.perf_counter() - t0, 0.05)
        self.a("‏‏")
        self.a("")

    def test_default_keys_and_compact(self):
        f = self.a("hello")
        self.assertEqual(set(f), {"v", "lang", "kind", "cb", "cb_signals", "promo", "sponsored",
                                  "ents", "nums", "topics"})
        self.assertEqual(f["v"], titlenlp.VERSION)
        self.assertEqual(titlenlp.compact({"v": 1, "lang": "en", "cb": 0.0, "ents": [], "promo": False}),
                         {"v": 1, "lang": "en"})


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = load_rules(PROJECT_RULES)

    def a(self, title, desc="", **kw):
        return titlenlp.analyze(title, desc, rules=self.rules, **kw)

    def kind(self, t, **kw):
        return self.a(t, **kw)["kind"]

    def test_kind_order(self):
        self.assertEqual(self.kind("Hermes Agent is SO MUCH Better (vs Grok bot)"), "comparison")
        self.assertEqual(self.kind("New Claude 5.5 is here"), "release")
        self.assertEqual(self.kind("My new car in GTA"), "other")             # كلمة ضعيفة + كيان ألعاب
        self.assertEqual(self.kind("سيارتي الجديدة في قراند 6"), "other")
        self.assertEqual(self.kind("PAIN = PROFIT", short=True), "noise")
        self.assertEqual(self.kind("PAIN = PROFIT"), "other")                  # ليس Short
        self.assertEqual(self.kind("🔴 بث مباشر: شرح بايثون"), "live")         # live قبل tutorial
        self.assertEqual(self.kind("متجر باشا ميديا فتح! 🛒 | خصومات الجمعة البيضاء"), "promo")
        self.assertEqual(self.kind("How to Review AI-Generated Code (7 Things You MUST Check!)"), "tutorial")
        self.assertEqual(self.kind("أفضل 6 هواتف للتصوير في الفئة المتوسطة 2026"), "review")
        self.assertEqual(self.kind("Why agents fail?"), "opinion")
        self.assertEqual(self.kind("OpenAI launches a thing"), "release")      # كلمة قوية تكفي

    def test_clickbait(self):
        loud = self.a("This AI is INSANE!! NOBODY TALKS ABOUT THIS 🔥🔥")
        self.assertGreaterEqual(loud["cb"], 0.6)
        self.assertTrue({"caps", "punct", "hype_word", "emoji"} <= set(loud["cb_signals"]))
        self.assertLess(self.a("How Nous Research Team Lead uses Hermes Agent")["cb"], 0.3)

    def test_brand_caps_not_clickbait(self):
        for t in ("NVIDIA RTX 5090 REVIEW", "GTA VI gameplay", "AWS RAG with LLM APIs"):
            self.assertNotIn("caps", self.a(t)["cb_signals"], t)
            self.assertNotIn("all_caps_title", self.a(t)["cb_signals"], t)

    def test_all_caps_title_is_one_signal_below_threshold(self):
        f = self.a("YOUR CAMERAS ARE WATCHING YOU")
        self.assertEqual(f["cb_signals"], ["all_caps_title"])      # لا تُحسب caps معها: نفس الأسلوب
        self.assertLess(f["cb"], 0.6)                              # وحدها لا تجعل العنوان clickbait
        self.assertGreaterEqual(self.a("YOUR CAMERAS ARE WATCHING YOU!! 🔥🔥")["cb"], 0.6)

    def test_all_caps_needs_real_words(self):
        self.assertEqual(self.a("x y z")["cb_signals"], [])
        self.assertLess(self.a("شرح لغة C و C++ و R 🔥🔥")["cb"], 0.6)

    def test_death_question_wildcard_needs_words_and_entity_inside(self):
        for t in ("Claude is over 2x faster", "My phone is dead so I tried Claude", "Is it dead?"):
            self.assertNotIn("death_question", self.a(t)["cb_signals"], t)
        self.assertIn("death_question", self.a("Is Cursor dead?")["cb_signals"])

    def test_promo_opponent_is_not_a_discount(self):
        for t in ("عبقرية أم حظ؟ فخ أسطوري دمر الخصم🔥", "اللاعب الذي لايعطي مجاال للخصم…"):
            self.assertFalse(self.a(t)["promo"], t)
        for t in ("موبايل اقتصادي بخصم 50%", "خصومات الجمعة البيضاء", "خصم 50% على كل شيء"):
            self.assertTrue(self.a(t)["promo"], t)

    def test_short_arabic_alias_has_no_prefixes(self):
        for t in ("كابل", "وابل", "الإبل", "بابل"):
            self.assertEqual(self.a(t)["ents"], [], t)
        self.assertNotEqual(self.kind("كابل جديد من انكر"), "release")
        self.assertEqual([e["name"] for e in self.a("ايفون من ابل")["ents"]], ["iPhone", "Apple"])

    def test_live_needs_a_real_live_signal(self):
        for t in ("How to Put Claude Code Sites Live in Seconds", "Gemini Live", "بسؤالٍ مباشر", "GPT-Live-1.1"):
            self.assertNotEqual(self.kind(t), "live", t)
        self.assertEqual(self.kind("How to Put Claude Code Sites Live in Seconds"), "tutorial")
        for t in ("🔴 LIVE - WORLD SERIES 2026", "بث مباشر لمباراة اليوم", "Building an app (livestream)"):
            self.assertEqual(self.kind(t), "live", t)

    def test_price_drop_is_not_a_release(self):
        self.assertNotEqual(self.kind("Bitcoin drops 10%"), "release")

    def test_sponsored_by_sentence(self):
        yes = ("Disclosure: This video is sponsored by Hostinger. The link above is an affiliate link.",
               "Today’s sponsor is Acme", "فيديو اليوم بِرعاية Acme")
        no = ("This video is not sponsored by CompTIA", "We are affiliated with Acme", "No sponsor today")
        for d in yes:
            self.assertTrue(self.a("t", d)["sponsored"], d)
        for d in no:
            self.assertFalse(self.a("t", d)["sponsored"], d)

    def test_long_numeric_title_is_fast(self):
        t0 = time.perf_counter()
        self.a("1" * 2000)
        self.a("1." * 1000)
        self.assertLess(time.perf_counter() - t0, 0.05)

    def test_death_question_needs_entity(self):
        self.assertIn("death_question", self.a("Is Cursor dead?")["cb_signals"])
        self.assertNotIn("death_question", self.a("My phone is dead")["cb_signals"])

    def test_sponsored_is_separate(self):
        f = self.a("Next.js for agents", "This video is sponsored by Vercel. Try it")
        self.assertEqual((f["sponsored"], f["promo"], f["kind"] != "promo"), (True, False, True))
        for d in ("📩 Sponsor a Video or Feature Your Product: x",
                  "للدعاية و الرعاية | for sponsorship & advertising",
                  "Some links above are affiliate links.", ""):
            self.assertFalse(self.a("t", d)["sponsored"], d)
        self.assertTrue(self.a("t", "🎁 **فيديو اليوم برعاية Xmodhub!**")["sponsored"])
        # سطر الاستثناء لا يُبطل سطر رعاية حقيقياً في الوصف نفسه
        self.assertTrue(self.a("t", "Sponsor a Video: x\nThanks to Acme for sponsoring this video!")["sponsored"])

    def test_promo_from_title_only(self):
        self.assertTrue(self.a("موبايل اقتصادي بخصم ما يتفوتش Infinix HOT 70 AI")["promo"])
        self.assertFalse(self.a("Claude is here", "خصم 50% على كل شيء")["promo"])


def vid(i, title="Title", desc="d", url=None):
    return {"id": f"v{i:010d}", "channel": "Chan", "title": title, "published": "2026-12-01T10:00:00+00:00",
            "url": url or f"https://www.youtube.com/watch?v={i}", "description": desc}


class EnsureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db.open_db(Path(self.tmp.name) / "t.db")
        self.rules = load_rules(PROJECT_RULES)
        db.save_fetch("UC1", "Chan", [vid(1, "New Claude 5.5 is here"), vid(2, "شرح بايثون"), vid(3, "Hello")])
        self.ids = [vid(i)["id"] for i in (1, 2, 3)]
        self.calls = 0
        orig = titlenlp.analyze

        def counting(*a, **k):
            self.calls += 1
            return orig(*a, **k)
        p = mock.patch.object(titlenlp, "analyze", counting)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        db.close()
        self.tmp.cleanup()

    def test_second_call_analyzes_nothing(self):
        first = titlenlp.ensure_facts(self.ids, rules=self.rules)
        self.assertEqual((self.calls, set(first)), (3, set(self.ids)))
        out = titlenlp.ensure_facts(self.ids, rules=self.rules)
        self.assertEqual(self.calls, 3)
        self.assertEqual(out, first)
        self.assertEqual(out[self.ids[0]]["kind"], "release")

    def test_title_change_reanalyzes_one(self):
        titlenlp.ensure_facts(self.ids, rules=self.rules)
        db.save_fetch("UC1", "Chan", [vid(2, "شرح جافاسكربت")])
        titlenlp.ensure_facts(self.ids, rules=self.rules)
        self.assertEqual(self.calls, 4)

    def test_description_change_reanalyzes_one(self):
        titlenlp.ensure_facts(self.ids, rules=self.rules)
        db.save_fetch("UC1", "Chan", [vid(3, "Hello", desc="This video is sponsored by Acme")])
        out = titlenlp.ensure_facts(self.ids, rules=self.rules)
        self.assertEqual(self.calls, 4)
        self.assertTrue(out[self.ids[2]]["sponsored"])

    def test_version_bump_reanalyzes_all(self):
        titlenlp.ensure_facts(self.ids, rules=self.rules)
        with mock.patch.object(titlenlp, "VERSION", 2):
            out = titlenlp.ensure_facts(self.ids, rules=self.rules)
        self.assertEqual(self.calls, 6)
        self.assertEqual(out[self.ids[0]]["v"], 2)

    def test_rules_edit_marks_all_stale(self):
        titlenlp.ensure_facts(self.ids, rules=self.rules)
        titlenlp.ensure_facts(self.ids, rules=dataclasses.replace(self.rules, digest="edited"))
        self.assertEqual(self.calls, 6)

    def test_unknown_ids_ignored(self):
        self.assertEqual(titlenlp.ensure_facts(["nope"], rules=self.rules), {})


class ServerTests(unittest.TestCase):
    def setUp(self):
        import server
        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        db.open_db(Path(self.tmp.name) / "t.db")
        self.rules_path = Path(self.tmp.name) / "rules.toml"
        shutil.copy(PROJECT_RULES, self.rules_path)
        db.save_fetch("UC1", "Chan", [vid(1, "New Claude 5.5 is here!!"), vid(2, "شرح بايثون")])
        self.videos = [{"id": vid(1)["id"]}, {"id": vid(2)["id"]}]

    def tearDown(self):
        db.close()
        self.tmp.cleanup()

    def cfg(self, enabled=1):
        return SimpleNamespace(nlp_enabled=enabled, nlp_rules=self.rules_path, nlp_clickbait_threshold=0.6)

    def test_attach_facts_enabled(self):
        nlp = self.server.attach_facts(self.videos, self.cfg())
        self.assertEqual(nlp, {"enabled": True, "clickbait_threshold": 0.6})
        self.assertEqual(self.videos[0]["facts"]["kind"], "release")
        self.assertTrue(all("facts" in v for v in self.videos))

    def test_attach_facts_disabled(self):
        self.assertEqual(self.server.attach_facts(self.videos, self.cfg(0)), {"enabled": False})
        self.assertFalse(any("facts" in v for v in self.videos))

    def test_attach_facts_survives_errors(self):
        with mock.patch.object(titlenlp, "ensure_facts", side_effect=RuntimeError("boom")):
            self.assertEqual(self.server.attach_facts(self.videos, self.cfg()), {"enabled": False})
        self.assertFalse(any("facts" in v for v in self.videos))

    def test_broken_then_fixed_rules_file(self):
        self.rules_path.write_text("[entities\n", encoding="utf-8")
        os.utime(self.rules_path, ns=(1, 1))
        self.assertFalse(self.server.attach_facts(self.videos, self.cfg())["enabled"])
        shutil.copy(PROJECT_RULES, self.rules_path)
        os.utime(self.rules_path, ns=(2, 2))
        self.assertTrue(self.server.attach_facts(self.videos, self.cfg())["enabled"])

    def test_collect_includes_nlp_field(self):
        config.load()
        with mock.patch.object(self.server, "read_entries", return_value=[]):
            out = self.server.collect(fetch=False)
        self.assertEqual(out["nlp"]["enabled"], True)


class CliTests(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = titlenlp.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_explain(self):
        code, out, _ = self.run_main("--explain", "New Claude 5.5 is here!!")
        self.assertEqual(code, 0)
        self.assertIn("release", out)
        self.assertIn("Claude", out)

    def test_broken_rules_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            cfgp = Path(d) / "c.toml"
            cfgp.write_text(f'[nlp]\nrules = "{d}/missing.toml"\n', encoding="utf-8")
            code, _, err = self.run_main("--explain", "x", "--config", str(cfgp))
        self.assertEqual(code, 2)
        self.assertIn("missing.toml", err)
        config.load()


class FixtureTests(unittest.TestCase):
    """60+ عنواناً حقيقياً من tally.db صُنّفت يدوياً من قواعد spec §5 (لا من ناتج analyze)."""

    def test_fixture_agreement(self):
        rules = load_rules(PROJECT_RULES)
        entries = json.loads((config.ROOT / "fixtures" / "titles.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(entries), 60)
        mismatch, hard = [], []
        for e in entries:
            f = titlenlp.analyze(e["title"], e["description"], e["short"], rules)
            for key in ("lang", "kind"):
                if f[key] != e[key]:
                    mismatch.append(f"{key}: want {e[key]} got {f[key]} | {e['title']}")
            for key in ("promo", "sponsored"):
                if f[key] != e[key]:
                    hard.append(f"{key}: want {e[key]} got {f[key]} | {e['title']}")
            names = {x["name"] for x in f["ents"]}
            if set(e["ents"]) - names:
                hard.append(f"ents missing {sorted(set(e['ents']) - names)} | {e['title']}")
            if set(e.get("no_ents", ())) & names:     # كيان خاطئ يجب ألا يظهر
                hard.append(f"false entity {sorted(set(e['no_ents']) & names)} | {e['title']}")
        self.assertEqual(hard, [], "\n".join(hard))
        ok = 1 - len(mismatch) / (2 * len(entries))
        self.assertGreaterEqual(ok, 0.90, f"lang/kind agreement {ok:.0%}\n" + "\n".join(mismatch))


if __name__ == "__main__":
    unittest.main()
