import json, re, tempfile, threading, time, unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np

import ai, cluster, config, db, digest, jev, llm, prefs, rag

NOW = datetime(2026, 12, 3, 8, 0, tzinfo=timezone.utc)


def vec(*xs):
    a = np.array(xs, dtype=np.float32)
    return a / np.linalg.norm(a)


def vid(i, ch, hours_ago=1, title=None, short=False, **kw):
    return {"id": f"v{i:010d}", "channel_id": ch, "channel": f"Chan {ch}", "title": title or f"Title {i}",
            "published": (NOW - timedelta(hours=hours_ago)).isoformat(), "short": short, **kw}


class DbCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db.open_db(Path(self.tmp.name) / "t.db")
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(db.close)

    def seed(self, vs):
        by_ch = {}
        for v in vs:
            by_ch.setdefault(v["channel_id"], []).append({**v, "url": "https://www.youtube.com/watch?v=" + v["id"],
                                                          "description": v.get("description", "")})
        for ch, items in by_ch.items():
            db.save_fetch(ch, items[0]["channel"], items)


class Parsing(unittest.TestCase):
    def test_translation_parse_validates(self):
        titles = ["Hello world title", "Second title here"]
        obj = {"items": [{"i": 0, "e": "Hello world ", "t": " مرحبا "}, {"i": 5, "e": "x", "t": "x"},
                         {"i": 1, "e": "Second title", "t": ""}, {"i": "a", "e": "", "t": "y"}, {"e": "", "t": "z"}]}
        self.assertEqual(ai.parse_translations(obj, titles), {0: {"t": "مرحبا"}})
        self.assertEqual(ai.parse_translations("bad", titles), {})

    def test_wrong_echo_is_rejected(self):
        """نموذج يرقّم خطأ أو يتلاعب به عنوان: النتيجة لا تُسند لعنوان غيره."""
        titles = ["Alpha title one", "Beta title two"]
        shifted = {"items": [{"i": 0, "e": "Beta title t", "t": "x"}, {"i": 1, "e": "", "t": "y"}]}
        self.assertEqual(ai.parse_translations(shifted, titles), {})
        cl = {"items": [{"i": 0, "e": "Beta title t", "clickbait": 1, "kind": "promo", "promo": True, "recycled": False}]}
        self.assertEqual(ai.parse_classes(cl, titles), {})

    def test_class_parse_clamps_and_defaults(self):
        obj = {"items": [{"i": 0, "e": "Some title", "clickbait": 7, "kind": "weird", "promo": 1, "recycled": 0,
                          "reason": "r" * 500}]}
        r = ai.parse_classes(obj, ["Some title here"])[0]
        self.assertEqual((r["cb"], r["kind"], r["promo"], r["recycled"]), (1.0, "other", True, False))
        self.assertLessEqual(len(r["reason"]), 160)

    def test_needs_translation(self):
        self.assertTrue(ai.needs_translation("GPT-5 is here"))
        self.assertFalse(ai.needs_translation("أخبار الذكاء الاصطناعي اليوم"))
        self.assertFalse(ai.needs_translation("2025"))

    def test_ambiguity_only_for_grey_zone(self):
        self.assertFalse(ai.is_ambiguous({"facts": {"cb": 0.0, "kind": "release"}}))
        self.assertTrue(ai.is_ambiguous({"facts": {"cb": 0.5, "kind": "release"}}))
        self.assertFalse(ai.is_ambiguous({"facts": {"cb": 0.0, "kind": "other"}}))   # "other" هو الغالب: ليس التباساً
        self.assertTrue(ai.is_ambiguous({"facts": {"cb": 0.0, "sponsored": True}}))
        self.assertFalse(ai.is_ambiguous({"facts": {"cb": 0.5, "kind": "other"}, "short": True}))
        self.assertFalse(ai.is_ambiguous({"facts": {"cb": 0.95, "kind": "release"}}))

    def test_insights_parse(self):
        r = ai.parse_insights({"points": [{"t": 65, "text": "a."}, {"t": -1, "text": "b"}, {"text": " "}, {"text": "c costs $20"}],
                               "decision": "nonsense", "reason": "ok"})
        self.assertEqual([p["t"] for p in r["points"]], [65, None, None])
        self.assertEqual(len(r["points"]), 3)        # نقطة تنتهي برقم أو اسم نموذج صالحة: لا تُسقَط
        self.assertEqual(r["decision"], "skim")
        with self.assertRaises(llm.LLMError):
            ai.parse_insights({"points": []})

    def test_timed_text_covers_whole_video_when_thinned(self):
        segs = [(float(i * 5), "word " * 10) for i in range(2200)]       # ~3 ساعات
        t = ai.timed_text(segs, max_chars=11000)
        lines = t.splitlines()
        self.assertTrue(lines[0].startswith("[00:00]"))
        self.assertIn("[183:", lines[-1])                                 # آخر نافذة قريبة من النهاية لا من الدقيقة 100
        self.assertLessEqual(len(t), 11500)

    def test_timed_text_short_video_untouched(self):
        t = ai.timed_text([(0.0, "a b"), (65.0, "c d")])
        self.assertEqual(t, "[00:00] a b\n[01:05] c d")


class Pipeline(DbCase):
    def cfg(self, **kw):
        base = dict(ai_enabled=1, ai_model="m", summary_model="m", ai_embed_model="e", ai_batch=2, ai_keep_alive="1m",
                    summary_lang="Arabic", ai_translate=1, ai_classify=1)
        base.update(kw)
        return config.Config(**{**config.Config().__dict__, **base})

    FAKE_TR = staticmethod(lambda prompt, schema, **kw: {"items": [
        {"i": int(k), "e": t[:12], "t": f"ترجمة {k}"} for k, t in re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)]})

    def test_translate_is_cached_and_batched(self):
        vs = [vid(i, "A", title=f"English title {i}") for i in range(3)]
        self.seed(vs)
        cfg = self.cfg()
        calls = mock.Mock(side_effect=self.FAKE_TR)
        with mock.patch.object(llm, "chat_json", calls), mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.translate_missing(vs, cfg), 3)
            self.assertEqual(calls.call_count, 2)                 # دفعتان: 2 + 1
            self.assertEqual(ai.translate_missing(vs, cfg), 0)    # لا إعادة
            self.assertEqual(len(ai.load_translations([v["id"] for v in vs])), 3)

    def test_translate_redoes_when_title_changes(self):
        v = vid(1, "A", title="Old title here")
        self.seed([v])
        cfg = self.cfg()
        with mock.patch.object(llm, "chat_json", self.FAKE_TR), mock.patch.object(config, "current", return_value=cfg):
            ai.translate_missing([v], cfg)
            self.assertEqual(ai.translate_missing([{**v, "title": "New title here"}], cfg), 1)

    def test_dropped_item_is_retried_alone_then_marked_failed_never_looped(self):
        vs = [vid(i, "A", title=f"English title {i}") for i in range(3)]
        self.seed(vs)
        cfg = self.cfg(ai_batch=3)
        calls = []

        def flaky(prompt, schema, **kw):          # يُسقط دائماً أول عنوان "English title 0"
            calls.append(prompt)
            return {"items": [{"i": int(k), "e": t[:12], "t": "ترجمة"} for k, t in
                              re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M) if "title 0" not in t]}
        with mock.patch.object(llm, "chat_json", flaky), mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.translate_missing(vs, cfg), 2 + 0)
            n = len(calls)
            self.assertEqual(ai.translate_missing(vs, cfg), 0)    # علامة الفشل: لا إعادة أبدية
            self.assertEqual(len(calls), n)
            self.assertEqual(len(ai.load_translations([v["id"] for v in vs])), 2)
            self.assertEqual(ai._translate_todo(vs, cfg), [])

    def test_bad_json_splits_batch_and_isolates_the_poison_item(self):
        vs = [vid(i, "A", title=f"English title {i}") for i in range(4)]
        self.seed(vs)
        cfg = self.cfg(ai_batch=4)

        def poison(prompt, schema, **kw):
            if "title 2" in prompt and prompt.count("\n[") > 0:      # أي دفعة تضم العنوان 2 مع غيره تفسد
                raise llm.LLMError("The model returned invalid JSON.", bad=True)
            if "title 2" in prompt:
                raise llm.LLMError("The model returned invalid JSON.", bad=True)
            return self.FAKE_TR(prompt, schema)
        with mock.patch.object(llm, "chat_json", poison), mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.translate_missing(vs, cfg), 3)
            self.assertEqual(ai._translate_todo(vs, cfg), [])

    def test_infrastructure_error_propagates_without_marking(self):
        v = vid(1, "A", title="English title")
        self.seed([v])
        cfg = self.cfg()
        with mock.patch.object(llm, "chat_json", side_effect=llm.LLMError("Ollama isn't running.")), \
                mock.patch.object(config, "current", return_value=cfg):
            with self.assertRaises(llm.LLMError):
                ai.translate_missing([v], cfg)
            self.assertEqual(len(ai._translate_todo([v], cfg)), 1)

    def test_embed_missing_stores_normalized_and_skips_done(self):
        vs = [vid(1, "A", title="alpha"), vid(2, "B", title="beta")]
        self.seed(vs)
        cfg = self.cfg()
        embed = mock.Mock(side_effect=lambda texts, model=None, bg=False: [[3.0, 4.0] for _ in texts])
        with mock.patch.object(llm, "embed", embed), mock.patch.object(llm, "embed_ready", return_value=True), \
                mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.embed_missing(vs, cfg), 2)
            self.assertEqual(ai.embed_missing(vs, cfg), 0)
            got = ai.load_vectors([v["id"] for v in vs], model="e")
        self.assertAlmostEqual(float(np.linalg.norm(got[vs[0]["id"]])), 1.0, places=5)
        self.assertEqual(embed.call_count, 1)

    def test_embed_missing_reports_unavailable_model(self):
        cfg = self.cfg()
        with mock.patch.object(llm, "embed_ready", return_value=False), mock.patch.object(config, "current", return_value=cfg):
            with self.assertRaises(llm.LLMError) as cm:
                ai.embed_missing([vid(1, "A")], cfg)
        self.assertIn("ollama pull", str(cm.exception))

    def test_vectors_of_other_model_are_ignored(self):
        v = vid(1, "A")
        self.seed([v])
        db.emb_put([(v["id"], "old", "h", vec(1, 0).tobytes())])
        self.assertEqual(ai.load_vectors([v["id"]], model="new"), {})

    def test_classify_only_ambiguous_and_stores(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5, "kind": "release"})
        b = vid(2, "B", title="Clear", facts={"cb": 0.0, "kind": "release"})
        self.seed([a, b])
        cfg = self.cfg()
        fake = mock.Mock(return_value={"items": [{"i": 0, "e": "Maybe bait ", "clickbait": 0.9, "kind": "news",
                                                  "promo": False, "recycled": True, "reason": "vague"}]})
        with mock.patch.object(llm, "chat_json", fake), mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.classify_missing([a, b], cfg), 1)
            cl = ai.load_classes([a["id"], b["id"]])
        self.assertEqual(cl[a["id"]]["cb"], 0.9)
        self.assertNotIn(b["id"], cl)

    JEV_ANS = {"clickbait": {"type": "noul", "noul": 0.83}, "promo": {"type": "noul", "noul": 0.1},
               "recycled": {"type": "noul", "noul": 0.7},
               "kind": {"type": "choice", "choice": "review", "probabilities": {}}}

    def test_classify_with_jev_backend(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5})
        self.seed([a])
        cfg = self.cfg(ai_classify_backend="jev")
        decide = mock.Mock(return_value=self.JEV_ANS)
        ollama = mock.Mock()
        with mock.patch.object(jev, "model_name", return_value="jevos-v4"), mock.patch.object(jev, "decide", decide), \
                mock.patch.object(llm, "chat_json", ollama), mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.classify_missing([a], cfg), 1)
            cl = ai.load_classes([a["id"]])
            self.assertEqual(ai._classify_todo([a], cfg), [])          # لا إعادة
        ollama.assert_not_called()
        self.assertIn("Maybe bait title", decide.call_args[0][0])
        self.assertEqual(cl[a["id"]]["cb"], 0.83)
        self.assertEqual(cl[a["id"]]["kind"], "other")        # النوع يبقى للقواعد
        self.assertNotIn("kind", decide.call_args[0][1])
        self.assertFalse(cl[a["id"]]["promo"])
        self.assertTrue(cl[a["id"]]["recycled"])
        self.assertEqual(db.ai_get("classify", [a["id"]])[a["id"]]["model"], "jev:jevos-v4")

    def test_jev_down_falls_back_to_ollama(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5})
        self.seed([a])
        cfg = self.cfg(ai_classify_backend="jev")
        fake = mock.Mock(return_value={"items": [{"i": 0, "e": "Maybe bait ", "clickbait": 0.4, "kind": "news",
                                                  "promo": False, "recycled": False, "reason": "ok"}]})
        with mock.patch.object(jev, "model_name", return_value=None), mock.patch.object(llm, "chat_json", fake), \
                mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.classify_missing([a], cfg), 1)
            self.assertEqual(ai.load_classes([a["id"]])[a["id"]]["cb"], 0.4)
        self.assertEqual(db.ai_get("classify", [a["id"]])[a["id"]]["model"], "m")

    def test_jev_rejected_item_is_marked_failed_not_fatal(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5})
        b = vid(2, "B", title="Another maybe", facts={"cb": 0.5})
        self.seed([a, b])
        cfg = self.cfg(ai_classify_backend="jev")
        def decide(state, q, c):
            if "Another" in state:
                raise llm.LLMError("jev answered 422.", bad=True)
            return self.JEV_ANS
        with mock.patch.object(jev, "model_name", return_value="jevos-v4"), mock.patch.object(jev, "decide", decide), \
                mock.patch.object(config, "current", return_value=cfg):
            self.assertEqual(ai.classify_missing([a, b], cfg), 1)
            self.assertEqual(set(ai.load_classes([a["id"], b["id"]])), {a["id"]})
            self.assertEqual(ai._classify_todo([a, b], cfg), [])       # المرفوض لا يُعاد بلا نهاية

    def test_jev_server_dying_stops_the_stage(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5})
        self.seed([a])
        cfg = self.cfg(ai_classify_backend="jev")
        with mock.patch.object(jev, "model_name", return_value="jevos-v4"), \
                mock.patch.object(jev, "decide", side_effect=llm.LLMError("jev isn't running.")), \
                mock.patch.object(config, "current", return_value=cfg):
            with self.assertRaises(llm.LLMError):
                ai.classify_missing([a], cfg)
            self.assertEqual(len(ai._classify_todo([a], cfg)), 1)      # لم يُعلَّم فاشلاً: يُعاد لاحقاً

    def test_parse_jev_rejects_incomplete_answers(self):
        self.assertIsNone(ai.parse_jev({"clickbait": {"noul": 0.5}}))
        self.assertIsNone(ai.parse_jev({**self.JEV_ANS, "promo": {"noul": "x"}}))

    def test_failed_classification_marker_is_not_displayed(self):
        a = vid(1, "A", title="Maybe bait title", facts={"cb": 0.5})
        self.seed([a])
        cfg = self.cfg()
        with mock.patch.object(llm, "chat_json", return_value={"items": []}), mock.patch.object(config, "current", return_value=cfg):
            ai.classify_missing([a], cfg)
            self.assertEqual(ai.load_classes([a["id"]]), {})
            self.assertEqual(ai._classify_todo([a], cfg), [])

    def test_stage_failure_backs_off_and_reports(self):
        ai._down.clear(); ai._errors.clear()
        boom = mock.Mock(side_effect=llm.LLMError("Ollama isn't running."))
        ai._stage("embed", boom, [], self.cfg())
        ai._stage("embed", boom, [], self.cfg())     # الثانية ضمن فترة التراجع: لا استدعاء
        self.assertEqual(boom.call_count, 1)
        st = ai.status()
        self.assertIn("Ollama", st["errors"]["embed"])
        self.assertIn("embed", st["paused"])
        ai._pending["embed"] = 500
        self.assertEqual(ai.status()["pending"]["embed"], 0)    # المتوقفة مؤقتاً لا تُحتسب: الواجهة لا تدور
        ai._pending["embed"] = 0
        ai._down.clear(); ai._errors.clear()

    def test_annotate_degrades_without_vectors(self):
        vs = [vid(1, "A", title="English title")]
        self.seed(vs)
        cfg = self.cfg()
        with mock.patch.object(config, "current", return_value=cfg):
            r = ai.annotate(vs, cfg)
        self.assertTrue(r["meta"]["enabled"])
        self.assertEqual(r["vecs"], {})
        self.assertNotIn("ai", vs[0])

    def test_annotate_disabled(self):
        r = ai.annotate([vid(1, "A")], self.cfg(ai_enabled=0))
        self.assertFalse(r["meta"]["enabled"])

    def test_annotate_attaches_translation_class_and_echo(self):
        old, new = vid(1, "A", hours_ago=100, title="Old take"), vid(2, "B", hours_ago=1, title="New take")
        self.seed([old, new])
        cfg = self.cfg()
        db.emb_put([(v["id"], "e", "h", vec(1, 0.01).tobytes()) for v in (old, new)])
        db.ai_put("translate", [(new["id"], "h", "m", json.dumps({"t": "ترجمة"}))])
        db.ai_put("classify", [(new["id"], "h", "m", json.dumps({"cb": 0.8, "kind": "news", "promo": False,
                                                                "recycled": True, "reason": "r"}))])
        with mock.patch.object(config, "current", return_value=cfg):
            ai.annotate([old, new], cfg)
        a = new["ai"]
        self.assertEqual((a["tr"], a["cb"], a["recycled"], a["echo"]["id"]), ("ترجمة", 0.8, True, old["id"]))
        self.assertNotIn("echo", old.get("ai", {}))


class Echoes(unittest.TestCase):
    def test_only_older_by_gap_and_above_threshold(self):
        a, b, c = vid(1, "A", 100), vid(2, "B", 1), vid(3, "C", 2)
        vecs = {a["id"]: vec(1, 0), b["id"]: vec(1, 0.05), c["id"]: vec(0, 1)}
        e = ai.find_echoes([a, b, c], vecs, 0.9)
        self.assertEqual(e[b["id"]]["of"], a["id"])
        self.assertNotIn(c["id"], e)
        self.assertNotIn(a["id"], e)

    def test_simultaneous_coverage_is_not_an_echo(self):
        a, b = vid(1, "A", 2), vid(2, "B", 1)
        self.assertEqual(ai.find_echoes([a, b], {a["id"]: vec(1, 0), b["id"]: vec(1, 0)}, 0.9), {})


class Semantic(unittest.TestCase):
    def test_merges_same_meaning_across_languages_and_keeps_tfidf(self):
        a, b, c, d = vid(1, "A", 5), vid(2, "B", 4), vid(3, "C", 3), vid(4, "D", 2)
        vecs = {a["id"]: vec(1, 0), b["id"]: vec(0.98, 0.1), c["id"]: vec(0, 1), d["id"]: vec(0.05, 1)}
        out = cluster.semantic_stories([a, b, c, d], vecs, {}, threshold=0.9)
        self.assertEqual(sorted(map(sorted, out.values())), sorted([[a["id"], b["id"]], [c["id"], d["id"]]]))
        self.assertIn(a["id"], out)    # المعرّف = أقدم فيديو

    def test_union_with_tfidf_groups(self):
        a, b, c = vid(1, "A", 5), vid(2, "B", 4), vid(3, "C", 3)
        base = {a["id"]: [a["id"], b["id"]]}
        vecs = {b["id"]: vec(1, 0), c["id"]: vec(1, 0.01)}      # a بلا متجه
        out = cluster.semantic_stories([a, b, c], vecs, base, threshold=0.9)
        self.assertEqual(out, {a["id"]: [a["id"], b["id"], c["id"]]})

    def test_single_channel_is_not_a_story(self):
        a, b = vid(1, "A", 5), vid(2, "A", 4)
        self.assertEqual(cluster.semantic_stories([a, b], {a["id"]: vec(1, 0), b["id"]: vec(1, 0)}, {}, 0.5), {})

    def test_size_cap_refuses_mega_merge(self):
        vs = [vid(i, "ABCDEFGHIJ"[i % 10], 20 - i) for i in range(6)]
        base = {vs[0]["id"]: [v["id"] for v in vs[:3]], vs[3]["id"]: [v["id"] for v in vs[3:]]}
        vecs = {v["id"]: vec(1, 0.001 * i) for i, v in enumerate(vs)}
        out = cluster.semantic_stories(vs, vecs, base, threshold=0.5, max_size=4)
        self.assertEqual(sorted(len(m) for m in out.values()), [3, 3])

    def test_window_blocks_far_apart_videos(self):
        a, b = vid(1, "A", 500), vid(2, "B", 1)
        self.assertEqual(cluster.semantic_stories([a, b], {a["id"]: vec(1, 0), b["id"]: vec(1, 0)}, {}, 0.5), {})

    def test_shorts_ignored(self):
        a, b = vid(1, "A", 3, short=True), vid(2, "B", 2)
        self.assertEqual(cluster.semantic_stories([a, b], {a["id"]: vec(1, 0), b["id"]: vec(1, 0)}, {}, 0.5), {})


class Prefs(unittest.TestCase):
    def ev(self, vid_, action="open", days=0):
        return {"video_id": vid_, "action": action, "ts": NOW.timestamp() - days * 86400}

    def test_needs_minimum_positives(self):
        vecs = {"a": vec(1, 0), "b": vec(1, 0.1)}
        p, n = prefs.profile(vecs, [self.ev("a"), self.ev("b")], NOW.timestamp())
        self.assertIsNone(p)
        self.assertEqual(n, 2)

    def test_profile_points_toward_liked_and_away_from_disliked(self):
        vecs = {"a": vec(1, 0), "b": vec(1, 0.1), "c": vec(1, -0.1), "x": vec(0, 1)}
        evs = [self.ev("a"), self.ev("b"), self.ev("c"), self.ev("x", "dislike")]
        p, _ = prefs.profile(vecs, evs, NOW.timestamp())
        self.assertGreater(float(vecs["a"] @ p), 0.8)
        self.assertLess(float(vecs["x"] @ p), 0.1)

    def test_decay_prefers_recent(self):
        vecs = {"o": vec(0, 1), "n1": vec(1, 0), "n2": vec(1, 0.05), "n3": vec(1, -0.05)}
        evs = [self.ev("o", days=60)] + [self.ev(k) for k in ("n1", "n2", "n3")]
        p, _ = prefs.profile(vecs, evs, NOW.timestamp())
        self.assertGreater(float(vecs["n1"] @ p), 0.95)

    def test_repeat_opens_do_not_multiply(self):
        vecs = {"a": vec(1, 0), "b": vec(0, 1), "c": vec(0.7, 0.7)}
        p, n = prefs.profile(vecs, [self.ev("a")] * 50 + [self.ev("b"), self.ev("c")], NOW.timestamp())
        self.assertEqual(n, 3)
        self.assertLess(abs(float(vecs["a"] @ p) - float(vecs["b"] @ p)), 0.5)

    def test_fits_are_percentile_ranks(self):
        vecs = {str(i): vec(1, i * 0.2) for i in range(6)}
        f = prefs.fits(vecs, vec(1, 0), list(vecs))
        self.assertEqual((f["0"], f["5"]), (100, 0))
        self.assertEqual(prefs.fits(vecs, None, list(vecs)), {})
        self.assertEqual(prefs.fits(vecs, vec(1, 0), ["0", "1"]), {})


class Rag(DbCase):
    def cfg(self, **kw):
        base = dict(ai_enabled=1, ai_model="m", summary_model="m", ai_embed_model="", retention_days=45, summary_lang="Arabic")
        base.update(kw)
        return config.Config(**{**config.Config().__dict__, **base})

    def test_keyword_fallback_answers_with_citations(self):
        now = datetime.now(timezone.utc)
        vs = [dict(vid(1, "A", title="Claude 5 released today"), published=(now - timedelta(hours=2)).isoformat()),
              dict(vid(2, "B", title="Cooking pasta"), published=(now - timedelta(hours=3)).isoformat())]
        self.seed(vs)
        cfg = self.cfg()
        seen = {}

        def fake(prompt, schema, **kw):
            seen["p"] = prompt
            return {"answer": "Claude 5 was released [1].", "used": [1]}
        with mock.patch.object(llm, "chat_json", fake), mock.patch.object(config, "current", return_value=cfg):
            r = rag.ask("what about Claude 5", cfg)
        self.assertEqual(r["mode"], "keyword")
        self.assertEqual(r["sources"][0]["id"], vs[0]["id"])
        self.assertTrue(r["sources"][0]["cited"])
        self.assertIn("Claude 5 released today", seen["p"])
        self.assertNotIn("Cooking pasta", seen["p"])    # لا يصل نص غير مرتبط للنموذج

    def test_nothing_relevant_skips_the_model(self):
        now = datetime.now(timezone.utc)
        self.seed([dict(vid(1, "A", title="Cooking pasta"), published=now.isoformat())])
        cfg = self.cfg()
        boom = mock.Mock(side_effect=AssertionError("model must not be called"))
        with mock.patch.object(llm, "chat_json", boom), mock.patch.object(config, "current", return_value=cfg):
            r = rag.ask("quantum chromodynamics", cfg)
        self.assertEqual(r["sources"], [])

    def test_short_question_rejected(self):
        with self.assertRaises(llm.LLMError):
            rag.ask("a", self.cfg())


class DigestAI(unittest.TestCase):
    def test_score_prefers_more_channels_then_fit(self):
        mk = lambda n, fit: {"channels": n, "members": [dict(vid(i, f"C{i}", 2), ai={"fit": fit}) for i in range(n)]}
        now = NOW.timestamp()
        self.assertGreater(digest.story_score(mk(3, 10), now), digest.story_score(mk(2, 100), now))
        self.assertGreater(digest.story_score(mk(2, 95), now), digest.story_score(mk(2, 5), now))

    def test_ai_clickbait_overrides_rules(self):
        v = dict(vid(1, "A"), facts={"cb": 0.9}, ai={"cb": 0.1})
        self.assertEqual(digest._cb(v), 0.1)

    def test_compare_new_and_grew(self):
        mk = lambda sid, n: {"id": sid, "channels": n, "lead": {"title": sid}, "members": [{"id": f"{sid}{k}"} for k in range(n)]}
        prev = {"date": "2026-12-02", "stories": [{"id": "s1", "title": "s1", "channels": 2, "members": ["s10", "s11"]}]}
        ch = digest.compare([mk("s1", 3), mk("s2", 2)], prev)
        self.assertEqual([x["id"] for x in ch["new"]], ["s2"])
        self.assertEqual((ch["grew"][0]["from"], ch["grew"][0]["to"]), (2, 3))
        self.assertIsNone(digest.compare([mk("s1", 3)], None))

    def test_brief_reused_when_inputs_same_and_failure_is_graceful(self):
        cfg = config.Config(**{**config.Config().__dict__, "ai_enabled": 1, "ai_model": "m", "summary_model": "m"})
        top = [{"lead": {"title": "T"}, "channels": 2, "summary": {"points": ["p"]}}]
        sig = ai._h("m", cfg.summary_lang, digest.brief_inputs(top))
        boom = mock.Mock(side_effect=AssertionError("must reuse"))
        with mock.patch.object(llm, "chat_json", boom):
            self.assertEqual(digest.make_brief(top, cfg, {"brief": ["x"], "brief_sig": sig}), (["x"], sig))
        with mock.patch.object(llm, "chat_json", side_effect=llm.LLMError("down")):
            self.assertEqual(digest.make_brief(top, cfg, None), (None, ""))
        with mock.patch.object(llm, "chat_json", return_value={"lines": ["a", "b", "c", "d"]}):
            self.assertEqual(digest.make_brief(top, cfg, None)[0], ["a", "b", "c"])

    def test_render_includes_brief_changes_and_translation_escaped(self):
        d = {"date": "2026-12-03", "hours": 24, "total": 1, "channels": 1, "more_stories": 0, "sections": [],
             "brief": ["<b>x</b>"], "changes": {"since": "2026-12-02", "new": [{"id": "s", "title": "<i>n</i>", "channels": 2}],
                                                "grew": []},
             "stories": [{"id": "s", "channels": 2, "members": [], "lead": dict(vid(1, "A"), ai={"tr": "<script>"}),
                          "summary": None, "error": None}]}
        d["stories"][0]["members"] = [d["stories"][0]["lead"]]
        page = digest.render_html(d)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<b>x</b>", page)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)
        self.assertIn("In brief", page)
        msgs = "\n".join(digest.render_messages(d))
        self.assertIn("In brief", msgs)
        self.assertNotIn("<script>", msgs)


class Fixes(DbCase):
    """تغطية لما كشفته المراجعة: الأولوية، ثبات معرّف القصة، الاسترجاع، السلاسل، التضمين المحلي، النشرة كاملة."""

    def test_interactive_request_jumps_ahead_of_queued_background(self):
        order, started = [], threading.Event()
        hold = threading.Event()

        def work(name, bg, wait_for=None):
            with llm._Slot(bg):
                order.append(name)
                if wait_for:
                    started.set()
                    wait_for.wait(3)
        t1 = threading.Thread(target=work, args=("bg-running", True, hold))
        t1.start()
        started.wait(2)
        t2 = threading.Thread(target=work, args=("bg-next", True))
        t2.start()
        time.sleep(0.2)
        t3 = threading.Thread(target=work, args=("user", False))
        t3.start()
        time.sleep(0.2)
        hold.set()
        for th in (t1, t2, t3):
            th.join(5)
        self.assertEqual(order[0], "bg-running")
        self.assertLess(order.index("user"), order.index("bg-next"))

    def test_story_id_stays_the_tfidf_id_when_older_video_joins_by_meaning(self):
        a, b, c = vid(1, "A", 9), vid(2, "B", 5), vid(3, "C", 4)
        base = {b["id"]: [b["id"], c["id"]]}
        vecs = {a["id"]: vec(1, 0), b["id"]: vec(1, 0.01), c["id"]: vec(1, 0.02)}
        out = cluster.semantic_stories([a, b, c], vecs, base, 0.9)
        self.assertEqual(list(out), [b["id"]])
        self.assertEqual(out[b["id"]][0], a["id"])

    def test_numbered_series_is_not_an_echo_but_other_channel_is(self):
        old = vid(1, "A", 100, title="This Week in AI #44")
        same = vid(2, "A", 1, title="This Week in AI #45")
        other = vid(3, "B", 1, title="Totally copied weekly AI news")
        vecs = {v["id"]: vec(1, 0) for v in (old, same, other)}
        e = ai.find_echoes([old, same, other], vecs, 0.9)
        self.assertNotIn(same["id"], e)
        self.assertEqual(e[other["id"]]["of"], old["id"])

    def test_embed_ready_prefers_local_folder(self):
        cfg = config.Config(**{**config.Config().__dict__, "ai_embed_model": "bge-m3", "ai_embed_path": "/nonexistent"})
        self.assertFalse(llm.embed_ready(cfg))
        cfg = config.Config(**{**config.Config().__dict__, "ai_embed_model": ""})
        self.assertFalse(llm.embed_ready(cfg))
        import embed_local
        with mock.patch.object(embed_local, "available", return_value=True):
            cfg = config.Config(**{**config.Config().__dict__, "ai_embed_model": "bge-m3", "ai_embed_path": "/x"})
            self.assertTrue(llm.embed_ready(cfg))
            with mock.patch.object(config, "current", return_value=cfg), \
                    mock.patch.object(embed_local, "encode", return_value=[[1.0, 0.0]]) as enc, \
                    mock.patch.object(llm, "_post", side_effect=AssertionError("must not call Ollama")):
                self.assertEqual(llm.embed(["x"]), [[1.0, 0.0]])
                enc.assert_called_once()

    def test_schedule_marks_window_but_keeps_older_for_embedding(self):
        cfg = config.Config(**{**config.Config().__dict__, "ai_enabled": 1, "ai_window_hours": 72})
        now = datetime.now(timezone.utc)
        vs = [dict(vid(1, "A"), published=(now - timedelta(hours=1)).isoformat()),
              dict(vid(2, "A"), published=(now - timedelta(days=10)).isoformat())]
        with mock.patch.object(config, "current", return_value=cfg):
            ai.schedule(vs)
        self.assertEqual({i["id"]: i["w"] for i in ai._snapshot}, {vs[0]["id"]: True, vs[1]["id"]: False})
        ai._wake.clear()

    def test_run_once_translates_only_window_but_embeds_all(self):
        cfg = config.Config(**{**config.Config().__dict__, "ai_enabled": 1, "ai_model": "m", "summary_model": "m",
                               "ai_embed_model": "e", "ai_classify": 0})
        vs = [vid(1, "A", title="Recent English title"), vid(2, "A", title="Old English title")]
        self.seed(vs)
        items = [{"id": vs[0]["id"], "title": vs[0]["title"], "channel": "c", "w": True},
                 {"id": vs[1]["id"], "title": vs[1]["title"], "channel": "c", "w": False}]
        embedded = []
        fake_embed = lambda texts, model=None, bg=False: (embedded.extend(texts), [[1.0, 0.0]] * len(texts))[1]
        with mock.patch.object(llm, "chat_json", Pipeline.FAKE_TR), mock.patch.object(llm, "embed", fake_embed), \
                mock.patch.object(llm, "embed_ready", return_value=True), mock.patch.object(config, "current", return_value=cfg):
            ai._down.clear()
            ai.run_once(items, cfg)
            n_tr = len(ai.load_translations([v["id"] for v in vs]))
        self.assertEqual(n_tr, 1)
        self.assertEqual(len(embedded), 2)

    def test_rag_semantic_filters_unrelated_and_includes_unembedded_keyword_match(self):
        now = datetime.now(timezone.utc)
        pub = lambda h: (now - timedelta(hours=h)).isoformat()
        rel, off, old = (dict(vid(1, "A", title="Claude release notes"), published=pub(2)),
                         dict(vid(2, "B", title="Cooking pasta"), published=pub(3)),
                         dict(vid(3, "C", title="Claude agents deep dive"), published=pub(24 * 20)))
        self.seed([rel, off, old])
        cfg = config.Config(**{**config.Config().__dict__, "ai_embed_model": "e", "ai_embed_path": "/x", "ai_enabled": 1})
        db.emb_put([(rel["id"], "e", "h", vec(1, 0).tobytes()), (off["id"], "e", "h", vec(0, 1).tobytes())])
        with mock.patch.object(llm, "embed_ready", return_value=True), mock.patch.object(config, "current", return_value=cfg), \
                mock.patch.object(llm, "embed", return_value=[[1.0, 0.0]]):
            hits, sem = rag.retrieve("Claude release", [rel, off, old], cfg)
        ids = [v["id"] for _, v in hits]
        self.assertTrue(sem)
        self.assertEqual(ids[0], rel["id"])
        self.assertNotIn(off["id"], ids)      # بعيد دلالياً فلا يصل للنموذج
        self.assertIn(old["id"], ids)         # بلا تضمين لكن مطابقته المعجمية قوية: لا يُحرم

    def test_rag_story_summaries_map_members(self):
        sums = {"story:s1": {"members": ["a", "b"], "points": ["p"]}, "a": {"points": ["own"]}}
        m = rag.story_summaries(sums)
        self.assertEqual(set(m), {"a", "b"})
        self.assertEqual(rag._summary_for("a", m, sums)["points"], ["own"])

    def test_digest_end_to_end_with_ai_enabled_writes_snapshot_and_compares(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = config.Config(**{**config.Config().__dict__, "ai_enabled": 1, "ai_model": "m", "summary_model": "m",
                                   "digest_dir": Path(d), "digest_top": 2, "digest_summarize": 0})
            def mk(i, ch, h, base=NOW):
                pub = (base - timedelta(hours=h)).isoformat()
                return dict(vid(i, ch), published=pub, section="AI", story="s1", url="u")
            data = {"videos": [mk(1, "A", 3), mk(2, "B", 2)], "seen": [], "sections": ["AI"]}
            with mock.patch.object(config, "current", return_value=cfg), \
                    mock.patch.object(llm, "chat_json", return_value={"lines": ["line one", "line two"]}):
                one = digest.build(data, cfg, now=NOW.timestamp())
                self.assertEqual(one["brief"], ["line one", "line two"])
                self.assertIsNone(one["changes"])
                digest.write_files(one, cfg, "<p>", ["m"])
                self.assertTrue((Path(d) / "2026-12-03.json").exists())
                tomorrow = NOW + timedelta(days=1)
                data = {"videos": [mk(1, "A", 3, tomorrow), mk(2, "B", 2, tomorrow), mk(3, "C", 1, tomorrow)],
                        "seen": [], "sections": ["AI"]}
                nxt = digest.build(data, cfg, now=tomorrow.timestamp())
            self.assertEqual(nxt["changes"]["since"], "2026-12-03")
            self.assertEqual(nxt["changes"]["grew"][0]["to"], 3)

    def test_collect_memo_key_changes_when_vectors_change_with_same_count(self):
        import server
        cfg = config.Config(**{**config.Config().__dict__})
        vs = [vid(1, "A", 3, title="alpha beta"), vid(2, "B", 2, title="gamma delta")]
        server._stories_memo.update(key=None, value=None)
        same = server.cached_stories(vs, {vs[0]["id"]: vec(1, 0), vs[1]["id"]: vec(0, 1)}, cfg)
        merged = server.cached_stories(vs, {vs[0]["id"]: vec(1, 0), vs[1]["id"]: vec(1, 0.01)}, cfg)
        self.assertEqual(same, {})
        self.assertEqual(len(merged), 1)
        server._stories_memo.update(key=None, value=None)


class LLM(unittest.TestCase):
    def test_chat_model_falls_back_to_summary_model(self):
        c = config.Config(**{**config.Config().__dict__, "ai_model": "", "summary_model": "s"})
        self.assertEqual(llm.chat_model(c), "s")
        c = config.Config(**{**config.Config().__dict__, "ai_model": "x"})
        self.assertEqual(llm.chat_model(c), "x")

    def test_embed_requires_model_and_count_match(self):
        c = config.Config(**{**config.Config().__dict__, "ai_embed_model": ""})
        with mock.patch.object(config, "current", return_value=c):
            with self.assertRaises(llm.LLMError):
                llm.embed(["a"])
        c = config.Config(**{**config.Config().__dict__, "ai_embed_model": "e"})
        with mock.patch.object(config, "current", return_value=c), mock.patch.object(llm, "_post", return_value={"embeddings": [[1]]}):
            with self.assertRaises(llm.LLMError):
                llm.embed(["a", "b"])

    def test_invalid_json_is_an_error(self):
        with mock.patch.object(llm, "chat", return_value="not json"):
            with self.assertRaises(llm.LLMError):
                llm.chat_json("p", {})


if __name__ == "__main__":
    unittest.main()
