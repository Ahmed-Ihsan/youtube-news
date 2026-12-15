# SDD ledger — plan: docs/superpowers/plans/2026-12-03-title-nlp.md

Setup: not a git repo; no worktree; ledger is this file. Baseline: 29 tests pass.
Pre-flight: T1→T6 (config fields consumed by attach_facts: nlp_enabled/nlp_rules/nlp_clickbait_threshold) ok; T2→T3/T4 (Rules, Term, norm/fold) ok; T3→T4 (analyze skeleton, compact) ok; T4→T5 (analyze, compact) ok; T5→T6 (ensure_facts, get_rules) ok; T6→T7 (data.nlp, video.facts) ok.

Task 1: complete (config.py/config.toml/test_config.py; tests: python3 -m unittest -> 33/33 pass)
Task 2: complete (titlenlp.py matching section, titlenlp.toml; tests: python3 -m unittest -> 39/39 pass)
Task 2: Ruling: added Entity.weak_release (TOML key weak_release=false on gaming entities) and Rules.alias_index — plan test "My new car in GTA"=other conflicts with GTA being a seeded entity, and real data has "سيارتي الجديدة في قراند"; flag keeps weak words (new/جديد) from licensing release on gaming entities — cost if wrong: one TOML key
Task 3: complete (analyze part 1; tests: python3 -m unittest test_titlenlp -> 13/13 pass)
Task 4: complete (analyze part 2; tests: python3 -m unittest -> 52/52 pass)
Task 4: Ruling: added "*" wildcard (0-3 words) to term_pattern so death_question matches "is Cursor dead" per spec 5.7 — plan listed only contiguous phrases; cost if wrong: one regex branch
Task 5: complete (title_facts table, db.facts_inputs/save_facts, titlenlp.src_hash/ensure_facts; tests: python3 -m unittest -> 60/60 pass)
Task 5: Ruling: facts_for dropped; src_hash(title, description, rules_digest) takes the rules digest (spec 6 deviation (a) in plan header) — cost if wrong: re-analysis after rules edits would not happen
Task 6: complete (server.attach_facts + nlp field, titlenlp CLI; tests: python3 -m unittest -> 67/67 pass)
Task 7: complete (web/index.html chips+toggle; verified in browser: 3520 videos with facts, toggle hides 29->0 and persists, enabled=0 hides button/chips and stale hideBait hides nothing, no console errors; tests: 67/67 pass)
Task 7: Ruling: chips render in their own row under .meta (not inside it) — inside .meta they squeezed the channel name to one letter; cost if wrong: cards with chips are ~26px taller
Task 8 (in progress): fixtures/titles.json built (64 hand-labelled entries from tally.db)
Task 8: complete (fixtures/titles.json 64 hand-labelled; lang/kind agreement 100% after tuning, promo/sponsored/ents exact; tests: python3 -m unittest -> 69/69 pass; backfill 3520 in ~2.1s, 2nd run 0)
Task 8: Ruling: all_caps_title supersedes caps (elif) — report showed 17/20 top clickbait were plain ALL-CAPS channel style double-counted (caps+all_caps=0.68>=0.6) — cost if wrong: genuinely shouty titles need another signal to cross 0.6
Task 8: Ruling: removed "مقابل" from comparison (means "for the price"), "كيف" alone from tutorial (replaced by "كيف تستخدم/تعمل/..." + طريقة, learn, lesson), added strong release phrases (new update, التحديث الجديد...) — report/fixture mismatches — cost if wrong: some Arabic how-to titles fall to other
Task 8: Ruling: fixture label for "أسرع عربية في GTA VI 🔥" corrected ar->mixed (my hand letter count was wrong: 11 Arabic vs 5 Latin = 0.69 < 0.7 per spec 5.3) — cost if wrong: one fixture row
Task 8: Ruling: did not stop for user at Task 8 step 4; the --report is presented in the final message instead (executing-plans: no mid-run check-ins) — cost if wrong: weights tuned only by me so far
Final review: fresh reviewer (opus subagent), read-only, 2026-12-03.
Final: fixed promo "الخصم"(opponent) — test_promo_opponent_is_not_a_discount RED→GREEN (np: no-prefix terms), suite 77/77
Final: fixed false Apple from كابل/وابل/بابل/الإبل — test_short_arabic_alias_has_no_prefixes RED→GREEN, suite 77/77
Final: fixed Live false positives (Gemini Live, "How to … Live") — test_live_needs_a_real_live_signal RED→GREEN (live now needs livestream/live stream/live now/live:/🔴/بث مباشر), real data Live 42→19
Final: fixed sponsored detection (per-sentence, "not sponsored", curly apostrophe, diacritics via norm) — test_sponsored_by_sentence RED→GREEN
Final: fixed all_caps_title on no real words — test_all_caps_needs_real_words RED→GREEN
Final: fixed death_question wildcard (1-3 words, entity inside match) — test_death_question_wildcard_needs_words_and_entity_inside RED→GREEN
Final: fixed "drops"/"leak" as strong release — test_price_drop_is_not_a_release RED→GREEN
Final: fixed 2000-digit title slowness (analyze caps title at 500 chars) — test_long_numeric_title_is_fast RED→GREEN
Final: fixed CSS collision .chip/.chips with channel list (renamed .vtag/.vtags) — verified in browser (computed styles), not unit-testable
Final: fixture +8 entries incl. no_ents check; suite 77/77
Final: minor (deferred): entity offsets/hit slice wrong when casefold changes length (Straße…)
Final: minor (deferred): Latin name glued to tatweel prefix (بـClaude, الـAI) gets no entity/topic
Final: minor (deferred): `hit` is normalized/folded text, not the original (spec 5.4)
Final: minor (deferred): story cards (storyHtml) show no tags
Final: minor (deferred): "ضد" not in comparison words
Final: Ruling: bare two-part numbers (iOS 26.1, Python 3.14, Claude Opus 4.5) are not "version" — avoids ratings/prices — cost if wrong: weak words (new/update) miss releases for entities not in the dictionary
Final: Ruling: Task 8 gate (user accepting the --report) NOT met — executing-plans forbids mid-run check-ins; report is handed to the user in the final message — cost if wrong: weights/words tuned only by me
