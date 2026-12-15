# تحليل NLP لعناوين الفيديوهات — المرحلة 1 (طبقة القواعد)

التاريخ: 2026-12-03 · الحالة: بانتظار مراجعة المستخدم (المراجعة الثانية بعد التحقق من الكود والبيانات)

## 1. الهدف

استخراج حقائق منظّمة من عنوان كل فيديو (والوصف لإشارة الرعاية فقط) وتخزينها وعرضها في Tally: إظهار نوع الفيديو، وإخفاء clickbait والعروض التجارية اختيارياً، لتكون أساساً بيانياً لمراحل لاحقة (تجميع عابر للغات، لوحة مواضيع صاعدة، ملف القنوات).

المستخدم اختار الغاية **ج**: تحسين النشرة والقصص + لوحة تحليلات، على مراحل. هذه الوثيقة تغطي **المرحلة 1 فقط**.

### ما تقوله البيانات الحالية (tally.db، 2026-12-03، 3520 فيديو من 498 قناة)
| الملاحظة | العدد |
|---|---|
| عناوين عربية | 1548 (44%) |
| Shorts | 1125 (32%)، منها 75 بعنوان ≤ 3 كلمات |
| عناوين فيها تشكيل | 170 |
| رموز اتجاه خفية (U+200F...) | 13 |
| أرقام عربية-هندية | 17 |
| عناوين إسبانية تقريباً | ~22 |
| `vs` | 109 |
| `!!` | 165 |
| وصف فارغ | 371 |
| وصف يذكر sponsor/برعاية/affiliate | 396 (أغلبها رعاية فعلية، وبعضها نصوص ثابتة وإفصاحات affiliate) |
| "الذكاء الاصطناعي" بسابقة (بال، لل...) | 13 مقابل 28 بلا سابقة |

المحتوى ليس تقنياً فقط: ذكاء اصطناعي وبرمجة، وألعاب، وسياسة، وتسوق، وطبخ، وShorts بعناوين شبه فارغة. لذلك يلزم دعم عربي حقيقي (تطبيع وسوابق)، وقاموس قابل للتعديل خارج الكود، وتعامل صريح مع الـ Shorts.

## 2. القرارات وخارج النطاق
- **النشرة (`digest.py`) لا تتغير في المرحلة 1.** `digest.build` يستهلك `collect()` كما هو، والحقائق الإضافية لا تؤثر عليه. استعمالها في النشرة (إسقاط العروض والضجيج من "Also new") يأتي في المرحلة 2 بعد معايرة الدرجات على بيانات حقيقية.
- خارج النطاق: embeddings أو أي نموذج، واستخراج بـ gemma/Ollama، وتغيير `cluster.py`، ولوحة المواضيع وملف القنوات، وأي مكتبة خارج المكتبة القياسية.

## 3. المعمارية

```
titlenlp.py ──(analyze: دالة نقية)──▶ facts: dict
     ▲                                     │
titlenlp.toml (قواعد وقاموس)         db.title_facts (جدول جديد)
                                           │
server.collect() ── titlenlp.ensure_facts(ids) ──▶ كل فيديو في /api/videos يحمل "facts"
                                           │
web/index.html: شارات + زر "Hide clickbait & promos"
```

| الوحدة | المسؤولية | تعتمد على |
|---|---|---|
| `titlenlp.py` | `analyze()` نقية بلا I/O، و`src_hash()`، وتحميل القواعد، و`ensure_facts()`، وCLI | `tomllib`، `re`، `unicodedata`، `hashlib`، `db` |
| `titlenlp.toml` | الكيانات والمواضيع وكلمات الأنواع وأوزان clickbait وأنماط الرعاية (بيانات، لا كود) | — |
| `config.py` | قسم `[nlp]` جديد (انظر 7.4) | — |
| `db.py` | جدول `title_facts` ودوال `facts_inputs` و`save_facts` و`facts_for`، وتنظيف اليتامى في `prune` | — |
| `server.py` | استدعاء `ensure_facts` في `collect` وإرفاق `facts` وحقل `nlp` | `titlenlp`، `db`، `config` |
| `web/index.html` | الشارات وزر الإخفاء | — |

`db.py` لا يستورد `titlenlp` ويبقى طبقة تخزين. الاسم `titlenlp.toml` بدل `entities.toml` لأنه يحمل أكثر من الكيانات.

## 4. الواجهة البرمجية

```python
analyze(title: str, description: str = "", short: bool = False, rules: Rules | None = None) -> dict
src_hash(title: str, description: str) -> str        # sha1 لـ title + "\x1f" + description
ensure_facts(ids: list[str]) -> dict[str, dict]       # يحسب الناقص ويخزّنه ويعيد facts للجميع
```
- `analyze` نقية وحتمية، لا ترمي استثناءً على أي نص (فارغ، رموز فقط، طويل جداً).
- اسم القناة **ليس** مدخلاً ولا جزءاً من الـ hash: لا قاعدة تستعمله، وتغيير اسم القناة لا يجب أن يعيد تحليل كل فيديوهاتها.
- `ensure_facts` تقرأ العنوان والوصف و`short` **من القاعدة** (`db.facts_inputs(ids)`). لا تعتمد على قواميس `collect` لأن `db.videos_since` فيها بلا وصف. بذلك يحسب `--backfill` و`collect` نفس الـ hash بالدالة نفسها.

### الناتج (`facts`)
```json
{
  "v": 1,
  "lang": "ar | en | es | mixed | other",
  "kind": "release | tutorial | review | comparison | live | opinion | promo | noise | other",
  "cb": 0.0,
  "cb_signals": ["caps", "hype_word"],
  "promo": false,
  "sponsored": false,
  "ents": [{"name": "Claude", "type": "product", "hit": "كلود"}],
  "nums": [{"type": "version", "text": "H3.5"}, {"type": "price", "text": "$300"}],
  "topics": ["ai", "programming"]
}
```
- `v`: نسخة المحلّل. رفعها يُبطل الحقائق المخزّنة فتُحسب من جديد.
- المفاتيح الفارغة والقيم الافتراضية تُحذف من JSON المخزّن والمُرسل، وتُفسَّر عند القراءة كقيمها الافتراضية.

## 5. قواعد الاستخراج

### 5.1 التطبيع
نسختان من كل نص:
- **`norm`** (للمطابقة الحساسة لحالة الأحرف `cs:`): NFKC، وإزالة رموز الاتجاه (`‎‏‪-‮⁦-⁩`) والتشكيل (`ً-ْ`) والتطويل (ـ)، وأ/إ/آ ← ا، وى ← ي، وأرقام ٠-٩ ← 0-9. الهمزتان ؤ وئ وحرف ة تبقى (تغييرها يخلط كلمات مختلفة).
- **`fold`** = `norm` ثم casefold (لكل مطابقة أخرى).
القواعد والقاموس يمرّان بنفس التطبيع عند التحميل.

### 5.2 حدود الكلمات والسوابق العربية
- اللاتيني: حدود كلمات `(?<![^\W_])…(?![^\W_])`.
- العربي: يُسمح قبل المصطلح بسابقة اختيارية واحدة من `و ف ب ل ك ال بال وال فال كال لل`، ثم حدّ الكلمة. إن بدأ المصطلح بـ "ال" تُقبل أيضاً صيغته بعد `ب/ل/و/ف/ك` (بالذكاء، للذكاء، والذكاء).
- اللواحق (ـه، ـها، ـات) لا تُعالج في المرحلة 1، ويضاف ما يلزم كـ alias صريح في القاموس.

### 5.3 اللغة (`lang`)
نسبة الحروف العربية إلى كل الحروف: ≥ 0.7 ← `ar`، ≤ 0.1 ← لاتيني، وما بينهما `mixed`. اللاتيني يكون `es` إن ظهر `ñ¿¡` أو كلمتان من قائمة توقف إسبانية صغيرة، وإلا `en`. عنوان بلا حروف ← `other`.

### 5.4 الكيانات (`ents`)
- `[entities.<name>]` في القاموس: `type` (`company` | `product` | `person` | `tool`)، و`topic` (اختياري، يغذّي `topics`)، و`aliases`.
- alias يبدأ بـ `cs:` يُطابق على `norm`، والباقي على `fold`.
- الأطول أولاً، والمقطع المطابَق يُستهلك (لا يطابق "Claude Code" أيضاً كـ "Claude").
- يُعاد الاسم المعياري و`hit` (النص الأصلي المطابَق).

### 5.5 الأرقام (`nums`)
- `version`: `v?\d+(\.\d+)+` ومعرّفات حرف+رقم+نقطة (`H3.5`، `V4.1`، `GPT-5.5`).
- `price`: رمز عملة (`$ € £`) أو كلمة (`دولار`، `ريال`، `جنيه`، `درهم`) بجوار رقم.
- `percent`: `\d+%`.
- `date`: `28-11-2026` و`2026-11-28` و`28/11/2026`. السنة وحدها ليست تاريخاً.
- `list`: "Top 10"، و"أفضل 6"، و"N things/ways/tips".

### 5.6 نوع الفيديو (`kind`)
قواعد مرتّبة، **أول تطابق يفوز**، والترتيب جزء من العقد ويُختبر. كلمات كل قاعدة في `[kinds.<kind>]` في القاموس:
1. `noise`: `short=True` و≤ 3 كلمات بلا كيان ولا رقم، أو عنوان بلا حروف.
2. `live`: live، stream، بث مباشر، مباشر، 🔴.
3. `promo`: إشارة `promo` في العنوان (5.8).
4. `comparison`: vs، versus، مقابل، مقارنة، ضد.
5. `release`: كلمات **قوية** تكفي وحدها (released، launches، announces، introducing، leaked، إطلاق، أطلقت، تسريب، رسمياً). كلمات **ضعيفة** (new، update، جديد، تحديث) **تتطلب كياناً أو `version`**. "my new car in GTA" ليس `release`.
6. `tutorial`: how to، tutorial، course، step by step، شرح، كيف، دورة، تعلم.
7. `review`: review، hands-on، worth it، tested، مراجعة، تجربة، أو `nums.list`.
8. `opinion`: why، my take، truth about، لماذا، رأيي، أو عنوان ينتهي بسؤال.
9. `other`.

### 5.7 clickbait (`cb` و`cb_signals`)
لكل إشارة وزن في `[clickbait.weights]`، والدرجة `1 − ∏(1 − wᵢ)` تتشبع عند 1:

| الإشارة | الشرط |
|---|---|
| `caps` | كلمتان أو أكثر كبيرتا الحروف بطول > 4، بعد استثناء أي alias في القاموس (90 عنواناً اليوم) |
| `all_caps_title` | كل الكلمات اللاتينية (≥ 3) كبيرة الحروف |
| `punct` | `!!` أو `?!` أو `!?` أو `...!` (165 عنواناً فيها `!!`) |
| `hype_word` | INSANE، SHOCKING، GAME CHANGER، YOU WON'T BELIEVE، مرعب، صدمة، لن تصدق، كارثة… |
| `curiosity` | nobody tells you، the truth about، this changes everything، السر، الحقيقة الصادمة… |
| `emoji` | إيموجي من مجموعة الإثارة (🔥😱🚨🤯💀😳) مرتين أو أكثر |
| `death_question` | "is X dead" و"X is over" و"هل انتهى" و"نهاية" مع كيان |

`cb_signals` تحفظ أسماء الإشارات التي تحققت، وتظهر في تلميح الشارة.

### 5.8 الترويج والرعاية: حقلان منفصلان
- **`promo`** (من **العنوان فقط**): الفيديو نفسه عرض تجاري أو خصم أو giveaway (خصم، عرض، تخفيضات، كوبون، كود خصم، giveaway، سحب على، Black Friday، الجمعة البيضاء). يدخل في زر الإخفاء.
- **`sponsored`** (من **الوصف**): للمعلومة فقط، **ولا يُخفي الفيديو أبداً**. الفيديوهات المموّلة محتوى حقيقي غالباً. يُطابق أنماطاً قوية فقط: `sponsored by`، `thanks to … for sponsoring`، `today's sponsor`، `Sponsor:`، `فيديو اليوم برعاية`، `برعاية <اسم>`. تُستثنى صراحة النصوص الثابتة للتواصل (`sponsor a video`، `for sponsorship`، `become a sponsor`، `للدعاية والرعاية`، `للإعلان`) وإفصاحات `affiliate`.

### 5.9 المواضيع (`topics`)
`[topics.<tag>]` كلمات مفتاحية (بقواعد 5.2)، و`topic` الكيانات المطابقة. البداية: `ai`، `programming`، `gaming`، `gadgets`، `news_politics`، `finance`. التوسعة بلا كود.

## 6. التخزين

```sql
CREATE TABLE IF NOT EXISTS title_facts (
    video_id    TEXT PRIMARY KEY,
    version     INTEGER NOT NULL,
    src_hash    TEXT NOT NULL,
    facts       TEXT NOT NULL,        -- JSON مضغوط
    analyzed_at REAL NOT NULL
);
```
- يُضاف إلى `SCHEMA` الحالي (`CREATE IF NOT EXISTS`، بلا هجرة)، ولا يُعدَّل `videos`.
- `db.facts_inputs(ids)`: `id, title, description, short` من `videos` مع `version, src_hash, facts` المخزّنة (LEFT JOIN)، في استعلام واحد.
- قديم = بلا صف، أو `version` أقل من الحالية، أو `src_hash` مختلف (يحدث عند تعديل صاحب القناة العنوان أو الوصف، و`save_fetch` يحدّثهما أصلاً).
- `db.save_facts(rows)`: upsert (`ON CONFLICT DO UPDATE`) في معاملة واحدة. استدعاءان متزامنان لـ `collect` (تحديث تلقائي + يدوي، و`cached=1` خارج `fetch_lock`) قد يحسبان نفس الصف، والنتيجة متطابقة وآمنة.
- `db.prune()` يحذف صفوف `title_facts` اليتيمة في نفس المعاملة، **ويبقى يعيد عدد الفيديوهات المحذوفة فقط** (`test_db` يتحقق من ذلك).

## 7. التكامل

### 7.1 `server.collect()`
بعد بناء `videos` وقبل التجميع:
```python
if cfg.nlp_enabled:
    try:
        facts = titlenlp.ensure_facts([v["id"] for v in videos])
        for v in videos: v["facts"] = facts.get(v["id"], {})
    except Exception:
        log.exception("title analysis failed")   # نفس نمط التجميع: ميزة إضافية لا تُسقط القائمة
```
الوصف يبقى في الخادم كما هو الآن.

### 7.2 حقل `nlp` في الاستجابة
`collect()` يعيد حقلاً أعلى `"nlp": {"enabled": true, "clickbait_threshold": 0.6}`. عند `enabled = 0` أو فشل التحليل: `"nlp": {"enabled": false}`، ولا يحمل أي فيديو `facts`، فتختفي الشارات والزر في الواجهة.

### 7.3 تحميل القواعد
`titlenlp.toml` يُقرأ مرة واحدة ويُخزَّن بحسب وقت تعديل الملف. إن كان مفقوداً أو تالفاً: `log.error` برسالة واضحة (المسار وسطر الخطأ)، ويتصرف `collect` كما لو كان التحليل معطّلاً. لا يُسقط الخادم. أما CLI فيخرج برمز خطأ.

### 7.4 الإعدادات (`config.py` ثم `config.toml`)
`config._read_toml` يرفض أي قسم أو مفتاح غير معروف، لذلك **يجب تعديل `config.py` قبل إضافة `[nlp]` إلى `config.toml`**:
- حقول: `nlp_enabled: int = 1`، `nlp_rules: Path = ROOT / "titlenlp.toml"`، `nlp_clickbait_threshold: float = 0.6`.
- `SECTIONS["nlp"] = ("nlp_enabled", "nlp_rules", "nlp_clickbait_threshold")`.
- فرع `nlp_` في `_toml_key`.
- `_validate`: `nlp_enabled` في (0, 1)، و`0 ≤ nlp_clickbait_threshold ≤ 1`.
- متغيرات البيئة `TALLY_NLP_*` تعمل تلقائياً بآلية `load()` الحالية.
```toml
[nlp]
enabled = 1
rules = "titlenlp.toml"
clickbait_threshold = 0.6
```

### 7.5 CLI
- `python3 titlenlp.py --backfill`: يحلل كل ما في القاعدة عبر `ensure_facts` نفسها.
- `--report`: توزيع `kind` و`lang`، وأكثر 20 كياناً وموضوعاً، ونسبة `promo` و`sponsored`، وأعلى 20 عنواناً في `cb`، وعيّنة من 10 عناوين لكل `kind`.
- `--explain "عنوان"`: الحقائق مع سبب كل إشارة.

## 8. الواجهة (`web/index.html`)
نصوص الواجهة الحالية إنجليزية، والإضافات تتبعها:
- شارة `kind` على البطاقة (إلا `other` و`noise`)، وشارة `Clickbait` عند `cb ≥ nlp.clickbait_threshold` مع `title` يسرد `cb_signals`. `sponsored` شارة معلوماتية صغيرة.
- زر `Hide clickbait & promos` بنمط زر `togGroup` (`class="tog"` و`aria-pressed`)، وحالته في `store` (`localStorage`) مثل `group`. يُخفي ما كان `cb ≥ العتبة` أو `promo = true`. لا يخفي `sponsored`.
- القصة تبقى ظاهرة إن بقي فيها عضو واحد غير مخفي.
- الزر والشارات لا تظهر حين `nlp.enabled = false`.

## 9. الاختبار (`test_titlenlp.py`، unittest)
- **fixture حقيقي**: ~60 عنواناً من `tally.db` (عربي، إنجليزي، مختلط، إسباني، Shorts) مع القيم المتوقعة لـ `lang` و`kind` و`promo` وأغلب `ents`.
- التطبيع: رموز الاتجاه، والتشكيل، والأرقام الهندية، وأن `cs:` يُطابق على `norm` لا `fold`.
- السوابق العربية: "بالذكاء الاصطناعي" و"لكلود" و"وقراند" تُطابق، و"كلودي" لا تُطابق.
- ترتيب `kind`: `X vs Y` مع "new" ← `comparison`، و"my new car" بلا كيان ← ليس `release`، و"New Claude 5.5" ← `release`.
- clickbait: `AI` و`GPT` و`NASA` لا ترفع `caps`، وعنوان صاخب يتجاوز 0.6، وعنوان هادئ لا يتجاوزه.
- الرعاية: "This video is sponsored by X" ← `sponsored`، و"Sponsor a Video or Feature Your Product" و"للدعاية والرعاية" و"affiliate links" ← لا، و`sponsored` لا يغيّر `kind` ولا `promo`.
- حدّية: نص فارغ، ورموز فقط، و2000 حرف (بلا استثناء وفي أقل من 50ms).
- `db`: الحالة القديمة بعد تغيير العنوان، وبعد تغيير الوصف، وبعد رفع `version`. `prune` يحذف اليتامى ويعيد عدد الفيديوهات فقط.
- `config`: قسم `[nlp]` يُقرأ، وقيمة خاطئة ترمي `ConfigError`.
- `collect(fetch=False)` يعيد الفيديوهات مع `nlp.enabled=false` حين يرمي `ensure_facts` استثناءً أو يكون ملف القواعد تالفاً.

## 10. معايير النجاح
1. `--backfill` يحلل 3520 عنواناً في أقل من 5 ثوانٍ، والتشغيل الثاني لا يحسب شيئاً (0 قديم)، و`collect` المتتالي لا يعيد التحليل.
2. كل الاختبارات الموجودة (`test_*.py`) والجديدة تمر.
3. `--report` على البيانات الحقيقية يُعرض على المستخدم، فيراجع أعلى 20 clickbait وعيّنة كل `kind`، وتُعدَّل الأوزان والكلمات في `titlenlp.toml` حتى يرضى. أرقام إرشادية لا شروط: clickbait < 25%، و`sponsored` قريبة من 10%.
4. الواجهة تعرض الشارات والزر، وتعمل كما اليوم حين `enabled = 0`.

## 11. المخاطر
| الخطر | المعالجة |
|---|---|
| إيجابيات كاذبة في clickbait | إشارات معلنة وقابلة للتفسير، وأوزان في القاموس، و`--report` للمعايرة، وعتبة قابلة للتغيير |
| إخفاء محتوى جيد بسبب الرعاية | `sponsored` منفصل ولا يُخفي، و`promo` من العنوان فقط |
| سوابق ولواحق عربية | قاعدة السوابق (5.2)، واللواحق aliases صريحة، واختبارات |
| غموض aliases قصيرة | `cs:` وحدود كلمات واختبارات |
| قاموس ناقص لمجالات غير تقنية | توسعة بلا كود، والمرحلة 3 (gemma) تكمل |
| بطء `collect` | تحليل الناقص فقط بقواعد خفيفة، واستعلام واحد للقراءة، ونتائج مخزّنة |

## 12. التمهيد للمراحل التالية
- **المرحلة 2**: جدول `title_embeddings(video_id, model, vec)` عبر Ollama للتجميع العابر للغات في `cluster.py`، واستعمال `promo`/`noise` في النشرة بعد المعايرة.
- **المرحلة 3**: استخراج بـ gemma لما تفوته القواعد، ولوحة المواضيع الصاعدة (burst فوق `ents` و`topics`)، وملف القنوات (`cb` و`kind` و`topics` لكل `channel_id`).
- `facts.v` والجداول المنفصلة تعني أن الإضافة لا تُبطل المرحلة 1.
