"""إعدادات Tally — طبقات بالأولوية (الأعلى يغلب):

    خيارات سطر الأوامر  >  متغيرات البيئة TALLY_*  >  config.toml  >  القيم الافتراضية

ملف آخر يُحدَّد بـ --config أو TALLY_CONFIG. القيم الخاطئة تُرفض برسالة واضحة (ConfigError).
"""
import os
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
LOG_FORMATS = ("text", "json")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    # [server]
    host: str = "127.0.0.1"
    port: int = 8765
    # [fetch]
    cache_ttl: int = 900          # ثوانٍ: لا نعيد جلب قناة أحدث من هذا (يوتيوب يعلن max-age=900)
    retention_days: int = 45      # كم يوماً من التاريخ نحتفظ به في القاعدة
    per_channel: int = 15         # فيديوهات لكل قناة (حد RSS: 15)
    workers: int = 24             # طلبات متوازية
    http_timeout: float = 15.0    # ثوانٍ
    # [paths]
    channels_file: Path = ROOT / "channels.txt"
    ids_cache: Path = ROOT / ".ids.json"
    db: Path = ROOT / "tally.db"
    # [logging]
    log_level: str = "INFO"
    log_format: str = "text"      # text | json
    log_file: Path | None = ROOT / "logs" / "tally.log"   # "" = بلا ملف
    log_max_bytes: int = 1_000_000
    log_backups: int = 3
    # [summary]
    summary_model: str = "gemma4:e4b"                     # نموذج Ollama المحلي
    summary_lang: str = "Arabic"                          # لغة الملخص
    summary_ollama_url: str = "http://127.0.0.1:11434"
    summary_cache: Path = ROOT / ".summaries.json"
    summary_page_budget: int = 45                         # ثوانٍ لتحميل صفحة الفيديو (ارفعها لشبكة بطيئة)
    # [digest]
    digest_time: str = ""            # "07:30" بتوقيت جهازك؛ فارغ = لا مجدول داخل الخادم (استعمل cron)
    digest_hours: int = 24           # نافذة النشرة بالساعات
    digest_top: int = 5              # عدد أبرز القصص
    digest_per_section: int = 5      # فيديوهات كل قسم في "أيضاً جديد"
    digest_summarize: int = 1        # 1 = يلخّص أبرز القصص بنموذج Ollama، 0 = الجاهز فقط
    digest_dir: Path = ROOT / "digests"
    digest_telegram_chat: str = ""   # معرّف المحادثة؛ الرمز السري من متغير البيئة TALLY_TELEGRAM_TOKEN فقط
    # [nlp]
    nlp_enabled: int = 1             # 1 = تحليل العناوين (titlenlp)، 0 = معطّل
    nlp_rules: Path = ROOT / "titlenlp.toml"   # القاموس والقواعد
    nlp_clickbait_threshold: float = 0.6       # درجة clickbait التي يُعتبر بعدها العنوان "clickbait"
    # [ai]  طبقة الذكاء المحلي (Ollama): تجميع بالمعنى، ترجمة، تصنيف، أسئلة، تفضيلات
    ai_enabled: int = 1              # 0 = يعطّل كل ما في هذا القسم (يبقى التلخيص كما هو)
    ai_model: str = ""               # نموذج الترجمة/التصنيف/الإجابة؛ فارغ = نفس نموذج التلخيص
    ai_embed_model: str = "bge-m3"   # اسم نموذج التضمين (مفتاح التخزين)؛ فارغ = بلا تضمين
    ai_embed_path: str = ""          # مجلد HuggingFace محلي لـ BGE-M3 (يعمل على المعالج بلا Ollama)؛ فارغ = Ollama
    ai_keep_alive: str = "10m"       # مدة بقاء النموذج في الذاكرة بين الطلبات
    ai_batch: int = 12               # عدد العناوين في طلب واحد (ترجمة/تصنيف)
    ai_window_hours: int = 72        # لا نُثري إلا فيديوهات هذه النافذة (توفيراً للـ GPU)
    ai_translate: int = 1            # 1 = يترجم العناوين غير العربية إلى لغة الملخصات
    ai_classify: int = 1             # 1 = يصنّف العناوين الملتبسة (clickbait/نوع/ترويج/إعادة تدوير) بالنموذج
    ai_classify_backend: str = "ollama"   # ollama | jev (نموذج قرار على المعالج؛ يرجع إلى Ollama إن لم يعمل)
    ai_jev_url: str = "http://127.0.0.1:8017"   # عنوان خادم jev المحلي
    ai_semantic_threshold: float = 0.76   # أدنى تشابه تضمين لضم فيديو إلى قصة
    ai_dup_threshold: float = 0.90        # تشابه يُعتبر معه الفيديو إعادة تدوير لفيديو أقدم


SECTIONS = {
    "server": ("host", "port"),
    "fetch": ("cache_ttl", "retention_days", "per_channel", "workers", "http_timeout"),
    "paths": ("channels_file", "ids_cache", "db"),
    "logging": ("log_level", "log_format", "log_file", "log_max_bytes", "log_backups"),
    "digest": ("digest_time", "digest_hours", "digest_top", "digest_per_section", "digest_summarize",
               "digest_dir", "digest_telegram_chat"),
    "summary": ("summary_model", "summary_lang", "summary_ollama_url", "summary_cache", "summary_page_budget"),
    "nlp": ("nlp_enabled", "nlp_rules", "nlp_clickbait_threshold"),
    "ai": ("ai_enabled", "ai_model", "ai_embed_model", "ai_embed_path", "ai_keep_alive", "ai_batch", "ai_window_hours",
           "ai_translate", "ai_classify", "ai_classify_backend", "ai_jev_url", "ai_semantic_threshold", "ai_dup_threshold"),
}
_DEFAULTS = Config()
_FIELDS = {f.name for f in fields(Config)}


def _toml_key(name):
    for prefix in ("log_", "summary_", "digest_", "nlp_", "ai_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _path(value):
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _coerce(name, value, origin):
    default = getattr(_DEFAULTS, name)
    try:
        if name == "log_file":
            return None if value in ("", None) else _path(value)
        if isinstance(default, Path):
            return _path(value)
        if isinstance(default, bool):
            raise TypeError
        if isinstance(default, int):
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        if isinstance(default, float):
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} ({origin}): invalid value {value!r}") from None


def _validate(c):
    def need(ok, msg):
        if not ok:
            raise ConfigError(msg)
    need(1 <= c.port <= 65535, f"port must be 1-65535, got {c.port}")
    need(c.cache_ttl >= 0, "cache_ttl must be >= 0")
    need(1 <= c.retention_days <= 365, "retention_days must be 1-365")
    need(1 <= c.per_channel <= 15, f"per_channel must be 1-15 (RSS limit), got {c.per_channel}")
    need(1 <= c.workers <= 64, f"workers must be 1-64, got {c.workers}")
    need(c.http_timeout > 0, "http_timeout must be > 0")
    need(c.log_level in LOG_LEVELS, f"log_level must be one of {', '.join(LOG_LEVELS)}, got {c.log_level!r}")
    need(c.log_format in LOG_FORMATS, f"log_format must be one of {', '.join(LOG_FORMATS)}, got {c.log_format!r}")
    need(c.log_max_bytes >= 10_000, "log_max_bytes must be >= 10000")
    need(c.log_backups >= 0, "log_backups must be >= 0")
    need(re.fullmatch(r"|([01]\d|2[0-3]):[0-5]\d", c.digest_time), 'digest time must be "HH:MM" (24h) or empty')
    need(1 <= c.digest_hours <= 168, "digest hours must be 1-168")
    need(1 <= c.digest_top <= 20, "digest top must be 1-20")
    need(0 <= c.digest_per_section <= 30, "digest per_section must be 0-30")
    need(c.digest_summarize in (0, 1), "digest summarize must be 0 or 1")
    need(re.fullmatch(r"|-?\d{1,20}|@\w{3,64}", c.digest_telegram_chat), "digest telegram_chat must be a numeric chat id or @channel")
    need(5 <= c.summary_page_budget <= 600, "summary page_budget must be 5-600 seconds")
    need(c.nlp_enabled in (0, 1), "nlp enabled must be 0 or 1")
    need(0.0 <= c.nlp_clickbait_threshold <= 1.0, "nlp clickbait_threshold must be 0-1")
    need(c.summary_model.strip(), "summary model must not be empty")
    need(c.ai_enabled in (0, 1) and c.ai_translate in (0, 1) and c.ai_classify in (0, 1), "ai flags must be 0 or 1")
    need(1 <= c.ai_batch <= 40, "ai batch must be 1-40")
    need(1 <= c.ai_window_hours <= 720, "ai window_hours must be 1-720")
    need(re.fullmatch(r"\d{1,4}[smh]|-1|0", c.ai_keep_alive), 'ai keep_alive must look like "10m", "0" or "-1"')
    need(0.0 <= c.ai_semantic_threshold <= 1.0 and 0.0 <= c.ai_dup_threshold <= 1.0, "ai thresholds must be 0-1")
    need(c.summary_ollama_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")),
         "summary ollama_url must point to this machine (transcripts are not sent elsewhere)")
    need(c.ai_classify_backend in ("ollama", "jev"), 'ai classify_backend must be "ollama" or "jev"')
    need(c.ai_jev_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")),
         "ai jev_url must point to this machine (titles are not sent elsewhere)")


def _read_toml(path, explicit):
    if not path.exists():
        if explicit:
            raise ConfigError(f"config file not found: {path}")
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError) as ex:
        raise ConfigError(f"cannot read {path}: {ex}") from None
    values = {}
    allowed = {(s, _toml_key(n)): n for s, names in SECTIONS.items() for n in names}
    for section, table in data.items():
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: top-level key {section!r} must be a [section]")
        for key, value in table.items():
            name = allowed.get((section, key))
            if not name:
                raise ConfigError(f"{path}: unknown setting [{section}] {key}")
            values[name] = _coerce(name, value, f"{path.name} [{section}] {key}")
    return values


_cfg = None


def load(path=None, overrides=None):
    """يبني الإعداد من كل الطبقات ويحفظه كإعداد حالي."""
    global _cfg
    explicit = path or os.environ.get("TALLY_CONFIG")
    values = _read_toml(Path(explicit).expanduser() if explicit else ROOT / "config.toml", bool(explicit))
    for name in _FIELDS:
        raw = os.environ.get("TALLY_" + name.upper())
        if raw is not None:
            values[name] = _coerce(name, raw, f"env TALLY_{name.upper()}")
    for name, v in (overrides or {}).items():
        values[name] = _coerce(name, v, "command line")
    cfg = Config(**values)
    _validate(cfg)
    _cfg = cfg
    return cfg


def current():
    return _cfg or load()


def as_dict(cfg):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()}
