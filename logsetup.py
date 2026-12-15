"""تهيئة التسجيل (logging) لكل مكوّنات Tally تحت اسم الجذر "tally".

- الشاشة (stderr) + ملف مع تدوير تلقائي.
- صيغتان: text للقراءة، json لسطر JSON لكل حدث.
- أي حقول تُمرَّر عبر extra={...} تظهر كـ key=value (text) أو مفاتيح JSON.
"""
import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

_STD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime", "taskName"}


def _extras(record):
    return {k: v for k, v in record.__dict__.items() if k not in _STD}


class TextFormatter(logging.Formatter):
    def __init__(self):
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")

    def formatMessage(self, record):
        line = super().formatMessage(record)
        extra = _extras(record)
        return line + ("  " + " ".join(f"{k}={v}" for k, v in extra.items()) if extra else "")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        doc = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            **_extras(record),
        }
        if record.exc_info:
            doc["exc"] = self.formatException(record.exc_info)
        return json.dumps(doc, ensure_ascii=False, default=str)


def setup(cfg, level=None):
    """يضبط لوغر "tally". آمن للاستدعاء أكثر من مرة."""
    root = logging.getLogger("tally")
    root.setLevel(level or cfg.log_level)
    root.propagate = False
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    fmt = JsonFormatter() if cfg.log_format == "json" else TextFormatter()
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)
    if cfg.log_file:
        try:
            cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(cfg.log_file, maxBytes=cfg.log_max_bytes,
                                     backupCount=cfg.log_backups, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError as ex:
            root.warning("log file disabled: cannot open %s (%s)", cfg.log_file, ex)
    return root
