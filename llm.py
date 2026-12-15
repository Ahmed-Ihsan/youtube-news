"""عميل Ollama المشترك لكل مزايا الذكاء المحلي (ترجمة، تصنيف، تضمين، أسئلة).

- طلب واحد في كل مرة على الـ GPU (قفل): بطاقة 8GB لا تحتمل نموذجين يتزاحمان.
- المخرجات المنظّمة عبر format=<JSON schema> فلا نحلّل نصاً حراً.
- النص لا يغادر الجهاز: العنوان يجب أن يكون محلياً (يتحقق منه config).
"""
import json, logging, threading, time, urllib.error, urllib.request

import config

log = logging.getLogger("tally.llm")


class LLMError(Exception):
    """رسالة مقروءة للمستخدم. missing=True إن كان النموذج غير مسحوب؛ bad=True إن كان خرج النموذج غير صالح
    (خطأ في المحتوى لا في البنية التحتية: يجوز تقسيم الدفعة وإعادة المحاولة)."""
    def __init__(self, msg, missing=False, bad=False):
        super().__init__(msg)
        self.missing = missing
        self.bad = bad


_gpu = threading.Lock()
_cv = threading.Condition()
_interactive = 0            # طلبات المستخدم المنتظرة/الجارية؛ الخلفية تتنحّى لها


class _Slot:
    """قفل الـ GPU مع أولوية: الطلب التفاعلي (تلخيص، نقاط رئيسية، سؤال) يتقدم على الدفعات الخلفية.
    الخلفية لا تبدأ دفعة جديدة ما دام تفاعلي ينتظر (الدفعة الجارية تنتهي أولاً)."""
    def __init__(self, bg):
        self.bg = bg

    def __enter__(self):
        global _interactive
        if not self.bg:
            with _cv:
                _interactive += 1
            _gpu.acquire()
            return
        while True:                       # الخلفية: تنتظر خلوّ التفاعلي، ثم تتحقق ثانية بعد أخذ القفل
            with _cv:
                while _interactive:
                    _cv.wait(1.0)
            _gpu.acquire()
            if not _interactive:
                return
            _gpu.release()                # وصل طلب مستخدم أثناء الانتظار: نتنحّى له

    def __exit__(self, *exc):
        global _interactive
        _gpu.release()
        if not self.bg:
            with _cv:
                _interactive -= 1
                _cv.notify_all()
_tags = {"at": 0.0, "names": set()}


def chat_model(cfg=None):
    cfg = cfg or config.current()
    return cfg.ai_model.strip() or cfg.summary_model


def _post(path, body, timeout):
    cfg = config.current()
    req = urllib.request.Request(cfg.summary_ollama_url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as ex:
        if ex.code == 404:
            raise LLMError(f"Model {body.get('model')} not found. Run: ollama pull {body.get('model')}", missing=True) from None
        raise LLMError(f"Ollama answered {ex.code}.") from None
    except urllib.error.URLError:
        raise LLMError("Ollama isn't running. Start it with: ollama serve") from None
    except (ValueError, OSError) as ex:
        raise LLMError(f"Ollama gave an unreadable answer ({type(ex).__name__}).") from None


def installed(model, ttl=30.0):
    """هل النموذج مسحوب؟ تُخزَّن القائمة ttl ثانية. إن لم يردّ Ollama نعيد False."""
    now = time.monotonic()
    if now - _tags["at"] > ttl:
        try:
            req = urllib.request.Request(config.current().summary_ollama_url.rstrip("/") + "/api/tags")
            with urllib.request.urlopen(req, timeout=3) as r:
                _tags["names"] = {m["name"] for m in json.loads(r.read()).get("models", [])}
        except (urllib.error.URLError, ValueError, OSError, KeyError):
            _tags["names"] = set()
        _tags["at"] = now
    names = _tags["names"]
    return model in names or (":" not in model and model + ":latest" in names)


def chat(prompt, *, model=None, schema=None, num_ctx=8192, temperature=0.2, timeout=600, system=None, bg=False):
    """يعيد نص الرد. مع schema يكون الرد JSON مطابقاً لها."""
    cfg = config.current()
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model or chat_model(cfg), "stream": False, "think": False, "messages": msgs,
            "keep_alive": cfg.ai_keep_alive, "options": {"num_ctx": num_ctx, "temperature": temperature}}
    if schema:
        body["format"] = schema
    with _Slot(bg):
        out = _post("/api/chat", body, timeout)
    try:
        return out["message"]["content"]
    except (KeyError, TypeError):
        raise LLMError("Ollama gave an unreadable answer.") from None


def chat_json(prompt, schema, **kw):
    """كـ chat لكن يعيد الكائن المحلَّل. خرج غير صالح => LLMError (لا نخمّن)."""
    text = chat(prompt, schema=schema, **kw)
    try:
        return json.loads(text)
    except ValueError:
        raise LLMError("The model returned invalid JSON.", bad=True) from None


def embed_ready(cfg=None):
    """هل التضمين متاح الآن؟ مجلد محلي كامل (ai.embed_path) أو نموذج Ollama مسحوب."""
    cfg = cfg or config.current()
    if not cfg.ai_embed_model:
        return False
    if cfg.ai_embed_path:
        import embed_local
        return embed_local.available(cfg.ai_embed_path)
    return installed(cfg.ai_embed_model)


def embed(texts, model=None, bg=False):
    """list[list[float]] بنفس ترتيب texts. النص الفارغ يُستبدل بمسافة. مجلد محلي (embed_path) يغلب Ollama."""
    cfg = config.current()
    model = model or cfg.ai_embed_model
    if not model:
        raise LLMError("No embedding model configured (ai.embed_model).")
    texts = [(t or " ")[:2000] for t in texts]
    if cfg.ai_embed_path:
        import embed_local
        try:
            vecs = embed_local.encode(texts, cfg.ai_embed_path)
        except embed_local.EmbedError as ex:
            raise LLMError(str(ex)) from None
    else:
        with _Slot(bg):
            out = _post("/api/embed", {"model": model, "input": texts, "keep_alive": cfg.ai_keep_alive}, 300)
        vecs = out.get("embeddings") if isinstance(out, dict) else None
    if not vecs or len(vecs) != len(texts):
        raise LLMError("The embedding backend returned the wrong number of vectors.")
    return vecs
