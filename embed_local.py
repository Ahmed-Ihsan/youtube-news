"""تضمين محلي بلا Ollama: BGE-M3 (XLM-RoBERTa) من مجلد HuggingFace جاهز على القرص عبر torch وtokenizers فقط.

يُستعمل حين يُضبط [ai] embed_path. المتجه = حالة رمز CLS الأخيرة مطبّعة (نفس ما يفعله BGE-M3 الكثيف).
يعمل على المعالج كي لا يزاحم Ollama على ذاكرة الـ GPU (8GB)، ويُفرَّغ من الذاكرة بعد خمول IDLE_S.
مجلد النموذج يحتوي pytorch_model.bin و tokenizer.json و config.json.
"""
import json, logging, threading, time
from pathlib import Path

log = logging.getLogger("tally.embed")

IDLE_S = 600
MAX_TOKENS = 128          # عناوين قصيرة؛ يكفي وأسرع بكثير
THREADS = 4               # يبقي الجهاز متجاوباً أثناء الإثراء

_lock = threading.Lock()
_state = {"path": None, "model": None, "tok": None, "cfg": None, "last": 0.0, "timer": None}


class EmbedError(Exception):
    pass


def available(path):
    p = Path(path or "")
    return bool(path) and (p / "pytorch_model.bin").is_file() and (p / "tokenizer.json").is_file() \
        and (p / "config.json").is_file()


def _load(path):
    import torch
    from tokenizers import Tokenizer
    torch.set_num_threads(THREADS)
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text())
    sd = torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True)
    tok = Tokenizer.from_file(str(p / "tokenizer.json"))
    tok.enable_truncation(MAX_TOKENS)
    tok.enable_padding(pad_id=cfg.get("pad_token_id", 1), pad_token="<pad>")
    log.info("embedding model loaded", extra={"path": str(p)})
    return sd, tok, cfg


def _forward(sd, cfg, ids, mask):
    import torch
    import torch.nn.functional as F
    h, nh, eps = cfg["hidden_size"], cfg["num_attention_heads"], cfg["layer_norm_eps"]
    pad = cfg.get("pad_token_id", 1)
    pos = (torch.cumsum(mask, dim=1) * mask).long() + pad          # أرقام المواضع كما في XLM-R
    x = (F.embedding(ids, sd["embeddings.word_embeddings.weight"])
         + F.embedding(pos, sd["embeddings.position_embeddings.weight"])
         + sd["embeddings.token_type_embeddings.weight"][0])
    x = F.layer_norm(x, (h,), sd["embeddings.LayerNorm.weight"], sd["embeddings.LayerNorm.bias"], eps)
    bias = (1.0 - mask[:, None, None, :].float()) * -1e9
    b, n, _ = x.shape
    for i in range(cfg["num_hidden_layers"]):
        pre = f"encoder.layer.{i}."
        lin = lambda t, name: F.linear(t, sd[pre + name + ".weight"], sd[pre + name + ".bias"])
        q, k, v = (lin(x, f"attention.self.{n_}").view(b, n, nh, h // nh).transpose(1, 2) for n_ in ("query", "key", "value"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, n, h)
        x = F.layer_norm(x + lin(a, "attention.output.dense"), (h,), sd[pre + "attention.output.LayerNorm.weight"],
                         sd[pre + "attention.output.LayerNorm.bias"], eps)
        f = lin(F.gelu(lin(x, "intermediate.dense")), "output.dense")
        x = F.layer_norm(x + f, (h,), sd[pre + "output.LayerNorm.weight"], sd[pre + "output.LayerNorm.bias"], eps)
    return F.normalize(x[:, 0], dim=-1)


def _unload_when_idle():
    while True:
        time.sleep(30)
        with _lock:
            if _state["model"] is None:
                _state["timer"] = None
                return
            if time.monotonic() - _state["last"] > IDLE_S:
                _state.update(model=None, tok=None, cfg=None, path=None, timer=None)
                log.info("embedding model unloaded (idle)")
                return


def encode(texts, path, batch=16):
    """list[list[float]] مطبّعة بنفس ترتيب texts. EmbedError إن تعذّر التحميل."""
    if not available(path):
        raise EmbedError(f"Embedding model folder is incomplete: {path}")
    try:
        import torch
    except ImportError:
        raise EmbedError("torch is not installed (needed for ai.embed_path).") from None
    out = []
    with _lock:
        try:
            if _state["model"] is None or _state["path"] != str(path):
                _state["model"], _state["tok"], _state["cfg"] = _load(path)
                _state["path"] = str(path)
            if _state["timer"] is None:
                _state["timer"] = threading.Thread(target=_unload_when_idle, name="embed-idle", daemon=True)
                _state["timer"].start()
            sd, tok, cfg = _state["model"], _state["tok"], _state["cfg"]
            with torch.inference_mode():
                for i in range(0, len(texts), batch):
                    enc = tok.encode_batch([t or " " for t in texts[i:i + batch]])
                    ids = torch.tensor([e.ids for e in enc])
                    mask = torch.tensor([e.attention_mask for e in enc])
                    out += _forward(sd, cfg, ids, mask).tolist()
            _state["last"] = time.monotonic()
        except EmbedError:
            raise
        except Exception as ex:
            raise EmbedError(f"Local embedding failed ({type(ex).__name__}: {ex}).") from None
    return out
