"""عميل خادم jev المحلي (نموذج قرار: حالة + أسئلة مُنمَّطة ← احتمالات معايَرة، بلا توليد نص).

يعمل على المعالج (OpenVINO) فلا يزاحم Ollama على الـ GPU، لذلك لا يمرّ عبر قفل llm.
الأخطاء تُرفع كـ llm.LLMError كي تعامَل في ai.py كأي فشل لنموذج محلي.
"""
import json, time, urllib.error, urllib.request

import config
import llm

_seen = {"at": 0.0, "url": None, "name": None}


def _url(cfg=None):
    return (cfg or config.current()).ai_jev_url.rstrip("/")


def model_name(cfg=None, ttl=30.0):
    """اسم النموذج الذي يخدمه jev (مثل jevos-v4)، أو None إن كان الخادم لا يردّ. يُخزَّن ttl ثانية."""
    url = _url(cfg)
    now = time.monotonic()
    if _seen["url"] != url or now - _seen["at"] > ttl:
        name = None
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=2) as r:
                models = json.loads(r.read()).get("models") or []
            names = [m.get("name") for m in models if isinstance(m, dict)]
            name = next((n for n in names if n and n != "jev-latest"), None) or (names[0] if names else None)
        except (urllib.error.URLError, ValueError, OSError, AttributeError):
            name = None
        _seen.update(at=now, url=url, name=name)
    return _seen["name"]


def decide(state, questions, cfg=None, timeout=60):
    """POST /v1/systemone. يعيد answers: {اسم السؤال: {...}}.
    خادم متوقف => LLMError عادي (توقف المرحلة). طلب مرفوض أو ردّ غير مفهوم => LLMError(bad=True)."""
    body = {"model": "jev-latest", "state": state, "questions": questions}
    req = urllib.request.Request(_url(cfg) + "/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as ex:
        raise llm.LLMError(f"jev answered {ex.code}.", bad=400 <= ex.code < 500) from None
    except urllib.error.URLError:
        _seen["at"] = 0.0
        raise llm.LLMError("jev isn't running. Start it with: ~/apps/jev/start-jev.sh") from None
    except (ValueError, OSError) as ex:
        raise llm.LLMError(f"jev gave an unreadable answer ({type(ex).__name__}).", bad=True) from None
    answers = out.get("answers") if isinstance(out, dict) else None
    if not isinstance(answers, dict):
        raise llm.LLMError("jev returned no answers.", bad=True)
    return answers
