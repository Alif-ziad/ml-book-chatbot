"""Calls to the language model. Two providers, both on free tiers: Groq and Google Gemini.

The key is read from an environment variable (GROQ_API_KEY or GEMINI_API_KEY), never from code.
Both calls ask for a JSON object back and use temperature 0 so answers are repeatable.
"""
from __future__ import annotations

import json
import re
import time

import httpx

from .config import settings


class LLMError(RuntimeError):
    """The model could not be reached or did not return usable JSON."""


class LLMReplyError(LLMError):
    """The model answered, but not with a usable JSON object (the caller may ask once more).
    `usage` holds the token counts of that answer, so they can still be counted."""

    usage: dict = {}


class LLMUsage(dict):
    """Token counts and time for one call (printed in the logs; used for the cost/speed bonus)."""


def complete_json(system: str, user: str) -> tuple[dict, LLMUsage]:
    provider = settings.llm_provider
    if provider == "groq":
        call = _groq
    elif provider == "gemini":
        call = _gemini
    else:
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use 'groq' or 'gemini'.")
    last = None
    for attempt in range(3):
        t = time.perf_counter()
        try:
            text, usage = call(system, user)
            usage["seconds"] = round(time.perf_counter() - t, 2)
            try:
                return _parse_json(text), usage
            except LLMReplyError as e:
                e.usage = usage
                raise
        except _Retry as e:
            last = e
            if attempt < 2:
                time.sleep(min(e.wait or 3 * (attempt + 1), 45))
    raise LLMError(f"The language model is not answering right now ({last}). Try again in a minute.")


class _Retry(Exception):
    def __init__(self, msg: str, wait: float = 0):
        super().__init__(msg)
        self.wait = wait


def _retry_wait(r: httpx.Response) -> float:
    """Seconds the service asks us to wait (Retry-After header, or Gemini's 'retryDelay': '17s')."""
    try:
        if r.headers.get("retry-after"):
            return float(r.headers["retry-after"])
        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
        return float(m.group(1)) + 1 if m else 0
    except ValueError:
        return 0


def _check(r: httpx.Response, name: str) -> dict:
    if r.status_code in (429, 500, 502, 503, 504):
        wait = _retry_wait(r)
        if r.status_code == 429 and wait > 120:  # a daily quota, not a per-minute limit: retrying will not help
            when = f"about {wait / 3600:.0f} hours" if wait >= 5400 else f"about {max(1, round(wait / 60))} minutes"
            raise LLMError(f"{name}: the free quota for this model is used up for now (try again in {when}). "
                           "Set another model in .env (e.g. GEMINI_MODEL) or use another provider.")
        raise _Retry(f"{name} HTTP {r.status_code}", wait)
    if r.status_code in (401, 403):
        raise LLMError(f"{name} rejected the API key (HTTP {r.status_code}). Check the key in .env.")
    if r.status_code >= 400:
        raise LLMError(f"{name} returned HTTP {r.status_code}: {r.text[:200]}")
    try:
        data = r.json()
    except ValueError as e:
        raise LLMError(f"{name} sent a reply that is not JSON (HTTP {r.status_code}).") from e
    if not isinstance(data, dict):
        raise LLMError(f"{name} sent an unexpected reply.")
    return data


def _groq(system: str, user: str) -> tuple[str, LLMUsage]:
    if not settings.groq_api_key:
        raise LLMError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json={"model": settings.groq_model, "temperature": 0,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=settings.llm_timeout)
    except httpx.HTTPError as e:
        raise _Retry(f"Groq network error: {e.__class__.__name__}") from e
    data = _check(r, "Groq")
    choices = data.get("choices")
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMError(f"Groq returned no answer: {json.dumps(data)[:200]}")
    u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return content, LLMUsage(
        provider="groq", model=settings.groq_model,
        input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"))


def _gemini(system: str, user: str) -> tuple[str, LLMUsage]:
    if not settings.gemini_api_key:
        raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    try:
        r = httpx.post(
            url, headers={"x-goog-api-key": settings.gemini_api_key},
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}},
            timeout=settings.llm_timeout)
    except httpx.HTTPError as e:
        raise _Retry(f"Gemini network error: {e.__class__.__name__}") from e
    data = _check(r, "Gemini")
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and isinstance(p.get("text", ""), str))
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise LLMError(f"Gemini returned no answer: {json.dumps(data)[:200]}") from e
    if not text.strip():
        raise LLMError(f"Gemini returned an empty answer: {json.dumps(data)[:200]}")
    u = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    return text, LLMUsage(provider="gemini", model=settings.gemini_model,
                          input_tokens=u.get("promptTokenCount"), output_tokens=u.get("candidatesTokenCount"))


def _parse_json(text: str) -> dict:
    """The model's reply as a JSON object. Arrays, null or text that is not JSON raise LLMError."""
    data = _loads(text)
    if not isinstance(data, dict):
        raise LLMReplyError("The language model returned JSON that is not an object.")
    return data


def _loads(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMReplyError("The language model did not return valid JSON.")
