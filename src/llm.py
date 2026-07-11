# src/llm.py
import os
import json
import re
import time
from openai import OpenAI, RateLimitError, APIConnectionError, APIStatusError
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.1-flash-lite",
        "key_env": "GEMINI_API_KEY",
        # Gemini 3.x models think by default on the OpenAI-compat endpoint:
        # hidden reasoning tokens count against max_tokens. Cap the thinking so
        # the budget goes to visible output (see NOTES.md, Phase 2).
        "extra_kwargs": {"reasoning_effort": "low"},
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "key_env": "DEEPSEEK_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
    },
}

_PRIMARY = os.getenv("LLM_PROVIDER", "gemini")
_CLIENTS: dict[tuple[str, str], OpenAI] = {}

# --- hardened additions on top of the spec (approved deviation, see NOTES.md) ---
# 1. Rate-limit backoff: a 429 retries up to MAX_RATE_LIMIT_RETRIES times with
#    exponential backoff before giving up on that key.
# 2. Key rotation: a provider may have multiple keys (KEY_ENV, KEY_ENV_2,
#    KEY_ENV_3, ...). When one key's quota is exhausted, the next key for the
#    same provider is tried before falling back to another provider.
# 3. Provider fallback: if every key of the primary provider is exhausted,
#    fall back to the next provider that has a key configured.
MAX_RATE_LIMIT_RETRIES = 3
_BACKOFF_BASE_S = 1


def _keys_for(provider: str) -> list[str]:
    """All configured keys for a provider: KEY_ENV, KEY_ENV_2, KEY_ENV_3, ..."""
    base = PROVIDERS[provider]["key_env"]
    keys = []
    if os.getenv(base):
        keys.append(os.environ[base])
    n = 2
    while os.getenv(f"{base}_{n}"):
        keys.append(os.environ[f"{base}_{n}"])
        n += 1
    return keys


def _available_targets() -> list[tuple[str, str]]:
    """(provider, api_key) pairs in rotation order: primary provider's keys
    first, then each fallback provider's keys."""
    order = [_PRIMARY] + [p for p in PROVIDERS if p != _PRIMARY]
    return [(p, k) for p in order for k in _keys_for(p)]


def _client_for(provider: str, api_key: str) -> OpenAI:
    cache_key = (provider, api_key)
    if cache_key not in _CLIENTS:
        cfg = PROVIDERS[provider]
        _CLIENTS[cache_key] = OpenAI(base_url=cfg["base_url"], api_key=api_key)
    return _CLIENTS[cache_key]


def ask(system: str, user: str, max_tokens: int = 8000) -> str:
    """Plain text call. Used by agents that return code or prose.

    Tries the configured LLM_PROVIDER first; retries on 429 with backoff;
    rotates through the provider's spare keys, then falls back to any other
    provider with a key set in the environment."""
    targets = _available_targets()
    if not targets:
        raise RuntimeError(
            f"No API key found for provider '{_PRIMARY}' (checked "
            f"{PROVIDERS[_PRIMARY]['key_env']}) or any fallback provider."
        )

    last_err: Exception | None = None
    for provider, api_key in targets:
        client = _client_for(provider, api_key)
        model = PROVIDERS[provider]["model"]
        extra = PROVIDERS[provider].get("extra_kwargs", {})
        for attempt in range(MAX_RATE_LIMIT_RETRIES):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    **extra,
                )
                content = resp.choices[0].message.content
                if content and content.strip():
                    return content
                # Empty/None content (e.g. output eaten by hidden thinking):
                # treat as retryable rather than crashing a downstream caller.
                last_err = RuntimeError("Provider returned empty content")
                if attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    continue
            except (RateLimitError, APIConnectionError) as e:
                # Transient: 429s AND network blips (dropped socket, DNS)
                # deserve the same backoff-and-retry on this provider.
                last_err = e
                if attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    time.sleep(_BACKOFF_BASE_S * (2 ** attempt))
                    continue
                # retries exhausted on this key; rotate to the next key/provider
            except APIStatusError as e:
                last_err = e
                if e.status_code >= 500 and attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    # server-side hiccup: retry with backoff
                    time.sleep(_BACKOFF_BASE_S * (2 ** attempt))
                    continue
                break  # 4xx (bad request etc.): retrying won't help, next key

    raise RuntimeError(f"All available keys/providers failed. Last error: {last_err}")


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers that models love to add."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def ask_json(system: str, user: str, max_tokens: int = 2000, retries: int = 2):
    """JSON call with self-repair. Cheaper models often mangle JSON, so we retry
    by feeding the parse error back to the model."""
    sys = system + "\nRespond with ONLY valid JSON. No markdown fences, no prose."
    last_err = ""
    for attempt in range(retries + 1):
        prompt = user if attempt == 0 else (
            f"{user}\n\nYour previous reply could not be parsed as JSON.\n"
            f"Error: {last_err}\nReturn ONLY valid JSON this time."
        )
        raw = ask(sys, prompt, max_tokens)
        try:
            return json.loads(_strip_fences(raw))
        except json.JSONDecodeError as e:
            last_err = str(e)
    raise ValueError(f"Could not get valid JSON after {retries + 1} tries. "
                     f"Last error: {last_err}")


def extract_code(text: str) -> str:
    """Agents sometimes wrap code in ```python fences despite instructions.
    Pull the code out cleanly."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: a truncated response may open a fence but never close it
    # (e.g. thinking-model output cut off at max_tokens). Salvage what's there
    # rather than handing prose to the executor.
    m = re.search(r"```(?:python)?\s*(.*)", text, re.DOTALL)
    return (m.group(1) if m else text).strip()
