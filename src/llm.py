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
    # --- additional free-tier fallback providers (approved deviation, see
    # NOTES.md) - each is its own independent quota pool, so adding providers
    # (not just more keys on one provider) is what actually multiplies daily
    # capacity when the free-tier wall is the bottleneck.
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "model": "gemma-4-31b",  # non-thinking model; gpt-oss-120b on this
        # endpoint returns empty content (hidden reasoning eats the budget,
        # same failure mode as early Gemini - avoided deliberately)
        "key_env": "CEREBRAS_API_KEY",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest",
        "key_env": "MISTRAL_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "nvidia/nemotron-3-nano-30b-a3b:free",  # weakest instruction
        # following of the fallback chain - shared free pool, other :free
        # slugs 429'd immediately in testing; last resort only.
        "key_env": "OPENROUTER_API_KEY",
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

# Circuit breaker: when a key exhausts its quota (429 after all retries),
# skip it for a cooldown window instead of re-burning ~3-7s of backoff on
# every subsequent call. {(provider, key): unix_time_when_usable_again}
_KEY_COOLDOWN_S = 600
_key_dead_until: dict[tuple[str, str], float] = {}

# Usage tracking: accumulate tokens/cost across all calls so the UI and eval
# can report "this analysis cost N tokens ~= $X". Approx USD per 1M tokens
# (input, output) at July 2026 list prices; Gemini free tier is $0 but we
# still price it so the number reflects what a paid run would cost.
_PRICING = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "deepseek-chat": (0.27, 1.10),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}
_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


def _record_usage(model: str, usage) -> None:
    if usage is None:
        return
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    in_rate, out_rate = _PRICING.get(model, (0.0, 0.0))
    _usage["calls"] += 1
    _usage["prompt_tokens"] += pt
    _usage["completion_tokens"] += ct
    _usage["cost_usd"] += (pt * in_rate + ct * out_rate) / 1_000_000


def get_usage() -> dict:
    """Snapshot of cumulative usage since process start (or last reset)."""
    return dict(_usage)


def reset_usage() -> None:
    """Zero the counters — call at the start of a run to scope the cost to it."""
    for k in _usage:
        _usage[k] = 0 if k != "cost_usd" else 0.0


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


def ask(system: str, user: str, max_tokens: int = 8000,
        temperature: float | None = None, json_mode: bool = False) -> str:
    """Plain text call. Used by agents that return code or prose.

    Tries the configured LLM_PROVIDER first; retries on 429 with backoff;
    rotates through the provider's spare keys, then falls back to any other
    provider with a key set in the environment.
    temperature: pass ~0.2 for code generation (repeatability); None = default.
    json_mode: request native JSON output (response_format json_object)."""
    targets = _available_targets()
    if not targets:
        raise RuntimeError(
            f"No API key found for provider '{_PRIMARY}' (checked "
            f"{PROVIDERS[_PRIMARY]['key_env']}) or any fallback provider."
        )

    last_err: Exception | None = None
    for provider, api_key in targets:
        if _key_dead_until.get((provider, api_key), 0) > time.time():
            continue  # quota-dead key still cooling down; skip without burning backoff
        client = _client_for(provider, api_key)
        model = PROVIDERS[provider]["model"]
        extra = dict(PROVIDERS[provider].get("extra_kwargs", {}))
        if temperature is not None:
            extra["temperature"] = temperature
        if json_mode:
            extra["response_format"] = {"type": "json_object"}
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
                    _record_usage(model, getattr(resp, "usage", None))
                    return content
                # Empty/None content (e.g. output eaten by hidden thinking):
                # treat as retryable rather than crashing a downstream caller.
                last_err = RuntimeError("Provider returned empty content")
                if attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    continue
            except RateLimitError as e:
                last_err = e
                if attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    time.sleep(_BACKOFF_BASE_S * (2 ** attempt))
                    continue
                # quota genuinely exhausted: cool this key down so later calls
                # rotate past it instantly instead of re-burning backoff.
                # Honor the server's own "retry in Ns" hint when present
                # (per-minute limits say ~10-60s; daily caps deserve the full
                # default cooldown).
                m = re.search(r"retry in ([\d.]+)s", str(e))
                cooldown = min(float(m.group(1)) + 1, _KEY_COOLDOWN_S) if m else _KEY_COOLDOWN_S
                _key_dead_until[(provider, api_key)] = time.time() + cooldown
            except APIConnectionError as e:
                # network blip: retry with backoff, but never blame the key
                last_err = e
                if attempt < MAX_RATE_LIMIT_RETRIES - 1:
                    time.sleep(_BACKOFF_BASE_S * (2 ** attempt))
                    continue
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
    """JSON call with self-repair. Native JSON mode (response_format) makes the
    provider emit valid JSON; the strip-fences + retry loop stays as a second
    net for providers/models where the hint is best-effort."""
    sys = system + "\nRespond with ONLY valid JSON. No markdown fences, no prose."
    last_err = ""
    for attempt in range(retries + 1):
        prompt = user if attempt == 0 else (
            f"{user}\n\nYour previous reply could not be parsed as JSON.\n"
            f"Error: {last_err}\nReturn ONLY valid JSON this time."
        )
        raw = ask(sys, prompt, max_tokens, json_mode=True)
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
