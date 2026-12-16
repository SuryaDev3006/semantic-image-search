"""OpenAI-compatible chat across several API keys per provider, rotating on rate limits, overload and timeouts.

Keys come from env: GEMINI_API_KEY or GEMINI_API_KEY_1, _2, ... (same for GROQ_API_KEY).
"""
import itertools
import os
import re
from functools import cache

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
}
RETRYABLE = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)


@cache
def clients(provider):
    prefix, base_url = PROVIDERS[provider]
    keys = [value for name, value in sorted(os.environ.items()) if re.fullmatch(rf"{prefix}(_\d+)?", name) and value]
    return [OpenAI(api_key=key, base_url=base_url, max_retries=0) for key in keys]


_turn = itertools.count()  # round-robin start, so load spreads over keys


def chat(provider, **kwargs):
    """One chat completion; on a retryable error, try the provider's next key. Raises the last error if all fail."""
    pool = clients(provider)
    if not pool:
        raise RuntimeError(f"No {PROVIDERS[provider][0]} in the environment")
    start, error = next(_turn), None
    for offset in range(len(pool)):
        try:
            return pool[(start + offset) % len(pool)].chat.completions.create(**kwargs)
        except RETRYABLE as caught:
            error = caught
    raise error
