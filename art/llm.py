"""Tiny JSON-returning chat helper for the aspect steps.

Works with the OpenAI API (OPENAI_API_KEY) or any OpenAI-compatible server,
e.g. a vLLM server running an open model on the Colab GPU:

    # cell 1 (background):  vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 &
    # cell 2:
    %env OPENAI_BASE_URL=http://localhost:8000/v1
    %env OPENAI_API_KEY=EMPTY
    %env ASPECT_MODEL=Qwen/Qwen2.5-7B-Instruct

ASPECT_MODEL picks the model (default gpt-5-mini; check the current price
list and model names before a large run).
"""
import json
import os
import random
import time

MODEL = os.environ.get("ASPECT_MODEL", "gpt-5-mini")
_client = None


def client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()      # reads OPENAI_API_KEY / OPENAI_BASE_URL
    return _client


def chat_json(system, user, retries=6):
    """Return (parsed JSON dict, usage dict). Raises after `retries` failures."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
            )
            txt = r.choices[0].message.content or "{}"
            u = getattr(r, "usage", None)
            usage = {"in": getattr(u, "prompt_tokens", 0) or 0, "out": getattr(u, "completion_tokens", 0) or 0}
            return json.loads(txt), usage
        except Exception as e:     # rate limits, timeouts, malformed JSON
            last = e
            delay = min(60, 2 ** attempt) * (0.5 + random.random() * 0.5)
            print(f"[llm warn] {type(e).__name__}: {str(e)[:160]} -> retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
    raise last
