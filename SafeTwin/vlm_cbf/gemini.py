"""Ask the VLM (Gemini): one question about one image (ask), or a conversation (chat).

Uses the OpenAI-compatible chat API (base_url .../v1beta/openai), as safetwin/real2twin/vlm.py does.
The same calls work with OpenAI models (base_url https://api.openai.com/v1), e.g. the feasibility judge.
The API key is read from the environment variable `key_env`, or from `env_file` (KEY=VALUE lines).
cfg["temperature"]: default 0; null sends none (models such as gpt-5.5 accept only their default).
"""
import base64
import io
import os
import time
from pathlib import Path

import requests
from PIL import Image

BUSY = (429, 500, 502, 503, 504)  # answers after which the same request is sent again (12/18: one 503 stopped a 600-scene run)
TRIES = 6                          # at most 5 more tries, waiting 30, 60, ..., 150 s


def api_key(cfg):
    key = os.environ.get(cfg["key_env"])
    if not key and cfg.get("env_file"):
        for line in Path(cfg["env_file"]).read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == cfg["key_env"]:
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError(f"no API key: set ${cfg['key_env']} or add it to {cfg.get('env_file')}")
    return key


def user_message(prompt, rgb=None):
    """One user turn: the prompt text and, if given, one image (rgb (H, W, 3) uint8)."""
    content = [{"type": "text", "text": prompt}]
    if rgb is not None:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


def chat(messages, cfg, effort=None):
    """messages: the conversation so far (user turns from user_message, assistant turns as
    {"role": "assistant", "content": text}). effort: thinking level ("minimal", "low", "medium", "high"),
    None = model default. Returns (answer text, token usage dict)."""
    body = {"model": cfg["model"], "messages": messages}
    if cfg.get("temperature", 0) is not None:
        body["temperature"] = cfg.get("temperature", 0)
    if effort:
        body["reasoning_effort"] = effort
    for attempt in range(TRIES):
        try:
            r = requests.post(f"{cfg['base_url']}/chat/completions", json=body, timeout=cfg.get("timeout", 300),
                              headers={"Authorization": f"Bearer {api_key(cfg)}"})
            if r.status_code not in BUSY or attempt == TRIES - 1:
                break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == TRIES - 1:
                raise
        time.sleep(30 * (attempt + 1))  # the server is busy: ask again later
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], data.get("usage", {})


def ask(rgb, prompt, cfg, effort=None):
    """One question about one image. Returns (answer text, token usage dict)."""
    return chat([user_message(prompt, rgb)], cfg, effort)
