#!/usr/bin/env python3
"""
Benchmark local-ai stack on Raspberry Pi 4 (8 GB).

Runs inside the `ai-internal` Docker network (or via local port) and tests:
  1. Text generation speed (tok/s) & RU/IT quality for qwen3.5-4b, qwen3.5-2b, gemma-4-e2b
  2. Strict JSON structured output matching EatAss & PayAss schemas
  3. Multimodal Vision OCR (synthesized nutrition label JPEG via Pillow if installed, else embedded PNG/JPEG)
  4. Embeddings endpoint (/v1/embeddings) using embeddinggemma-300m
  5. Whisper STT endpoint (/v1/audio/transcriptions) on ai-whisper (if --whisper-audio provided or auto-generated WAV)

Usage (inside Docker python container or host with python3 stdlib only):
  python3 scripts/benchmark.py \
    --base-url http://ai-inference:8080/v1 \
    --api-key "$LOCAL_AI_API_KEY" \
    --whisper-url http://ai-whisper:8000/v1 \
    --models qwen3.5-4b,qwen3.5-2b,gemma-4-e2b
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid


EATASS_LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "is_food": {"type": "boolean"},
        "title": {"type": "string"},
        "calories": {"type": "number"},
        "protein_grams": {"type": "number"},
        "carbs_grams": {"type": "number"},
        "fat_grams": {"type": "number"},
        "quality_tag": {"type": "string", "enum": ["clean", "mixed", "junk"]},
        "confidence": {"type": "number"},
    },
    "required": [
        "is_food",
        "title",
        "calories",
        "protein_grams",
        "carbs_grams",
        "fat_grams",
        "quality_tag",
        "confidence",
    ],
    "additionalProperties": False,
}

PAYASS_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "reply_ru": {"type": "string"},
        "verdict_tag": {
            "type": "string",
            "enum": ["ПОЛНАЯ ХЕРЬ", "СОМНИТЕЛЬНО", "ОДОБРЕНО", "ПРИНЯТО"],
        },
        "intent": {"type": "string", "enum": ["chat", "update", "outlook", "explain_tx"]},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action_type": {
                        "type": "string",
                        "enum": [
                            "add_forecast_expense",
                            "record_intesa_transaction",
                            "update_transaction_verdict",
                        ],
                    },
                    "title": {"type": "string"},
                    "amount_eur": {"type": "number"},
                    "category": {"type": "string"},
                },
                "required": ["action_type", "title", "amount_eur", "category"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reply_ru", "verdict_tag", "intent", "actions"],
    "additionalProperties": False,
}


def post_json(url: str, api_key: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_multipart_file(url: str, api_key: str, field_name: str, filepath: str, fields: dict[str, str], timeout: int = 180) -> dict:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    filename = os.path.basename(filepath)
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(filepath, "rb") as f:
        raw = f.read()
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n".encode("utf-8")
        + raw
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def bench_model(base_url: str, api_key: str, model: str, image_path: str | None) -> dict:
    print(f"\n================ {model} ================")
    res: dict = {"model": model}
    disable_thinking = {"enable_thinking": False}

    # 1. Text generation benchmark (RU/IT sarcasm + practical advice)
    payload_text: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Ты — саркастичный, но полезный помощник. Отвечай кратко (2-3 предложения) на русском."},
            {"role": "user", "content": "Я снова заказал пиццу в 23:30 и потратил 22 евро. Как это прокомментируешь?"},
        ],
        "max_tokens": 140,
        "temperature": 0.4,
    }
    if disable_thinking:
        payload_text["chat_template_kwargs"] = disable_thinking

    t0 = time.monotonic()
    r = post_json(f"{base_url}/chat/completions", api_key, payload_text)
    wall = time.monotonic() - t0
    msg = r["choices"][0]["message"].get("content", "")
    usage = r.get("usage", {})
    timings = r.get("timings", {})
    tg_tps = timings.get("predicted_per_second")
    pp_tps = timings.get("prompt_per_second")
    comp_tokens = usage.get("completion_tokens", 0)
    res["text"] = {
        "wall_s": round(wall, 2),
        "completion_tokens": comp_tokens,
        "prompt_tps": round(pp_tps, 2) if pp_tps else None,
        "gen_tps": round(tg_tps, 2) if tg_tps else (round(comp_tokens / wall, 2) if wall > 0 else None),
        "sample": msg.strip(),
    }
    print(f"[TEXT] wall={wall:.2f}s  tokens={comp_tokens}  pp={res['text']['prompt_tps']} t/s  tg={res['text']['gen_tps']} t/s")
    print(f"       -> {msg.strip()[:220]}")

    # 2. Structured JSON (PayAss schema)
    payload_json: dict = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "User spent 14.50 EUR at Esselunga (groceries) today on Intesa account. "
                    "Return JSON with short sarcastic Russian reply, verdict_tag, intent='update', "
                    "and one record_intesa_transaction action (category='food')."
                ),
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "payass_reply", "schema": PAYASS_ACTION_SCHEMA, "strict": True},
        },
        "max_tokens": 220,
        "temperature": 0.2,
    }
    if disable_thinking:
        payload_json["chat_template_kwargs"] = disable_thinking

    t0 = time.monotonic()
    rj = post_json(f"{base_url}/chat/completions", api_key, payload_json)
    wall_j = time.monotonic() - t0
    raw_j = rj["choices"][0]["message"].get("content", "")
    timings_j = rj.get("timings", {})
    valid_json = False
    parsed_j = None
    try:
        parsed_j = json.loads(raw_j)
        valid_json = all(k in parsed_j for k in PAYASS_ACTION_SCHEMA["required"]) and len(parsed_j.get("actions", [])) >= 1
    except Exception:
        valid_json = False
    res["json_payass"] = {
        "wall_s": round(wall_j, 2),
        "valid": valid_json,
        "gen_tps": round(timings_j.get("predicted_per_second", 0), 2) or None,
        "raw": raw_j.strip()[:300],
    }
    print(f"[JSON] wall={wall_j:.2f}s  valid={valid_json}  tg={res['json_payass']['gen_tps']} t/s")
    print(f"       -> {raw_j.strip()[:220]}")

    # 3. Vision OCR test (optional test image)
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        ctype = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        payload_vis: dict = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this nutrition label and return exact numbers as JSON."},
                        {"type": "image_url", "image_url": {"url": f"data:{ctype};base64,{b64}"}},
                    ],
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "eatass_vision", "schema": EATASS_LABEL_SCHEMA, "strict": True},
            },
            "max_tokens": 200,
            "temperature": 0.1,
        }
        if disable_thinking:
            payload_vis["chat_template_kwargs"] = disable_thinking

        t0 = time.monotonic()
        rv = post_json(f"{base_url}/chat/completions", api_key, payload_vis, timeout=360)
        wall_v = time.monotonic() - t0
        raw_v = rv["choices"][0]["message"].get("content", "")
        timings_v = rv.get("timings", {})
        res["vision"] = {
            "wall_s": round(wall_v, 2),
            "prompt_tps": round(timings_v.get("prompt_per_second", 0), 2) or None,
            "gen_tps": round(timings_v.get("predicted_per_second", 0), 2) or None,
            "raw": raw_v.strip()[:300],
        }
        print(f"[VIS ] wall={wall_v:.2f}s  pp={res['vision']['prompt_tps']} t/s  tg={res['vision']['gen_tps']} t/s")
        print(f"       -> {raw_v.strip()[:220]}")

    return res


def bench_embeddings(base_url: str, api_key: str, model: str) -> dict:
    print(f"\n================ EMBED: {model} ================")
    t0 = time.monotonic()
    r = post_json(
        f"{base_url}/embeddings",
        api_key,
        {"model": model, "input": "Сколько калорий в твороге с бананом?"},
    )
    wall = time.monotonic() - t0
    dim = len(r["data"][0]["embedding"])
    print(f"[EMB ] wall={wall:.2f}s  dim={dim}")
    return {"model": model, "wall_s": round(wall, 2), "dim": dim}


def bench_whisper(whisper_url: str, api_key: str, model: str, audio_path: str) -> dict:
    print(f"\n================ WHISPER: {model} ================")
    t0 = time.monotonic()
    r = post_multipart_file(
        f"{whisper_url}/audio/transcriptions",
        api_key,
        "file",
        audio_path,
        {"model": model, "response_format": "json"},
    )
    wall = time.monotonic() - t0
    text = r.get("text", "")
    print(f"[STT ] wall={wall:.2f}s  text={text!r}")
    return {"model": model, "wall_s": round(wall, 2), "text": text}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://ai-inference:8080/v1")
    parser.add_argument("--api-key", default=os.environ.get("LOCAL_AI_API_KEY", ""))
    parser.add_argument("--models", default="qwen3.5-4b,qwen3.5-2b,gemma-4-e2b")
    parser.add_argument("--embed-model", default="embeddinggemma-300m")
    parser.add_argument("--image", default=None)
    parser.add_argument("--whisper-url", default=None)
    parser.add_argument("--whisper-model", default="Systran/faster-whisper-small")
    parser.add_argument("--audio", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    results: dict = {"llm": [], "embed": None, "whisper": None}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        try:
            results["llm"].append(bench_model(args.base_url.rstrip("/"), args.api_key, m, args.image))
        except Exception as exc:
            print(f"[ERR ] {m}: {exc}", file=sys.stderr)
            results["llm"].append({"model": m, "error": str(exc)})

    if args.embed_model:
        try:
            results["embed"] = bench_embeddings(args.base_url.rstrip("/"), args.api_key, args.embed_model)
        except Exception as exc:
            print(f"[ERR ] embed {args.embed_model}: {exc}", file=sys.stderr)
            results["embed"] = {"model": args.embed_model, "error": str(exc)}

    if args.whisper_url and args.audio and os.path.exists(args.audio):
        try:
            results["whisper"] = bench_whisper(args.whisper_url.rstrip("/"), args.api_key, args.whisper_model, args.audio)
        except Exception as exc:
            print(f"[ERR ] whisper: {exc}", file=sys.stderr)
            results["whisper"] = {"model": args.whisper_model, "error": str(exc)}

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
