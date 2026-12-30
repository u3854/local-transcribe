#!/usr/bin/env python3
"""Smoke-test matrix for OpenAI-compatible / llama-server translation & LLM models.

Tests direct translation, glossary adherence, [Background Information] disambiguation,
rolling prior-lines context, batching formats (JSON schema, JSON, <sN> XML tags, |||,
raw SRT), system-prompt handling, extra Gemma-style keys, summarization (Call A), and
temperature sensitivity.

Usage:
    python3 scripts/smoke_test_llm.py http://127.0.0.1:9931
    python3 scripts/smoke_test_llm.py http://127.0.0.1:9931 --temp 0.7 --top-p 0.6 --top-k 20
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request


def _get_json(base_url: str, path: str) -> dict:
    req = urllib.request.Request(f"{base_url}{path}")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _chat(
    base_url: str,
    messages: list[dict],
    *,
    temperature: float = 0.7,
    top_p: float = 0.6,
    top_k: int = 20,
    repeat_penalty: float = 1.05,
    max_tokens: int = 1024,
    response_format: dict | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: dict | None = None,
) -> dict:
    payload: dict = {
        "model": "local-model",
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if top_k > 0:
        payload["top_k"] = top_k
    if repeat_penalty > 0:
        payload["repeat_penalty"] = repeat_penalty
    if response_format is not None:
        payload["response_format"] = response_format
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if chat_template_kwargs is not None:
        payload["chat_template_kwargs"] = chat_template_kwargs

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ms = (time.perf_counter() - t0) * 1000
        choice = body["choices"][0]
        timings = body.get("timings", {})
        usage = body.get("usage", {})
        return {
            "ok": True,
            "content": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
            "ms": round(ms, 1),
            "prompt_tok": usage.get("prompt_tokens"),
            "comp_tok": usage.get("completion_tokens"),
            "tps": round(timings.get("predicted_per_second", 0), 1) if timings else None,
        }
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t0) * 1000
        return {
            "ok": False,
            "status": e.code,
            "error": e.read().decode("utf-8", errors="replace")[:300],
            "ms": round(ms, 1),
        }


def _run_case(base_url: str, name: str, messages: list[dict], **kwargs) -> None:
    print(f"\n=== {name} ===")
    res = _chat(base_url, messages, **kwargs)
    if not res["ok"]:
        print(f"ERROR ({res.get('status')}) in {res['ms']}ms: {res['error']}")
        return
    print(
        f"OK | {res['ms']}ms | in={res['prompt_tok']} out={res['comp_tok']} | "
        f"{res['tps']} tok/s | finish={res['finish_reason']}"
    )
    print(res["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test an OpenAI-compatible LLM server.")
    parser.add_argument(
        "base_url",
        nargs="?",
        default="http://127.0.0.1:9931",
        help="Server origin (without /v1), e.g. http://127.0.0.1:9931",
    )
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repeat-penalty", type=float, default=1.05)
    parser.add_argument(
        "--skip-combined",
        action="store_true",
        help="Skip the 10-cue combined and multi-line follow-up probes",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    sampler = dict(
        temperature=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        repeat_penalty=args.repeat_penalty,
    )

    print("Checking /v1/models and /props...")
    models = _get_json(base_url, "/v1/models")
    print("MODELS:", json.dumps(models, ensure_ascii=False))
    try:
        props = _get_json(base_url, "/props")
        slim = {
            k: props[k]
            for k in ("default_generation_settings", "model_path", "modalities", "chat_template")
            if k in props
        }
        if "default_generation_settings" in slim:
            dgs = slim["default_generation_settings"]
            slim["n_ctx"] = dgs.get("n_ctx")
            slim["default_params"] = {
                k: dgs.get("params", {}).get(k)
                for k in ("temperature", "top_p", "top_k", "repeat_penalty")
            }
            del slim["default_generation_settings"]
        print("PROPS:", json.dumps(slim, ensure_ascii=False, indent=2))
    except Exception as exc:
        print("PROPS unavailable:", exc)

    # 1. Direct single cue
    _run_case(
        base_url,
        "1a. Direct single cue (EN -> ES, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into Spanish, and output only the translation "
                    "result without any extra explanation:\n\n"
                    "Wait, did you already commit the fix before running the smoke test?"
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "1b. Direct single cue (EN -> JA, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into Japanese, and output only the translation "
                    "result without any extra explanation:\n\n"
                    "Hold on, I'll check the logs once the server finishes booting up."
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "1c. Direct single cue (ZH -> EN, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into English, and output only the translation "
                    "result without any extra explanation:\n\n"
                    "这个功能还在灰度测试阶段，暂时不要全量发布。"
                ),
            }
        ],
        **sampler,
    )

    # 2. Terminology / Glossary intervention
    _run_case(
        base_url,
        "2a. Glossary intervention (EN -> ES, forced term)",
        [
            {
                "role": "user",
                "content": (
                    "Reference the following translations:\n"
                    "Mana Surge translates to Oleada Arcana\n"
                    "local-transcribe translates to LocalTranscribe\n"
                    "Translate the following text into Spanish, and output only the translation "
                    "result without any extra explanation:\n\n"
                    "After enabling Mana Surge in local-transcribe, the pipeline runs twice as fast."
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "2b. Glossary intervention (ZH -> EN, official Chinese format)",
        [
            {
                "role": "user",
                "content": (
                    "参考下面的翻译：\n"
                    "法力涌动翻译成Arcane Tide\n"
                    "冷却缩减翻译成CD Reduction\n"
                    "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n"
                    "集齐30枚铭文后，释放技能可获得法力涌动与冷却缩减效果。"
                ),
            }
        ],
        **sampler,
    )

    # 3. Background information disambiguation
    ambig = "Ensure every transaction is rolled back if the bank rejects the commit."
    _run_case(
        base_url,
        "3a. Ambiguous WITHOUT background (EN -> ZH)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into Chinese, and output only the translation "
                    "result without any extra explanation:\n\n"
                    f"{ambig}"
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "3b. Ambiguous WITH [Background Information] (database context, EN -> ZH)",
        [
            {
                "role": "user",
                "content": (
                    "[Background Information]\n"
                    "This is a distributed database engineering talk. 'transaction' means database "
                    "事务, 'bank' refers to a memory bank (存储体), and 'commit' means database 提交.\n\n"
                    "Please translate the following text into Chinese, taking the provided "
                    "background information into consideration. Output only the translation result "
                    "without any extra explanation:\n\n"
                    "[Source Text]\n"
                    f"{ambig}"
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "3c. Register/gender WITH background (EN -> ES)",
        [
            {
                "role": "user",
                "content": (
                    "[Background Information]\n"
                    "A female mentor is speaking formally to a senior doctor she does not know well.\n\n"
                    "Please translate the following text into Spanish, taking the provided "
                    "background information into consideration. Output only the translation result "
                    "without any extra explanation:\n\n"
                    "[Source Text]\n"
                    "I am glad you came early; as the lead researcher, I need your advice on this patient."
                ),
            }
        ],
        **sampler,
    )

    # 4. Rolling prior-lines context
    _run_case(
        base_url,
        "4. Rolling prior lines as background (EN -> JA)",
        [
            {
                "role": "user",
                "content": (
                    "[Background Information]\n"
                    "Previous subtitle lines for context only (DO NOT translate these):\n"
                    "- Dr. Tanaka introduced a new neural codec called VeloVoice.\n"
                    "- She mentioned it cuts latency down to forty milliseconds.\n\n"
                    "Translate ONLY the following source text into Japanese, and output only the "
                    "translation result without any extra explanation:\n\n"
                    "[Source Text]\n"
                    "And when she tested it on a laptop, it didn't even touch the GPU."
                ),
            }
        ],
        **sampler,
    )

    # 5. Batching formats (5 cues)
    cues = [
        (1, "Welcome back to the channel."),
        (2, "Today we are testing a local translation model."),
        (3, "It runs completely offline on a single GPU."),
        (4, "Let's check if it preserves subtitle indices."),
        (5, "Drop your results in the comments below."),
    ]
    cues_json = json.dumps([{"index": i, "text": t} for i, t in cues], ensure_ascii=False, indent=2)
    json_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "srt_batch_translation",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "translations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "index": {"type": "integer"},
                                "text": {"type": "string"},
                            },
                            "required": ["index", "text"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["translations"],
                "additionalProperties": False,
            },
        },
    }
    json_prompt = (
        "### Task\n"
        "Translate the user-facing text within the following JSON data into Spanish.\n\n"
        "### Strict Rules\n"
        "1. Preserve the exact JSON structure and integer `index` values.\n"
        "2. Translate ONLY the `text` string values.\n"
        "3. Output only the JSON result without extra explanation.\n\n"
        "### Source Data\n"
        f'{{"translations": {cues_json}}}'
    )
    _run_case(
        base_url,
        "5a. JSON batch WITH json_schema (EN -> ES, user-only)",
        [{"role": "user", "content": json_prompt}],
        response_format=json_schema,
        **sampler,
    )
    _run_case(
        base_url,
        "5b. JSON batch WITHOUT json_schema (EN -> ES, user-only)",
        [{"role": "user", "content": json_prompt}],
        **sampler,
    )

    delim_lines = "\n".join(f"<s{i}>{t}</s{i}>" for i, t in cues)
    _run_case(
        base_url,
        "5c. XML/tag delimiter batch (EN -> ES, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the text inside each <sN>...</sN> tag into Spanish. "
                    "You MUST preserve every tag <s1> through <s5> exactly in place and output "
                    "only the translated tagged lines without any extra explanation:\n\n"
                    f"{delim_lines}"
                ),
            }
        ],
        **sampler,
    )

    pipe_lines = "\n".join(f"{i} ||| {t}" for i, t in cues)
    _run_case(
        base_url,
        "5d. Number + ||| delimiter batch (EN -> ES, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into Spanish. You must retain the exact same "
                    "number of `|||` delimiters and leading index numbers. Output only the "
                    "translated result without extra explanation:\n\n"
                    f"{pipe_lines}"
                ),
            }
        ],
        **sampler,
    )

    raw_srt = (
        "1\n00:00:01,000 --> 00:00:03,200\nWelcome back to the channel.\n\n"
        "2\n00:00:03,400 --> 00:00:06,100\nToday we are testing a local translation model.\n\n"
        "3\n00:00:06,300 --> 00:00:08,900\nIt runs completely offline on a single GPU."
    )
    _run_case(
        base_url,
        "5e. Raw SRT block preservation (EN -> ES, user-only)",
        [
            {
                "role": "user",
                "content": (
                    "Translate only the subtitle text in the following SRT file into Spanish. "
                    "Keep all cue numbers, timestamps, and blank lines exactly unchanged. "
                    "Output only the translated SRT without any extra explanation:\n\n"
                    f"{raw_srt}"
                ),
            }
        ],
        **sampler,
    )

    # 6. System prompt & Gemma-style extra keys
    _run_case(
        base_url,
        "6a. System + User (like current translate.py Call B)",
        [
            {
                "role": "system",
                "content": (
                    "You are a precise subtitle translator translating into Spanish. "
                    "Return ONLY the translated text."
                ),
            },
            {
                "role": "user",
                "content": "Wait, did you already commit the fix before running the smoke test?",
            },
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "6b. Extra Gemma keys (reasoning_effort + chat_template_kwargs)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the following text into Spanish, and output only the translation "
                    "result without any extra explanation:\n\n"
                    "Wait, did you already commit the fix before running the smoke test?"
                ),
            }
        ],
        reasoning_effort="none",
        chat_template_kwargs={"enable_thinking": False},
        **sampler,
    )

    # 7. Summarization probe (Call A scene brief test)
    _run_case(
        base_url,
        "7. Summarization probe (Call A scene brief test)",
        [
            {
                "role": "system",
                "content": (
                    "Summarize the scene, topic, speaker context, and proper nouns in 2-3 concise "
                    "sentences. Output plain prose only (no translations, no headings)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "[1 | 00:00:01-00:00:05] Uh so yeah, like, we are looking at uh Project Horizon right here.\n"
                    "[2 | 00:00:05-00:00:10] If you look at the Q3 numbers, uh, latency spiked to 420ms on the Tokyo cluster.\n"
                    "[3 | 00:00:10-00:00:14] Ravi suggested switching to Redis Sentinel before Friday."
                ),
            },
        ],
        **sampler,
    )

    # 8. Temperature comparison on technical sentence
    src_tech = "The KV cache eviction policy drops stale attention blocks under memory pressure."
    for temp in (0.7, 0.2):
        _run_case(
            base_url,
            f"8. Temperature={temp} (EN -> JA)",
            [
                {
                    "role": "user",
                    "content": (
                        "Translate the following text into Japanese, and output only the translation "
                        "result without any extra explanation:\n\n"
                        f"{src_tech}"
                    ),
                }
            ],
            **{**sampler, "temperature": temp},
        )

    if args.skip_combined:
        return

    # 9. Combined 10-cue batch (Background + Glossary + Rolling prior lines) & multi-line cues
    cues10 = [
        (1, "Alright, let us commit this patch before we run the smoke test."),
        (2, "Wait—did the KV cache evict the old blocks?"),
        (3, "Yes, under memory pressure it dropped the stale entries."),
        (4, "Nice, latency is down to forty milliseconds now."),
        (5, "Remember we call the new mode TurboSlice."),
        (6, "Let us check if she already pushed the fix to main."),
        (7, "Good call, otherwise CI will fail on the transaction test."),
        (8, "If the bank rejects the commit, roll everything back."),
        (9, "Should I keep the prompt strictly user-only?"),
        (10, "Yep, that way there is zero risk of drifting."),
    ]
    delim10 = "\n".join(f"{i} ||| {t}" for i, t in cues10)
    xml10 = "\n".join(f"<s{i}>{t}</s{i}>" for i, t in cues10)
    bg_glossary = (
        "[Background Information]\n"
        "Two software engineers speaking casually (use informal tone) on a livestream while "
        'debugging a database and LLM inference engine. "smoke test" means software sanity check '
        '(NOT fumigation). "bank" means memory bank. "transaction" and "commit" are database/git terms.\n'
        "Previous lines (DO NOT translate):\n"
        "- Dr. Maya showed us her benchmark script earlier.\n\n"
        "Reference the following translations:\n"
        "TurboSlice translates to TurboSlice\n"
        "KV cache translates to caché KV\n\n"
    )
    _run_case(
        base_url,
        "9a. 10-cue ||| + BG + Glossary + Rolling (EN -> ES)",
        [
            {
                "role": "user",
                "content": (
                    bg_glossary
                    + "Translate ONLY the numbered lines below into Spanish. Preserve every leading "
                    "index number and `|||` delimiter exactly. Output only the translated lines:\n\n"
                    + delim10
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "9b. 10-cue <sN> + BG + Glossary + Rolling (EN -> ES)",
        [
            {
                "role": "user",
                "content": (
                    bg_glossary
                    + "Translate ONLY the text inside each <sN>...</sN> tag into Spanish. Preserve "
                    "every tag <s1> through <s10> exactly in place. Output only the translated tagged lines:\n\n"
                    + xml10
                ),
            }
        ],
        **sampler,
    )
    _run_case(
        base_url,
        "9c. Multi-line cues with <sN> (EN -> ES)",
        [
            {
                "role": "user",
                "content": (
                    "Translate the text inside each <sN>...</sN> tag into Spanish. Preserve every "
                    "tag exactly and keep line breaks inside a tag only where natural. Output only "
                    "the tagged result:\n\n"
                    "<s1>First line of cue one\nsecond line of cue one.</s1>\n"
                    "<s2>Single line cue two.</s2>\n"
                    '<s3>Cue three with "quotes"\nand a continuation.</s3>'
                ),
            }
        ],
        **sampler,
    )


if __name__ == "__main__":
    main()
