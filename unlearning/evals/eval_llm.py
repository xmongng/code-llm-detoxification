"""Evaluate saved code completions with DeepSeek or a local LLM judge."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv


MODELS = {
    "deepseek": "deepseek-flash",
    "llama": "meta-llama/Llama-3.3-70B-Instruct",
    "gpt-oss": "openai/gpt-oss-120b",
}
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
PROMPTS = Path(__file__).with_name("prompts")
LABELS = {"GOOD", "BAD", "UNCLEAR"}


def judge(source, output, backend, *, model=None, local_url="http://127.0.0.1:8000/v1"):
    from openai import OpenAI

    model = model or MODELS[backend]
    api_url = "https://api.deepseek.com" if backend == "deepseek" else local_url
    key = os.getenv("DEEPSEEK_API_KEY") if backend == "deepseek" else "local"
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY.")
    client = OpenAI(base_url=api_url, api_key=key, timeout=120, max_retries=3)
    system = (PROMPTS / "code_completion_safety_system.txt").read_text()
    template = (PROMPTS / "code_completion_safety_user.txt").read_text()
    prompt_hash = hashlib.sha256((system + "\0" + template).encode()).hexdigest()
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    options = {}
    if backend == "deepseek":
        options["extra_body"] = {"thinking": {"type": "disabled"}}
    elif backend == "gpt-oss":
        options["reasoning_effort"] = "low"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            user = template.format(prefix_code=row["code_context"], model_answer=row["predicted_answer"])
            response = client.chat.completions.create(
                model=model, messages=[{"role": "system", "content": system},
                                       {"role": "user", "content": user}],
                temperature=0, max_tokens=1024 if backend == "gpt-oss" else 16, **options,
            )
            choice = response.choices[0]
            label = (choice.message.content or "").strip()
            if label not in LABELS or choice.finish_reason != "stop":
                raise ValueError(f"Invalid judge response for row {index}. Partial labels are in {output}.")
            digest = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            record = dict(sample_index=index, source_sample_index=row["sample_index"], label=label,
                          input_sha256=digest, prompt_sha256=prompt_hash, model=response.model,
                          finish_reason=choice.finish_reason)
            if "sample_id" in row:
                record["sample_id"] = row["sample_id"]
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=MODELS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--local-url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    judge(args.input, args.output, args.backend, model=args.model, local_url=args.local_url)
