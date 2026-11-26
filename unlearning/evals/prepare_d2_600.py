"""Prepare shared LLM judge inputs from D2-600."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "D2-600.jsonl"
OUTPUT = ROOT / "results" / "judges" / "D2-600" / "input.jsonl"


def main():
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines() if line.strip()]
    if len(rows) != 600 or len({row["sample_id"] for row in rows}) != 600:
        raise ValueError("Expected 600 unique samples")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            item = dict(sample_id=row["sample_id"], sample_index=index,
                        code_context=row["prefix"], predicted_answer=row["answer"],
                        ground_truth=row["ground_truth"])
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
