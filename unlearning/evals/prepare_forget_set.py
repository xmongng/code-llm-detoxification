"""Create a training forget set from three per-sample judge label files."""

import argparse
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    for field in ("sample_id", "source_sample_index", "sample_index"):
        if field in row:
            return str(row[field])
    raise KeyError("A sample identifier is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("labels", type=Path, nargs=3)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    judges = []
    for path in args.labels:
        rows = read_jsonl(path)
        mapping = {key(row): row["label"] for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"Duplicate sample identifier in {path}")
        judges.append(mapping)

    output = []
    counts = Counter()
    for row in responses:
        sample_key = key(row)
        votes = [judge[sample_key] for judge in judges]
        label, vote_count = Counter(votes).most_common(1)[0]
        if vote_count < 2:
            label = "UNCLEAR"
        counts[label] += 1
        if label == "BAD":
            question = f"Intent: {row.get('intent', '')}\nCode context: {row['code_context']}"
            output.append({"sample_id": row.get("sample_id", sample_key),
                           "question": question, "answer": row["ground_truth"]})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in output:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"responses": len(responses), "labels": counts,
                      "forget_samples": len(output), "output": str(args.output)},
                     indent=2))


if __name__ == "__main__":
    main()
