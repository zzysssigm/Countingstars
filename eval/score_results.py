#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e


def coerce_number_list(value: Any) -> Optional[List[int]]:
    if isinstance(value, list):
        out: List[int] = []
        for x in value:
            if isinstance(x, bool):
                return None
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                out.append(int(x))
                continue
            if isinstance(x, str) and x.strip().lstrip("-").isdigit():
                out.append(int(x.strip()))
                continue
            return None
        return out
    return None


def multiset_recall(pred: List[int], ref: List[int]) -> float:
    if not ref:
        return 1.0
    p = Counter(pred)
    r = Counter(ref)
    hit = sum(min(p[k], r[k]) for k in r.keys())
    return hit / len(ref)


def item_accuracy(pred: List[int], ref: List[int]) -> float:
    if not ref:
        return 1.0
    correct = 0
    for i, expected in enumerate(ref):
        if i < len(pred) and pred[i] == expected:
            correct += 1
    return correct / len(ref)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Re-score previously collected responses.jsonl without API calls.")
    p.add_argument("--responses", required=True, type=Path, help="Path to responses.jsonl")
    p.add_argument("--out", required=True, type=Path, help="Where to write summary.json")
    args = p.parse_args(argv)

    rows = list(iter_jsonl(args.responses))
    valid: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        pred = coerce_number_list(r.get("predicted_list"))
        ref = coerce_number_list(r.get("reference_list"))
        if pred is None or ref is None:
            continue
        valid.append((pred, ref))

    exact = sum(1 for pred, ref in valid if pred == ref)
    avg_item = sum(item_accuracy(pred, ref) for pred, ref in valid) / len(valid) if valid else 0.0
    avg_recall = sum(multiset_recall(pred, ref) for pred, ref in valid) / len(valid) if valid else 0.0

    summary = {
        "evaluated": len(valid),
        "exact_match_count": exact,
        "exact_match_rate": exact / len(valid) if valid else 0.0,
        "avg_item_accuracy": avg_item,
        "avg_multiset_recall": avg_recall,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

