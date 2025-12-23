#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests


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


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def stable_request_key(model: str, system_prompt: str, user_prompt: str) -> str:
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\0")
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\0")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()


def try_parse_json(text: str) -> Tuple[Optional[Any], Optional[str]]:
    text = text.strip()
    if not text:
        return None, "empty_response"
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass

    # Attempt to extract a JSON object/array from extra text.
    candidates: List[str] = []
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])
    if "[" in text and "]" in text:
        candidates.append(text[text.find("[") : text.rfind("]") + 1])

    for c in candidates:
        try:
            return json.loads(c), "extracted_json"
        except json.JSONDecodeError:
            continue

    return None, "json_parse_failed"


def coerce_number_list(value: Any) -> Optional[List[int]]:
    if isinstance(value, list):
        out: List[int] = []
        for x in value:
            if isinstance(x, bool):
                return None
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                out.append(int(x))
                continue
            if isinstance(x, str) and re.fullmatch(r"-?\d+", x.strip()):
                out.append(int(x.strip()))
                continue
            return None
        return out
    return None


def extract_prediction_list(parsed: Any) -> Optional[List[int]]:
    if isinstance(parsed, dict):
        for key in ("little_penguin", "小企鹅"):
            if key in parsed:
                return coerce_number_list(parsed[key])
        # Some models might return a single key dict: {"...":[...]}
        if len(parsed) == 1:
            only_value = next(iter(parsed.values()))
            return coerce_number_list(only_value)
        return None
    return coerce_number_list(parsed)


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


def approx_token_count(text: str) -> int:
    # Very rough estimate to help with budget planning; real tokenization depends on model.
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class ApiConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: int


class RateLimiter:
    def __init__(self, *, min_interval_s: float = 0.0, max_qps: Optional[float] = None) -> None:
        interval_from_qps = 0.0
        if max_qps is not None and max_qps > 0:
            interval_from_qps = 1.0 / float(max_qps)
        self._min_interval = max(float(min_interval_s), interval_from_qps)
        self._lock = threading.Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_time:
                    self._next_time = now + self._min_interval
                    return
                sleep_for = self._next_time - now
            time.sleep(min(0.2, max(0.0, sleep_for)))


def post_chat_completions(
    cfg: ApiConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    response_format: Optional[str],
) -> Dict[str, Any]:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_output_tokens),
    }
    if response_format:
        # OpenAI-style response_format; not supported by all providers.
        payload["response_format"] = {"type": response_format}

    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_s)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:4000]}")
    return resp.json()


def extract_content(api_response: Dict[str, Any]) -> str:
    # OpenAI chat.completions
    choices = api_response.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and "content" in msg:
            return msg["content"] or ""
        if "text" in choices[0]:
            return choices[0]["text"] or ""
    return ""


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_existing_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys: set[str] = set()
    for row in iter_jsonl(path):
        if not isinstance(row, dict):
            continue
        k = row.get("request_key")
        if isinstance(k, str) and k:
            keys.add(k)
    return keys


def load_cached_success_keys(path: Path) -> set[str]:
    """
    Returns request_keys for rows that are considered successful (i.e., no 'error' field).
    This enables retrying failures without re-paying for already completed calls.
    """
    if not path.exists():
        return set()
    keys: set[str] = set()
    for row in iter_jsonl(path):
        if not isinstance(row, dict):
            continue
        if "error" in row:
            continue
        k = row.get("request_key")
        if isinstance(k, str) and k:
            keys.add(k)
    return keys


@dataclass(frozen=True)
class WorkItem:
    index: int
    context_size: Optional[int]
    question: str
    reference_list: List[int]
    request_key: str


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run Counting-Stars eval via an OpenAI-compatible API.")
    p.add_argument("--input", required=True, type=Path, help="Input JSONL (e.g., test_data/*.jsonl)")
    p.add_argument("--output-dir", required=True, type=Path, help="Where to write results")
    p.add_argument("--model", required=True, help="Model name on your provider")
    p.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL, default: $OPENAI_BASE_URL or https://api.openai.com/v1",
    )
    p.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Env var name containing API key (default: OPENAI_API_KEY)",
    )
    p.add_argument("--timeout-s", type=int, default=90)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-output-tokens", type=int, default=256)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent in-flight requests")
    p.add_argument("--sleep-s", type=float, default=0.0, help="Minimum seconds between request starts (global)")
    p.add_argument("--max-qps", type=float, default=None, help="Global QPS limit (optional)")
    p.add_argument("--max-samples", type=int, default=2, help="Hard cap on number of requests")
    p.add_argument("--max-context-size", type=int, default=6400, help="Only evaluate items with context_size <= this")
    p.add_argument(
        "--max-prompt-tokens-approx",
        type=int,
        default=None,
        help="Skip items whose approx prompt tokens exceed this (rough char/4 heuristic).",
    )
    p.add_argument("--token-budget", type=int, default=50_000, help="Stop if sum(usage.total_tokens) exceeds this")
    p.add_argument("--dry-run", action="store_true", help="No API calls; just show what would run")
    p.add_argument(
        "--rerun-errors",
        action="store_true",
        help="Retry only previously failed requests (rows with 'error') in the same output-dir.",
    )
    p.add_argument(
        "--response-format",
        choices=["json_object"],
        default=None,
        help="If set, sends OpenAI response_format to enforce JSON (provider must support it).",
    )

    args = p.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise SystemExit(f"Missing API key env var: {args.api_key_env}")

    safe_mkdir(args.output_dir)
    responses_path = args.output_dir / "responses.jsonl"
    summary_path = args.output_dir / "summary.json"

    existing_keys = load_cached_success_keys(responses_path) if args.rerun_errors else load_existing_keys(responses_path)

    system_prompt = (
        "You are a strict JSON generator. "
        "Return only valid JSON and nothing else. "
        "No markdown, no code fences, no explanations."
    )

    limiter = RateLimiter(min_interval_s=args.sleep_s, max_qps=args.max_qps)

    work: List[WorkItem] = []
    for i, row in enumerate(iter_jsonl(args.input)):
        if not isinstance(row, dict):
            continue
        context_size_val = row.get("context_size")
        if isinstance(context_size_val, int) and context_size_val > args.max_context_size:
            continue

        question = row.get("question")
        ref = row.get("reference_counting_results")
        if not isinstance(question, str) or not isinstance(ref, list):
            continue
        if args.max_prompt_tokens_approx is not None and approx_token_count(question) > args.max_prompt_tokens_approx:
            continue

        ref_list = coerce_number_list(ref)
        if ref_list is None:
            continue

        request_key = stable_request_key(args.model, system_prompt, question)
        if request_key in existing_keys:
            continue
        existing_keys.add(request_key)

        work.append(
            WorkItem(
                index=i,
                context_size=context_size_val if isinstance(context_size_val, int) else None,
                question=question,
                reference_list=ref_list,
                request_key=request_key,
            )
        )
        if len(work) >= max(0, args.max_samples):
            break

    if args.dry_run:
        est = sum(approx_token_count(w.question) for w in work)
        print(f"Selected {len(work)} items from {args.input}")
        print(f"Approx prompt tokens (rough): {est}")
        print("No API calls because --dry-run was set.")
        return 0

    cfg = ApiConfig(base_url=args.base_url, api_key=api_key, model=args.model, timeout_s=args.timeout_s)

    total_tokens_used = 0
    args.concurrency = max(1, int(args.concurrency))

    def process_one(item: WorkItem) -> Tuple[Dict[str, Any], int]:
        limiter.wait()
        try:
            api_response = post_chat_completions(
                cfg,
                system_prompt=system_prompt,
                user_prompt=item.question,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                response_format=args.response_format,
            )
            content = extract_content(api_response)
        except Exception as e:
            return (
                {
                    "request_key": item.request_key,
                    "index": item.index,
                    "context_size": item.context_size,
                    "error": str(e),
                },
                0,
            )

        usage = api_response.get("usage") if isinstance(api_response, dict) else None
        used = 0
        if isinstance(usage, dict):
            total = usage.get("total_tokens")
            if isinstance(total, int):
                used = total

        parsed, parse_note = try_parse_json(content)
        pred_list = extract_prediction_list(parsed) if parsed is not None else None

        if pred_list is not None:
            metrics: Dict[str, Any] = {
                "exact_match": pred_list == item.reference_list,
                "item_accuracy": item_accuracy(pred_list, item.reference_list),
                "multiset_recall": multiset_recall(pred_list, item.reference_list),
                "pred_len": len(pred_list),
                "ref_len": len(item.reference_list),
            }
        else:
            metrics = {"exact_match": False, "item_accuracy": 0.0, "multiset_recall": 0.0}

        return (
            {
                "request_key": item.request_key,
                "input_file": str(args.input),
                "model": args.model,
                "base_url": args.base_url,
                "index": item.index,
                "context_size": item.context_size,
                "temperature": args.temperature,
                "max_output_tokens": args.max_output_tokens,
                "response_text": content,
                "parse_note": parse_note,
                "parsed_json": parsed,
                "predicted_list": pred_list,
                "reference_list": item.reference_list,
                "metrics": metrics,
                "usage": usage,
            },
            used,
        )

    if args.concurrency == 1:
        for item in work:
            result, used = process_one(item)
            append_jsonl(responses_path, result)
            total_tokens_used += used
            if total_tokens_used >= args.token_budget:
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            pending: List[concurrent.futures.Future[Tuple[Dict[str, Any], int]]] = []
            it = iter(work)

            def submit_next() -> bool:
                try:
                    item = next(it)
                except StopIteration:
                    return False
                pending.append(ex.submit(process_one, item))
                return True

            for _ in range(min(args.concurrency, len(work))):
                submit_next()

            while pending:
                done, not_done = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                pending = list(not_done)
                for fut in done:
                    result, used = fut.result()
                    append_jsonl(responses_path, result)
                    total_tokens_used += used
                if total_tokens_used >= args.token_budget:
                    break
                while len(pending) < args.concurrency and submit_next():
                    pass

    # Build summary from all responses on disk (so reruns update summary).
    all_rows = list(iter_jsonl(responses_path))
    valid = [r for r in all_rows if isinstance(r, dict) and isinstance(r.get("metrics"), dict)]
    exact = sum(1 for r in valid if r["metrics"].get("exact_match") is True)
    avg_item = (
        sum(float(r["metrics"].get("item_accuracy", 0.0)) for r in valid) / len(valid) if valid else 0.0
    )
    avg_recall = (
        sum(float(r["metrics"].get("multiset_recall", 0.0)) for r in valid) / len(valid) if valid else 0.0
    )

    summary = {
        "input_file": str(args.input),
        "model": args.model,
        "evaluated": len(valid),
        "exact_match_count": exact,
        "exact_match_rate": exact / len(valid) if valid else 0.0,
        "avg_item_accuracy": avg_item,
        "avg_multiset_recall": avg_recall,
        "token_budget": args.token_budget,
        "total_tokens_used_observed": total_tokens_used,
        "notes": {
            "defaults_are_quota_safe": {
                "max_samples": args.max_samples,
                "max_context_size": args.max_context_size,
                "max_output_tokens": args.max_output_tokens,
            }
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {responses_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
