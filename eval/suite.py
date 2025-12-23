#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from run_eval import approx_token_count, iter_jsonl, main as run_eval_main


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str
    models: List[str]


def load_config(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise SystemExit(
            f"Config not found: {path}\n"
            f"Copy eval/config.example.json -> eval/config.json and edit it."
        ) from e


def get_provider(cfg: Dict[str, Any], provider_name: str) -> Provider:
    providers = cfg.get("providers")
    if not isinstance(providers, dict) or provider_name not in providers:
        raise SystemExit(f"Unknown provider '{provider_name}'. Available: {sorted((providers or {}).keys())}")
    p = providers[provider_name]
    if not isinstance(p, dict):
        raise SystemExit(f"Invalid provider config for '{provider_name}'")
    base_url = p.get("base_url")
    api_key_env = p.get("api_key_env")
    models = p.get("models")
    if not isinstance(base_url, str) or not isinstance(api_key_env, str) or not isinstance(models, list):
        raise SystemExit(f"Provider '{provider_name}' must define base_url, api_key_env, models")
    models = [m for m in models if isinstance(m, str) and m]
    if not models:
        raise SystemExit(f"Provider '{provider_name}' has empty models list")
    return Provider(name=provider_name, base_url=base_url, api_key_env=api_key_env, models=models)


def get_suite(cfg: Dict[str, Any], suite_name: str) -> Dict[str, Any]:
    suites = cfg.get("suites")
    if not isinstance(suites, dict) or suite_name not in suites:
        raise SystemExit(f"Unknown suite '{suite_name}'. Available: {sorted((suites or {}).keys())}")
    suite = suites[suite_name]
    if not isinstance(suite, dict):
        raise SystemExit(f"Invalid suite config for '{suite_name}'")
    return suite


def resolve_datasets(cfg: Dict[str, Any], dataset_names: Optional[List[str]]) -> List[Tuple[str, Path]]:
    datasets = cfg.get("datasets")
    if not isinstance(datasets, dict):
        raise SystemExit("Config must contain a 'datasets' object")

    if not dataset_names:
        dataset_names = sorted(datasets.keys())

    out: List[Tuple[str, Path]] = []
    for name in dataset_names:
        if name not in datasets:
            raise SystemExit(f"Unknown dataset '{name}'. Available: {sorted(datasets.keys())}")
        p = datasets[name]
        if not isinstance(p, str):
            raise SystemExit(f"Dataset '{name}' path must be a string")
        out.append((name, Path(p)))
    return out


def select_items(path: Path, *, max_samples: int, max_context_size: int, max_prompt_tokens_approx: Optional[int]) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for row in iter_jsonl(path):
        if not isinstance(row, dict):
            continue
        cs = row.get("context_size")
        if isinstance(cs, int) and cs > max_context_size:
            continue
        q = row.get("question")
        if isinstance(q, str) and max_prompt_tokens_approx is not None and approx_token_count(q) > max_prompt_tokens_approx:
            continue
        selected.append(row)
        if len(selected) >= max_samples:
            break
    return selected


def estimate_cost(
    items: List[Dict[str, Any]],
    *,
    price_in_per_1m: float,
    price_out_per_1m: float,
    max_output_tokens: int,
) -> Dict[str, float]:
    # Input tokens: we show a range: low=len/4, high=len for CJK-heavy prompts.
    # This is only for budgeting; provider tokenization is authoritative.
    low = 0
    high = 0
    for r in items:
        q = r.get("question")
        if not isinstance(q, str):
            continue
        low += max(1, len(q) // 4)
        high += max(1, len(q))

    n = len(items)
    out_high = n * max_output_tokens
    return {
        "input_tokens_low": float(low),
        "input_tokens_high": float(high),
        "output_tokens_high": float(out_high),
        "cost_low": (low / 1_000_000.0) * price_in_per_1m + (out_high / 1_000_000.0) * price_out_per_1m,
        "cost_high": (high / 1_000_000.0) * price_in_per_1m + (out_high / 1_000_000.0) * price_out_per_1m,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Run a configured Counting-Stars suite across multiple models/datasets.")
    p.add_argument("--config", type=Path, default=Path("eval/config.json"))
    p.add_argument("--provider", required=True, help="Provider key in config.providers")
    p.add_argument("--suite", default="quick", help="Suite key in config.suites (default: quick)")
    p.add_argument("--datasets", nargs="*", help="Dataset keys in config.datasets (default: all)")
    p.add_argument("--models", nargs="*", help="Override models list (default: provider.models)")
    p.add_argument("--output-root", type=Path, default=Path("outputs"))
    p.add_argument("--estimate-only", action="store_true", help="Only estimate token/cost; no API calls")
    p.add_argument("--price-in", type=float, default=4.0, help="Price per 1M input tokens (for estimation)")
    p.add_argument("--price-out", type=float, default=16.0, help="Price per 1M output tokens (for estimation)")
    p.add_argument("--response-format", choices=["json_object"], default=None)
    p.add_argument("--rerun-errors", action="store_true", help="Retry only previously failed requests in-place.")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    provider = get_provider(cfg, args.provider)
    suite = get_suite(cfg, args.suite)
    datasets = resolve_datasets(cfg, args.datasets)
    models = args.models or provider.models

    max_samples = int(suite.get("max_samples", 2))
    max_context_size = int(suite.get("max_context_size", 6400))
    max_output_tokens = int(suite.get("max_output_tokens", 256))
    token_budget = int(suite.get("token_budget", 50_000))
    sleep_s = float(suite.get("sleep_s", 0.3))
    concurrency = int(suite.get("concurrency", 1))
    max_qps = suite.get("max_qps")
    max_qps = float(max_qps) if max_qps is not None else None
    temperature = float(suite.get("temperature", 0.0))
    max_prompt_tokens_approx = suite.get("max_prompt_tokens_approx")
    max_prompt_tokens_approx = int(max_prompt_tokens_approx) if max_prompt_tokens_approx is not None else None

    api_key = os.environ.get(provider.api_key_env, "")
    if not args.estimate_only and not api_key:
        raise SystemExit(f"Missing API key env var: {provider.api_key_env}")

    for model in models:
        for dataset_name, dataset_path in datasets:
            out_dir = args.output_root / provider.name / model / dataset_name / args.suite
            items = select_items(
                dataset_path,
                max_samples=max_samples,
                max_context_size=max_context_size,
                max_prompt_tokens_approx=max_prompt_tokens_approx,
            )
            est = estimate_cost(
                items,
                price_in_per_1m=args.price_in,
                price_out_per_1m=args.price_out,
                max_output_tokens=max_output_tokens,
            )
            print(
                f"[{provider.name}] model={model} dataset={dataset_name} suite={args.suite} "
                f"samples={len(items)} input_tokens~{int(est['input_tokens_low'])}-{int(est['input_tokens_high'])} "
                f"cost~{est['cost_low']:.2f}-{est['cost_high']:.2f}"
            )
            if args.estimate_only:
                continue

            run_args = [
                "--input",
                str(dataset_path),
                "--output-dir",
                str(out_dir),
                "--model",
                model,
                "--base-url",
                provider.base_url,
                "--api-key-env",
                provider.api_key_env,
                "--temperature",
                str(temperature),
                "--max-output-tokens",
                str(max_output_tokens),
                "--concurrency",
                str(concurrency),
                "--sleep-s",
                str(sleep_s),
                "--max-samples",
                str(max_samples),
                "--max-context-size",
                str(max_context_size),
                "--token-budget",
                str(token_budget),
            ]
            if max_prompt_tokens_approx is not None:
                run_args += ["--max-prompt-tokens-approx", str(max_prompt_tokens_approx)]
            if max_qps is not None:
                run_args += ["--max-qps", str(max_qps)]
            if args.response_format:
                run_args += ["--response-format", args.response_format]
            if args.rerun_errors:
                run_args += ["--rerun-errors"]
            run_eval_main(run_args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
