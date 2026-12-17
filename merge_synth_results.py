#!/usr/bin/env python3
"""
Merge new synthetic-benchmark results into an existing report.

Takes a base results JSON (e.g. the full 24-model run) plus one or more JSONs
from later single-model runs of local_benchmark_synthetic.py, and writes a new
combined JSON + HTML. The base files are never modified.

If a model appears in more than one input, the LAST one wins (so re-running a
model replaces its old row instead of duplicating it).

Usage:
    python3.11 merge_synth_results.py BASE.json NEW1.json [NEW2.json ...] \
        [--provider Qwen] [--judge-model openai/gpt-5.4-mini]

    --provider   overrides the provider group for models from the NEW files
                 (single-model runs guess it from the model name, falling back
                 to "Other" for families not in LOCAL_MODELS_FILES).
"""

import argparse
import json
import os
import time

from html_generator import generate_benchmark_html


def main():
    p = argparse.ArgumentParser(description="Merge synthetic benchmark results into a new report")
    p.add_argument("base_json", help="Existing results JSON to add to")
    p.add_argument("new_jsons", nargs="+", help="New results JSON(s) to merge in")
    p.add_argument("--provider", help="Provider group for models from the new file(s)")
    p.add_argument("--judge-model", default="openai/gpt-5.4-mini",
                   help="Judge shown in the report (default: openai/gpt-5.4-mini, same as the base run)")
    p.add_argument("--output", help="Output path without extension (default: <base>_updated_<timestamp>)")
    args = p.parse_args()

    with open(args.base_json) as f:
        merged = {s["model"]: s for s in json.load(f)}
    base_count = len(merged)

    for path in args.new_jsons:
        with open(path) as f:
            new = json.load(f)
        for s in new:
            if args.provider:
                s["provider"] = args.provider
            action = "replaced" if s["model"] in merged else "added"
            merged.pop(s["model"], None)  # re-insert so order follows provider grouping below
            merged[s["model"]] = s
            print(f"  {action}: {s['model']} ({s.get('provider', 'Other')}, "
                  f"score {s.get('avg_judge_score')}, {s.get('scored_cases')}/{s.get('total_cases')} cases)")

    # Keep provider groups together: order by first appearance of each provider.
    summaries = list(merged.values())
    order = {}
    for s in summaries:
        order.setdefault(s.get("provider") or "Other", len(order))
    summaries.sort(key=lambda s: order[s.get("provider") or "Other"])

    if args.output:
        out_base = args.output
    else:
        base = os.path.splitext(os.path.basename(args.base_json))[0]
        out_base = os.path.join("output", f"{base}_updated_{time.strftime('%Y%m%d_%H%M%S')}")

    with open(out_base + ".json", "w") as f:
        json.dump(summaries, f, indent=2)
    generate_benchmark_html(
        summaries,
        out_base + ".html",
        title_prefix="Local VLM Benchmark Results (Synthetic)",
        judge_model=args.judge_model,
    )
    print(f"\n{base_count} base + new -> {len(summaries)} models")
    print(f"JSON: {out_base}.json")
    print(f"HTML: {out_base}.html")


if __name__ == "__main__":
    main()
