#!/usr/bin/env python3
"""
Generate updated HTML report from benchmark JSON results.
Uses the shared HTML generation module for consistency.
"""

import argparse
import json
import time
import os
from html_generator import generate_benchmark_html


def main():
    parser = argparse.ArgumentParser(description="Generate updated HTML report from benchmark results")
    parser.add_argument("input_json", help="Input JSON file with benchmark results")
    parser.add_argument("--judge-model", default="openai/gpt-5.4-mini",
                       help="Judge model used for scoring (default: openai/gpt-5.4-mini)")
    parser.add_argument("--output", help="Output HTML file (default: auto-generated)")
    parser.add_argument("--updated-cases", help="Comma-separated list of updated test cases (e.g., 'C4-01,C4-02')")
    args = parser.parse_args()

    # Load results
    with open(args.input_json) as f:
        summaries = json.load(f)

    # Generate output filename
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_html = args.output
    else:
        base = os.path.splitext(os.path.basename(args.input_json))[0]
        output_html = f"output/{base}_updated.html"

    # Generate HTML report using the shared module
    updated_cases = args.updated_cases if args.updated_cases else None
    generate_benchmark_html(
        summaries,
        output_html,
        title_prefix="VLM Benchmark Results - Updated Test Cases",
        judge_model=args.judge_model,
        updated_cases=updated_cases
    )

    print(f"\n{'=' * 70}")
    print("HTML Generation Complete!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
