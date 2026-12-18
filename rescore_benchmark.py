#!/usr/bin/env python3
"""
Re-score benchmark results with a different judge.
Loads existing JSON results and re-scores each response with a new judge model.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
from typing import Dict, List, Any

# Load .env file if it exists
if os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip()

# OpenRouter API constants
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
DEFAULT_JUDGE_MODEL = "openai/gpt-5.1"


def call_openrouter(model: str, messages: List[Dict], max_tokens: int) -> tuple:
    """Call the OpenRouter chat completions API."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }

    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
            response_data = json.loads(body)
        return response_data, 0
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        return None, f"API error {e.code}: {error_body}"
    except Exception as e:
        return None, f"Request failed: {e}"


def get_general_rubric() -> str:
    """Return the general scoring rubric for all categories."""
    return """
SCORING RUBRIC (0-10 scale):
10: Perfect — complete, accurate, no errors
9: Excellent — minor formatting/stylistic issues only
8: Very Good — correct core content, minor omissions
7: Good — mostly correct, clear minor errors/omissions
6: Fair — correct main points, significant omissions/errors
5: Mixed — equal parts correct/incorrect
4: Poor — some correct content but mostly wrong
3: Very Poor — minimal correct content
2: Bad — barely relevant
1: Terrible — wrong but on-topic
0: Completely wrong/off-topic/hallucinated
"""


def get_category_rubric(category: str) -> str:
    """Return category-specific scoring guidance."""
    category_rubrics = {
        "OCR / Text Extraction": """
CATEGORY-SPECIFIC: OCR / Text Extraction
9-10: Verbatim match (case-insensitive, whitespace-flexible)
7-8: Minor formatting differences (extra/missing punctuation, line breaks)
5-6: Substantial content extracted but missing key parts
3-4: Major omissions or significant extra content
0-2: Hallucinations or mostly incorrect
""",

        "Numeric State Reading": """
CATEGORY-SPECIFIC: Numeric State Reading
9-10: All metrics correct with exact values
7-8: Most metrics correct, minor rounding/formatting differences
5-6: Some metrics correct, others missing/wrong
3-4: Mostly incorrect metrics
0-2: Wrong or hallucinated values
""",

        "Scene / Activity Summary": """
CATEGORY-SPECIFIC: Scene / Activity Summary
9-10: Accurate, concise, captures key activity
7-8: Accurate but overly verbose or missing minor context
5-6: Partially accurate, misses main activity
3-4: Incorrect or irrelevant summary
0-2: Wrong activity or off-topic
""",

        "Concise delta summary for display": """
CATEGORY-SPECIFIC: Concise delta summary for display
9-10: Correct, ONE short sentence as requested
7-8: Correct but overly verbose (2-3 sentences)
5-6: Correct but unacceptably verbose (4+ sentences)
3-4: Partially correct, any length
0-2: Wrong or irrelevant
VERBOSITY PENALTY: If answer is correct but exceeds "one short sentence",
subtract 2-3 points from the accuracy score.
""",

        "No-Change / Near-duplicate frames": """
CATEGORY-SPECIFIC: No-Change / Near-duplicate frames
10: Correctly answers "no" or "no meaningful change" only
7-8: Correct but adds unnecessary explanation/description
5-6: Correct but overly verbose (describes scene in detail)
3-4: Partially correct
0-2: Wrong (reports changes when there are none)
VERBOSITY PENALTY: For "no change" answers, respond briefly. Overly verbose
"no change" answers (describing the scene, explaining why) should be scored
7-8/10 instead of 10/10.
""",
    }
    return category_rubrics.get(category, "")


def judge_response(question: str, grounded_answer: str, model_response: str,
                   category: str, judge_model: str) -> tuple:
    """Use an LLM judge to score the model's response on a scale of 0-10."""
    general_rubric = get_general_rubric()
    category_rubric = get_category_rubric(category)

    judge_prompt = (
        f"You are an expert judge scoring a Vision-Language Model's response.\n\n"
        f"{general_rubric}\n"
        f"{category_rubric}\n"
        f"QUESTION:\n\"{question}\"\n\n"
        f"EXPECTED ANSWER:\n\"{grounded_answer}\"\n\n"
        f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
        f"Based on the rubric above, rate the model's response on a scale of 0 to 10. "
        f"Consider accuracy, completeness, and for applicable categories, conciseness.\n\n"
        f"Reply with only a single number (0-10)."
    )

    messages = [{"role": "user", "content": judge_prompt}]

    try:
        response_data, error = call_openrouter(judge_model, messages, max_tokens=512)
        if error:
            return None, error

        choices = response_data.get("choices", [])
        if choices:
            msg = choices[0].get("message", {})
            text = (msg.get("content") or "").strip()
            if not text:
                reasoning = (msg.get("reasoning") or "").strip()
                if reasoning:
                    text = reasoning
            num_match = re.search(r'\b(10|\d)\b', text)
            if num_match:
                return int(num_match.group()), None
        return None, "No score found in response"
    except Exception as e:
        return None, f"Judge API call failed: {e}"


def judge_change_detection(question: str, grounded_answer: str, model_response: str,
                          is_trivial: bool, category: str, judge_model: str) -> tuple:
    """Judge a change-detection response with partial credit and rubrics."""
    general_rubric = get_general_rubric()

    change_rubric = """
CATEGORY-SPECIFIC: Change Detection
9-10: All expected changes identified, no false positives, appropriately concise
7-8: Most changes caught, minor misses or extra details
5-6: Some changes caught, significant misses
3-4: Few changes caught, or false positives
0-2: Wrong changes or misses critical deltas

VERBOSITY PENALTY: For "no meaningful changes" answers, respond briefly.
Overly verbose answers (describing the scene, explaining why there's no change)
should be scored 7-8/10 instead of 10/10.
"""

    if is_trivial:
        # Negative case: correct answer is "no meaningful change"
        judge_prompt = (
            f"You are an expert judge scoring a Vision-Language Model's change detection.\n\n"
            f"{general_rubric}\n"
            f"{change_rubric}\n"
            f"QUESTION:\n\"{question}\"\n\n"
            f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
            f"The CORRECT ANSWER is that NOTHING meaningfully changed.\n"
            f"(Trivial changes like caret blinks or clock ticks should be ignored.)\n\n"
            f"Rate the model's response on a scale of 0 to 10:\n"
            f"10 = correctly says no meaningful change, appropriately concise\n"
            f"7-8 = correctly says no meaningful change but overly verbose\n"
            f"0 = incorrectly reports a change\n\n"
            f"Reply with only a single number."
        )
    else:
        # Positive case: model should describe the change(s) in the grounded answer
        judge_prompt = (
            f"You are an expert judge scoring a Vision-Language Model's change detection.\n\n"
            f"{general_rubric}\n"
            f"{change_rubric}\n"
            f"QUESTION:\n\"{question}\"\n\n"
            f"EXPECTED ANSWER:\n\"{grounded_answer}\"\n\n"
            f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
            f"Rate how completely and accurately the model identified the change(s) in the expected answer:\n"
            f"10 = all expected changes covered, no false positives\n"
            f"7-8 = most changes covered, minor misses or extra details\n"
            f"5-6 = some changes covered, significant misses\n"
            f"0 = no changes covered or hallucinates extra changes\n\n"
            f"Reply with only a single number."
        )

    messages = [{"role": "user", "content": judge_prompt}]

    try:
        response_data, error = call_openrouter(judge_model, messages, max_tokens=512)
        if error:
            return None, error

        choices = response_data.get("choices", [])
        if choices:
            msg = choices[0].get("message", {})
            text = (msg.get("content") or "").strip()
            if not text:
                reasoning = (msg.get("reasoning") or "").strip()
                if reasoning:
                    text = reasoning
            num_match = re.search(r'\b(10|\d)\b', text)
            if num_match:
                return int(num_match.group()), None
        return None, "No score found in response"
    except Exception as e:
        return None, f"Judge API call failed: {e}"


def rescore_results(input_json: str, judge_model: str, test_cases_file: str = "full_test.json") -> List[Dict]:
    """Re-score all results in the JSON file with the new judge.

    Question, grounded answer and trivial flag come from the current test file
    when it has the case, so edits to it take effect.
    """
    print(f"Loading results from {input_json}...")
    with open(input_json) as f:
        summaries = json.load(f)
    test_cases = {}
    if os.path.exists(test_cases_file):
        with open(test_cases_file) as f:
            test_data = json.load(f)
        test_list = test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data
        test_cases = {c.get("id"): c for c in test_list}

    total_cases = sum(s.get("scored_cases", 0) for s in summaries)
    current_case = 0

    print(f"\nRe-scoring with {judge_model}...")
    print(f"Total cases to re-score: {total_cases}\n")

    for summary in summaries:
        model_name = summary.get("model", "unknown")
        print(f"\n{'='*70}")
        print(f"Re-scoring: {model_name}")
        print(f"{'='*70}")

        for result in summary.get("results", []):
            case_id = result.get("id", "unknown")
            part = result.get("part", 1)
            case_def = test_cases.get(case_id, {})
            question = case_def.get("question", result.get("question", ""))
            grounded = case_def.get("grounded_answer", result.get("grounded_answer", ""))
            model_response = result.get("model_response", "")
            category = case_def.get("category", result.get("category", ""))
            is_trivial = case_def.get("trivial", result.get("is_trivial", False))
            result["grounded_answer"] = grounded  # report shows what was judged against

            current_case += 1
            print(f"\n  [{case_id}] Part {part} | {category} ({current_case}/{total_cases})")

            # Dispatch judge scoring
            if part == 2:
                # Change detection case
                print(f"  🤖 Asking new judge ({judge_model}) for change detection...")
                if is_trivial:
                    print(f"  (Trivial/no-change case)")

                new_score, error = judge_change_detection(
                    question, grounded, model_response, is_trivial, category, judge_model
                )
            else:
                # Single-image case
                if grounded.strip():
                    print(f"  🤖 Asking new judge ({judge_model})...")
                    new_score, error = judge_response(
                        question, grounded, model_response, category, judge_model
                    )
                else:
                    new_score = None

            if error:
                print(f"  ❌ Judge error: {error}")
                new_score = None

            if new_score is not None:
                old_score = result.get("accuracy_score")
                status = "✅" if new_score >= 7 else "⚠️" if new_score >= 4 else "❌"
                print(f"  {status} New score: {new_score}/10 (was {old_score}/10)")
            else:
                print(f"  📝 No score assigned")

            # Update the score in the result
            result["accuracy_score"] = new_score
            result["old_accuracy_score"] = result.get("accuracy_score")  # Keep old for reference

            # Small delay to avoid rate limiting
            time.sleep(0.1)

        # Recalculate summary stats
        scored_results = [r for r in summary.get("results", []) if r.get("accuracy_score") is not None]
        total_scored = len(scored_results)
        if total_scored > 0:
            avg_score = sum(r["accuracy_score"] for r in scored_results) / total_scored
            summary["avg_judge_score"] = round(avg_score, 1)
            summary["scored_cases"] = total_scored

    print(f"\n{'='*70}")
    print("Re-scoring complete!")
    print(f"{'='*70}")

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Re-score benchmark results with a different judge")
    parser.add_argument("input_json", help="Input JSON file with existing benchmark results")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                       help=f"Judge model to use (default: {DEFAULT_JUDGE_MODEL})")
    parser.add_argument("--test-cases", default="full_test.json",
                        help="Test file to take grounded answers from (default: full_test.json)")
    parser.add_argument("--output-json", help="Output JSON file (default: auto-generated)")
    parser.add_argument("--output-html", help="Output HTML file (default: auto-generated)")
    args = parser.parse_args()

    global API_KEY
    if not API_KEY:
        print("ERROR: OPENROUTER_API_KEY not found in environment")
        sys.exit(1)

    # Re-score the results
    summaries = rescore_results(args.input_json, args.judge_model, args.test_cases)

    # Generate output filenames
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    judge_label = args.judge_model.replace("/", "_").replace(":", "_")

    if args.output_json:
        output_json = args.output_json
    else:
        base = os.path.splitext(os.path.basename(args.input_json))[0]
        output_json = f"output/{base}_rescored_{judge_label}_{timestamp}.json"

    if args.output_html:
        output_html = args.output_html
    else:
        base = os.path.splitext(os.path.basename(args.input_json))[0]
        output_html = f"output/{base}_rescored_{judge_label}_{timestamp}.html"

    # Save re-scored results
    os.makedirs("output", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nRe-scored results saved to: {output_json}")

    # Generate HTML report
    generate_html_report(summaries, output_html, judge_model=args.judge_model)
    print(f"HTML report saved to: {output_html}")

    print("\n" + "="*70)
    print("Re-scoring complete!")
    print("="*70)


if __name__ == "__main__":
    main()

def encode_image_to_base64(image_path):
    """Read an image file and return a base64 data URI."""
    import base64
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(ext, "image/png")
    return f"data:{mime_type};base64,{encoded}"


def generate_html_report(summaries, output_path, judge_model="unknown", skipped_models=None):
    """Generate an HTML report from benchmark results."""
    import html
    
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    # Group summaries by provider
    grouped = {}
    for s in summaries:
        grouped.setdefault(s.get("provider") or "Other", []).append(s)
    show_provider_headers = len(grouped) > 1

    # Build model comparison rows
    comparison_rows = ""
    for provider, group in grouped.items():
        if show_provider_headers:
            comparison_rows += f"""
        <tr class="provider-row">
          <td colspan="7">{html.escape(provider)}</td>
        </tr>"""
        for s in group:
            avg_judge = s.get("avg_judge_score")
            if avg_judge is not None:
                if avg_judge >= 7:
                    score_badge = f'<span style="color:#16a34a;font-weight:bold;">{avg_judge:.1f}/10</span>'
                elif avg_judge >= 4:
                    score_badge = f'<span style="color:#d97706;font-weight:bold;">{avg_judge:.1f}/10</span>'
                else:
                    score_badge = f'<span style="color:#dc2626;font-weight:bold;">{avg_judge:.1f}/10</span>'
            else:
                score_badge = '<span style="color:#999;">N/A</span>'

            comparison_rows += f"""
        <tr>
          <td>{html.escape(s['model'])}</td>
          <td>{s['avg_tokens_per_second']:.1f}</td>
          <td>{s['avg_per_case_s']:.2f}s</td>
          <td>{score_badge}</td>
          <td>{s.get('avg_peak_memory_gb', 0):.2f} GB</td>
          <td>{s['total_input_tokens']}</td>
          <td>{s['total_output_tokens']}</td>
        </tr>"""

    # Build per-test-case sections
    max_cases = max((len(s.get("results", [])) for s in summaries), default=0)
    test_case_sections = ""
    for case_idx in range(max_cases):
        # Get shared test case info from the first model that has this case
        case_info = None
        for s in summaries:
            results = s.get("results", [])
            if case_idx < len(results):
                case_info = results[case_idx]
                break

        if not case_info:
            continue

        question = case_info.get("question", "")
        grounded = case_info.get("grounded_answer", "")
        images = case_info.get("images", [case_info.get("image", "")])
        category = case_info.get("category", "")
        is_trivial = case_info.get("is_trivial", False)
        case_id = case_info.get("id", f"case-{case_idx+1}")

        # Embed image(s)
        image_html = ""
        for img_path in images:
            if img_path and os.path.exists(img_path):
                img_b64 = encode_image_to_base64(img_path)
                if len(images) > 1:
                    # Two-image case: show side-by-side with labels
                    idx = images.index(img_path)
                    label = "Before:" if idx == 0 else "After:"
                    image_html += f'<div style="display:inline-block;margin-right:0.5rem;"><strong>{label}:</strong><br><img src="{img_b64}" alt="{html.escape(img_path)}" style="max-height:280px;border-radius:8px;border:1px solid #e2e8f0;" />'
                    if idx == 0 and len(images) > 1:
                        image_html += f'<br>'
                    image_html += '</div>'
                else:
                    image_html = f'<img src="{img_b64}" alt="{html.escape(img_path)}" style="max-height:300px;border-radius:8px;border:1px solid #e2e8f0;" />'
                break

        # Build comparison rows: one row per model
        comparison_rows_html = ""
        for s in summaries:
            results = s.get("results", [])
            if case_idx >= len(results):
                continue
            r = results[case_idx]

            score = r.get("accuracy_score")
            if score is not None:
                if score >= 7:
                    score_cell = f'<td style="color:#16a34a;font-weight:bold;">{score}/10</td>'
                elif score >= 4:
                    score_cell = f'<td style="color:#d97706;font-weight:bold;">{score}/10</td>'
                else:
                    score_cell = f'<td style="color:#dc2626;font-weight:bold;">{score}/10</td>'
            else:
                score_cell = '<td style="color:#999;">N/A</td>'

            response_escaped = html.escape(r.get("model_response", ""))
            time_sec = r.get('time_seconds') or 0
            tps = r.get('tokens_per_second') or 0
            mem_gb = r.get('peak_memory_gb') or 0
            comparison_rows_html += f"""
            <tr>
              <td>{html.escape(s['model'])}</td>
              <td style="max-width:600px;">{response_escaped}</td>
              {score_cell}
              <td>{time_sec:.2f}s</td>
              <td>{tps:.1f}</td>
              <td>{mem_gb:.2f} GB</td>
            </tr>"""

        category_badge = f'<span style="background:#e0e7ff;color:#3730a3;padding:0.2rem 0.6rem;border-radius:9999px;font-size:0.8rem;font-weight:600;">{html.escape(category)}</span>' if category else ''
        trivial_badge = ' <span style="background:#fef3c7;color:#92400e;padding:0.1rem 0.3rem;border-radius:9999px;font-size:0.75rem;margin-left:0.5rem;">trivial</span>' if is_trivial else ''
        test_case_sections += f"""
    <div class="test-case-section">
      <h2>Test Case {html.escape(case_id)} {category_badge}{trivial_badge}</h2>
      <div class="case-info">
        {image_html}
        <div class="case-details">
          <p><strong>Question:</strong> {html.escape(question)}</p>
          <p><strong>Expected Answer:</strong> {html.escape(grounded)}</p>
        </div>
      </div>
      <table>
        <thead>
          <tr><th>Model</th><th>Response</th><th>Score</th><th>Time</th><th>TPS</th><th>Peak Mem</th></tr>
        </thead>
        <tbody>{comparison_rows_html}
        </tbody>
      </table>
    </div>"""

    # Skipped models section
    skipped_section = ""
    if skipped_models:
        skipped_rows = ""
        for name, provider, reason in skipped_models:
            skipped_rows += f"""
        <tr>
          <td>{html.escape(name)}</td>
          <td>{html.escape(provider or "")}</td>
          <td>{html.escape(reason or "Unsupported at the test-case resolution")}</td>
        </tr>"""
        skipped_section = f"""
    <div class="comparison skipped">
      <h2>⚠️ Skipped — resolution unsupported ({len(skipped_models)})</h2>
      <p style="color:#64748b;font-size:0.9rem;margin-bottom:1rem;">These models were not run because their family cannot handle the test-case image resolution (max 1920×1200). See <code>progress.md</code> for the full per-family limits.</p>
      <table>
        <thead>
          <tr><th>Model</th><th>Provider</th><th>Reason</th></tr>
        </thead>
        <tbody>{skipped_rows}
        </tbody>
      </table>
    </div>"""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Local VLM Benchmark Results (Synthetic) - Re-scored - {timestamp}</title>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f8fafc; color: #1e293b; padding: 2rem; }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    h1 {{ font-size: 1.8rem; margin-bottom: 0.5rem; color: #0f172a; }}
    .timestamp {{ color: #64748b; margin-bottom: 2rem; font-size: 0.95rem; }}
    .comparison {{ background: white; border-radius: 12px; padding: 1.5rem; margin-bottom: 2rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .comparison h2 {{ font-size: 1.2rem; margin-bottom: 1rem; color: #334155; }}
    .skipped {{ border-left: 4px solid #f59e0b; }}
    .skipped h2 {{ color: #b45309; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th {{ background: #f1f5f9; padding: 0.75rem 1rem; text-align: left; font-weight: 600; color: #475569; border-bottom: 2px solid #e2e8f0; }}
    td {{ padding: 0.65rem 1rem; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
    tr:hover {{ background: #f8fafc; }}
    .provider-row td {{ background: #eef2ff; color: #3730a3; font-weight: 700; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 2px solid #c7d2fe; }}
    .provider-row:hover td {{ background: #eef2ff; }}
    .test-case-section {{ background: white; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .test-case-section h2 {{ font-size: 1.2rem; margin-bottom: 1rem; color: #334155; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.5rem; }}
    .case-info {{ display: flex; gap: 1.5rem; margin-bottom: 1.5rem; align-items: flex-start; flex-wrap: wrap; }}
    .case-details {{ flex: 1; min-width: 300px; }}
    .case-details p {{ margin-bottom: 0.5rem; line-height: 1.5; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>🖥️ Local VLM Benchmark Results (Synthetic) - Re-scored</h1>
    <p class="timestamp">Generated: {timestamp} | Models: {len(summaries)} | Judge: {html.escape(judge_model)}</p>

    <div class="comparison">
      <h2>Model Comparison</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Avg TPS</th><th>Avg/Case</th><th>Avg Score</th><th>Avg Peak Mem</th><th>Tokens In</th><th>Tokens Out</th></tr>
        </thead>
        <tbody>{comparison_rows}
        </tbody>
      </table>
    </div>
    {skipped_section}
    {test_case_sections}
  </div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
