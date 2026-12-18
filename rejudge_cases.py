#!/usr/bin/env python3
"""
Efficient re-judging script - only re-scores existing responses with new grounded answers.
No model inference needed - just API calls to the judge.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error

# Load .env file if it exists
if os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip()

# OpenRouter API
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
JUDGE_MODEL = "openai/gpt-5.4-mini"


def call_openrouter(model, messages, max_tokens):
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


def get_general_rubric():
    """Return the general scoring rubric."""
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


def judge_ocr_response(question, grounded_answer, model_response, category, judge_model=None):
    """Judge an OCR/text extraction response - compare extracted text to expected text."""
    general_rubric = get_general_rubric()

    judge_prompt = (
        f"You are an expert judge scoring a Vision-Language Model's OCR/text extraction response.\n\n"
        f"{general_rubric}\n"
        f"QUESTION:\n\"{question}\"\n\n"
        f"EXPECTED TEXT (grounded answer):\n\"{grounded_answer}\"\n\n"
        f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
        f"Rate how accurately and completely the model extracted the text:\n"
        f"10: Perfect text content - all correct words/numbers, no errors\n"
        f"9: Excellent - perfect content, tiny differences (extra spaces, capitalization)\n"
        f"8: Very good - correct content, very minor omissions or additions\n"
        f"7: Good - mostly correct content, minor errors/omissions\n"
        f"6: Fair - correct main content, noticeable errors\n"
        f"5: Mixed correct/incorrect content\n"
        f"0-4: Poor to terrible extraction\n\n"
        f"CRITICAL INSTRUCTIONS:\n"
        f"- Focus on TEXT CONTENT ACCURACY - the actual words and numbers\n"
        f"- IGNORE formatting differences: line breaks, extra spaces, indentation\n"
        f"- IGNORE if text is split across more/fewer lines than expected\n"
        f"- Score based on whether all important content is present and correct\n"
        f"- Minor spacing/line break variations should NOT reduce the score\n"
        f"- The model should output only the extracted text without conversational filler\n\n"
        f"Reply with only a single number (0-10)."
    )

    messages = [{"role": "user", "content": judge_prompt}]

    try:
        response_data, error = call_openrouter(judge_model or JUDGE_MODEL, messages, max_tokens=512)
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


def judge_change_detection_benchmark(question, grounded_answer, model_response, is_trivial, category, judge_model=None):
    """Score with the same change-detection judge the benchmark uses.

    Delegates to local_benchmark_synthetic.judge_change_detection so re-judged
    results are comparable with full runs, including the no-change (trivial)
    prompt. Returns (score, error) like the other judges here.
    """
    import local_benchmark_synthetic as bench
    bench.JUDGE_MODEL = judge_model or JUDGE_MODEL
    bench.API_KEY = API_KEY
    score = bench.judge_change_detection(question, grounded_answer, model_response, is_trivial, category)
    return (score, None) if score is not None else (None, "Judge returned no score")


def rejudge_specific_cases(input_json, target_cases, output_json, judge_model=None, test_cases_file="full_test.json"):
    """Re-judge specific test cases with updated grounded answers.

    Question, grounded answer and trivial flag are taken from the current test
    file (so edits to it take effect), falling back to what the results stored.
    """
    print(f"Loading results from {input_json}...")
    with open(input_json) as f:
        summaries = json.load(f)
    with open(test_cases_file) as f:
        test_data = json.load(f)
    test_list = test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data
    test_cases = {c.get("id"): c for c in test_list}
    print(f"Grounded answers from: {test_cases_file}")

    print(f"Target test cases: {target_cases}")
    print(f"Models to re-judge: {len(summaries)}")
    print(f"Judge: {judge_model or JUDGE_MODEL}")

    total_cases = len(target_cases) * len(summaries)
    current_case = 0

    for summary in summaries:
        model_name = summary["model"]
        print(f"\n{'=' * 70}")
        print(f"Re-judging: {model_name}")
        print(f"{'=' * 70}")

        results = summary.get("results", [])

        for case_id in target_cases:
            current_case += 1
            print(f"\n  [{case_id}] Case {current_case}/{total_cases}")

            # Find the case in results
            for i, r in enumerate(results):
                if r.get("id") == case_id:
                    case_def = test_cases.get(case_id, {})
                    question = case_def.get("question", r.get("question", ""))
                    grounded = case_def.get("grounded_answer", r.get("grounded_answer", ""))
                    model_response = r.get("model_response", "")
                    category = case_def.get("category", r.get("category", ""))
                    is_trivial = case_def.get("trivial", r.get("is_trivial", False))
                    results[i]["grounded_answer"] = grounded  # report shows what was judged against

                    if not model_response or "ERROR" in model_response or model_response == "N/A":
                        print(f"  ⏭️  Skipping (no valid response to re-judge)")
                        continue

                    print(f"  Response: {model_response[:80]}...")

                    # Detect task type and use appropriate judge function
                    case_id = r.get("id", "")
                    is_change_detection = case_id.startswith("C")  # Part 2: Change detection
                    is_ocr_task = case_id.startswith("S")  # Part 1: OCR/Scene summary

                    if is_ocr_task:
                        # Use OCR-specific judge for Part 1 tasks
                        print(f"  🤖 Re-judging with OCR judge...")
                        new_score, error = judge_ocr_response(
                            question, grounded, model_response, category, judge_model=judge_model or JUDGE_MODEL
                        )
                    else:
                        # Use change detection judge for Part 2 tasks
                        print(f"  🤖 Re-judging with benchmark change-detection judge...")
                        new_score, error = judge_change_detection_benchmark(
                            question, grounded, model_response, is_trivial, category, judge_model=judge_model or JUDGE_MODEL
                        )

                    if error:
                        print(f"  ❌ Judge error: {error}")
                        continue

                    old_score = r.get("accuracy_score")
                    if new_score is not None:
                        status = "✅" if new_score >= 7 else "⚠️" if new_score >= 4 else "❌"
                        diff = ""
                        if old_score is not None:
                            diff = f" (was {old_score}/10)"
                            if new_score > old_score:
                                diff = diff.replace(")", f") → +{new_score - old_score}/10 ⬆️")
                            elif new_score < old_score:
                                diff = diff.replace(")", f") → {new_score - old_score}/10 ⬇️")
                        print(f"  {status} New score: {new_score}/10{diff}")
                    else:
                        print(f"  📝 No score assigned")

                    # Update the score in the results
                    results[i]["accuracy_score"] = new_score
                    break

    # Recalculate summary stats
    for summary in summaries:
        results = summary.get("results", [])
        scored_results = [r for r in results if r["accuracy_score"] is not None]
        total_scored = len(scored_results)
        if total_scored > 0:
            avg_score = sum(r["accuracy_score"] for r in scored_results) / total_scored
            summary["avg_judge_score"] = round(avg_score, 1)
            summary["scored_cases"] = total_scored

    print(f"\n{'=' * 70}")
    print("Re-judging complete!")
    print(f"{'=' * 70}")

    # Save updated results
    os.makedirs("output", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"Updated results saved to: {output_json}")

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Re-judge specific test cases with updated grounded answers")
    parser.add_argument("input_json", help="Input JSON file with existing benchmark results")
    parser.add_argument("--cases", nargs="+", default=["C4-01", "C4-02"],
                       help="Test case IDs to re-judge (default: C4-01 C4-02)")
    parser.add_argument("--output", help="Output JSON file (default: auto-generated)")
    parser.add_argument("--judge-model", default="openai/gpt-5.4-mini",
                       help="Judge model to use via OpenRouter (default: openai/gpt-5.4-mini)")
    parser.add_argument("--test-cases", default="full_test.json",
                       help="Test file to take grounded answers from (default: full_test.json)")
    args = parser.parse_args()

    if not API_KEY:
        print("ERROR: OPENROUTER_API_KEY not found in environment")
        sys.exit(1)

    # Update global judge model
    global JUDGE_MODEL
    JUDGE_MODEL = args.judge_model

    # Generate output filename
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_json = args.output
    else:
        base = os.path.splitext(os.path.basename(args.input_json))[0]
        output_json = f"output/{base}_updated_{timestamp}.json"

    # Re-judge the specific cases
    summaries = rejudge_specific_cases(args.input_json, args.cases, output_json, judge_model=args.judge_model,
                                       test_cases_file=args.test_cases)

    print(f"\nNext: Generate updated HTML report")
    print(f"Run: python3.11 generate_updated_html.py {output_json}")


if __name__ == "__main__":
    main()