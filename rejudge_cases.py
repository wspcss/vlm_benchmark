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


def get_category_rubric(category):
    """Return category-specific scoring guidance with flexible terminology."""
    if category == "UI Structural Change":
        return """
CATEGORY-SPECIFIC: UI Structural Change
For questions about UI elements appearing/disappearing/changing, accept multiple correct terminologies:
- "notification toast", "toast notification", "dialog box", "notification dialog",
- "notification box", "updates available dialog/toast" should all be considered correct.

9-10: Correctly identifies UI change, appropriately concise, uses any accepted terminology
7-8: Correctly identifies UI change but overly verbose or minor terminology issues
5-6: Partially correct or vague about the change
3-4: Incorrect change identification
0-2: Wrong or missed the change entirely
"""
    return ""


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


def judge_change_detection_flexible(question, expected_changes, model_response, is_trivial, category, judge_model=None):
    """Judge a change-detection response with flexible terminology acceptance."""
    general_rubric = get_general_rubric()
    category_rubric = get_category_rubric(category)

    changes_str = "\n".join(f"- {c}" for c in expected_changes)

    judge_prompt = (
        f"You are an expert judge scoring a Vision-Language Model's response.\n\n"
        f"{general_rubric}\n"
        f"{category_rubric}\n"
        f"QUESTION:\n\"{question}\"\n\n"
        f"EXPECTED CHANGES:\n{changes_str}\n\n"
        f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
        f"Rate how completely and accurately the model identified the expected changes.\n"
        f"IMPORTANT: Accept multiple correct terminologies - notification/toast/dialog/box are all valid.\n\n"
        f"CRITICAL INSTRUCTION:\n"
        f"  - If expected_changes list is NOT empty AND model says 'no change'/'nothing changed'/'no changes' → 0/10\n"
        f"  - The model MUST acknowledge that a change occurred\n"
        f"  - Toasts/notifications DO count as UI changes\n\n"
        f"10 = all expected changes covered, no false positives, appropriate terminology\n"
        f"7-8 = most changes covered, minor misses or verbosity\n"
        f"5-6 = some coverage, significant misses\n"
        f"0 = no changes covered OR model says 'no change' when changes occurred\n\n"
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


def rejudge_specific_cases(input_json, target_cases, output_json, judge_model=None):
    """Re-judge specific test cases with updated grounded answers."""
    print(f"Loading results from {input_json}...")
    with open(input_json) as f:
        summaries = json.load(f)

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
                    question = r.get("question", "")
                    grounded = r.get("grounded_answer", "")
                    model_response = r.get("model_response", "")
                    category = r.get("category", "")
                    is_trivial = r.get("trivial", False)
                    expected_changes = r.get("expected_changes", [])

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
                        print(f"  🤖 Re-judging with change detection judge...")
                        new_score, error = judge_change_detection_flexible(
                            question, expected_changes, model_response, is_trivial, category, judge_model=judge_model or JUDGE_MODEL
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
    summaries = rejudge_specific_cases(args.input_json, args.cases, output_json, judge_model=args.judge_model)

    print(f"\nNext: Generate updated HTML report")
    print(f"Run: python3.11 generate_updated_html.py {output_json}")


if __name__ == "__main__":
    main()