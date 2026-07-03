#!/usr/bin/env python3
"""
Targeted re-scoring script for specific test cases.
Re-runs inference for specified test cases only and updates existing benchmark results.
"""

import argparse
import gc
import json
import os
import re
import sys
import time
import base64
import urllib.request
import urllib.error

# Local inference imports
from PIL import Image
from mlx_vlm import load as mlx_load
from mlx_vlm.generate import generate as mlx_generate
from mlx_vlm.prompt_utils import apply_chat_template

# OpenRouter judge constants
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
JUDGE_MODEL = "openai/gpt-5.4-mini"

# Constants from benchmark script
MAX_TOKENS = 512
MAX_IMAGE_SIDE = 1920


def load_image(image_path, max_side=MAX_IMAGE_SIDE):
    """Open an image and downscale so its longest edge is <= max_side."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


def strip_box_markers(text):
    """Remove GLM-4.6V's final-answer box markers from a response."""
    if not text:
        return text

    box = re.search(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", text, re.DOTALL)
    if box:
        text = box.group(1)
    else:
        text = text.replace("```", "").replace("```", "")

    return text.strip()


def run_local_inference_multi(model, processor, image_paths, question, max_tokens):
    """Run multi-image inference on a local mlx_vlm model."""
    num_images = len(image_paths)
    prompt = apply_chat_template(
        processor,
        model.config,
        question,
        num_images=num_images,
        enable_thinking=False,
    )

    images = [load_image(p) for p in image_paths]

    start = time.time()
    try:
        result = mlx_generate(
            model,
            processor,
            prompt=prompt,
            image=images,
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )
        elapsed = time.time() - start

        return {
            "response_text": strip_box_markers(result.text),
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "generation_tps": result.generation_tps,
            "peak_memory_gb": result.peak_memory,
            "time_seconds": elapsed,
        }
    except Exception as e:
        raise RuntimeError(f"Multi-image inference failed: {e}")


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

    start = time.time()
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
            response_data = json.loads(body)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else ""
        raise RuntimeError(f"API error {e.code}: {error_body}")
    elapsed = time.time() - start

    return response_data, elapsed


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
    """Return category-specific scoring guidance."""
    category_rubrics = {
        "UI Structural Change": """
CATEGORY-SPECIFIC: UI Structural Change
For questions about UI elements appearing/disappearing/changing, accept multiple correct terminologies:
- "notification toast", "toast notification", "dialog box", "notification dialog",
- "notification box", "updates available dialog/toast" should all be considered correct.

9-10: Correctly identifies UI change, appropriately concise, uses any accepted terminology
7-8: Correctly identifies UI change but overly verbose or minor terminology issues
5-6: Partially correct or vague about the change
3-4: Incorrect change identification
0-2: Wrong or missed the change entirely
""",
    }
    return category_rubrics.get(category, "")


def judge_change_detection(question, expected_changes, model_response, is_trivial, category):
    """Judge a change-detection response with flexible terminology acceptance."""
    general_rubric = get_general_rubric()
    category_rubric = get_category_rubric(category)

    judge_prompt = (
        f"You are an expert judge scoring a Vision-Language Model's response.\n\n"
        f"{general_rubric}\n"
        f"{category_rubric}\n"
        f"QUESTION:\n\"{question}\"\n\n"
        f"EXPECTED CHANGES:\n{chr(10).join(expected_changes)}\n\n"
        f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
        f"Rate how completely and accurately the model identified the expected changes.\n"
        f"Accept multiple correct terminologies: notification/toast/dialog/box are all valid.\n"
        f"10 = all expected changes covered, no false positives, appropriate terminology\n"
        f"7-8 = most changes covered, minor misses or verbosity\n"
        f"5-6 = some coverage, significant misses\n"
        f"0 = no changes covered or hallucinates extra changes\n\n"
        f"Reply with only a single number (0-10)."
    )

    messages = [{"role": "user", "content": judge_prompt}]

    try:
        response_data, _ = call_openrouter(JUDGE_MODEL, messages, max_tokens=512)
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
                return int(num_match.group())
        return None
    except Exception as e:
        print(f"    ⚠️  Judge API call failed: {e}")
        return None


def rerun_specific_cases(input_json, target_cases, output_json):
    """Re-run inference for specific test cases and update results."""
    print(f"Loading results from {input_json}...")
    with open(input_json) as f:
        summaries = json.load(f)

    print(f"Target test cases: {target_cases}")
    print(f"Models to process: {len(summaries)}")

    case_indices = {}
    for idx, case_id in enumerate(target_cases):
        case_indices[case_id] = idx
        print(f"  - {case_id} (will process as case #{idx + 1})")

    for summary in summaries:
        model_name = summary["model"]
        print(f"\n{'─' * 70}")
        print(f"Processing: {model_name}")
        print(f"{'─' * 70}")

        try:
            model, processor = mlx_load(model_name)
        except Exception as e:
            print(f"  ❌ Failed to load model: {e}")
            continue

        results = summary.get("results", [])

        for case_id in target_cases:
            if case_id not in case_indices:
                continue

            print(f"\n  [{case_id}] Re-running...")

            # Find the original case info
            case_info = None
            for r in results:
                if r.get("id") == case_id:
                    case_info = r
                    break

            if not case_info:
                print(f"  ❌ Case {case_id} not found in results")
                continue

            images = case_info.get("images", [])
            question = case_info["question"]
            category = case_info.get("category", "")
            is_trivial = case_info.get("trivial", False)
            expected_changes = case_info.get("expected_changes", [])

            if not images or len(images) < 2:
                print(f"  ❌ Need 2 images for change detection")
                continue

            # Verify images exist
            missing = [img for img in images if not os.path.exists(img)]
            if missing:
                print(f"  ❌ Images not found: {missing}")
                continue

            # Run inference
            try:
                print(f"  Running multi-image inference...")
                inference = run_local_inference_multi(
                    model, processor, images, question, MAX_TOKENS
                )
            except Exception as e:
                print(f"  ❌ Inference failed: {e}")
                continue

            response_text = inference["response_text"]
            print(f"  Model response: {response_text[:100]}...")

            # Judge the response
            print(f"  🤖 Asking judge ({JUDGE_MODEL})...")
            accuracy_score = judge_change_detection(
                question, expected_changes, response_text, is_trivial, category
            )

            if accuracy_score is not None:
                status = "✅" if accuracy_score >= 7 else "⚠️" if accuracy_score >= 4 else "❌"
                print(f"  {status} New score: {accuracy_score}/10")
            else:
                print(f"  📝 Judge failed")
                accuracy_score = None

            # Update the result in the results array
            for i, r in enumerate(results):
                if r.get("id") == case_id:
                    results[i] = {
                        **r,
                        "model_response": response_text,
                        "accuracy_score": accuracy_score,
                        "time_seconds": round(inference["time_seconds"], 2),
                        "input_tokens": inference["prompt_tokens"],
                        "output_tokens": inference["generation_tokens"],
                        "tokens_per_second": round(inference["generation_tps"], 1),
                        "peak_memory_gb": round(inference["peak_memory_gb"], 2),
                    }
                    break

        # Unload model to free memory
        del model
        del processor
        gc.collect()

        # Recalculate summary stats
        scored_results = [r for r in results if r["accuracy_score"] is not None]
        total_scored = len(scored_results)
        if total_scored > 0:
            avg_score = sum(r["accuracy_score"] for r in scored_results) / total_scored
            summary["avg_judge_score"] = round(avg_score, 1)
            summary["scored_cases"] = total_scored

    print(f"\n{'=' * 70}")
    print("Re-scoring complete!")
    print(f"{'=' * 70}")

    # Save updated results
    os.makedirs("output", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"Updated results saved to: {output_json}")

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Re-run specific test cases and update benchmark results")
    parser.add_argument("input_json", help="Input JSON file with existing benchmark results")
    parser.add_argument("--cases", nargs="+", default=["C4-01", "C4-02"],
                       help="Test case IDs to re-run (default: C4-01 C4-02)")
    parser.add_argument("--output", help="Output JSON file (default: auto-generated)")
    args = parser.parse_args()

    # Generate output filename
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_json = args.output
    else:
        base = os.path.splitext(os.path.basename(args.input_json))[0]
        output_json = f"output/{base}_updated_cases_{timestamp}.json"

    # Re-run the specific cases
    summaries = rerun_specific_cases(args.input_json, args.cases, output_json)

    print(f"\n{'=' * 70}")
    print("Next: Generate updated HTML report")
    print(f"{'=' * 70}")
    print(f"Run: python3.11 generate_updated_html.py {output_json}")


if __name__ == "__main__":
    main()