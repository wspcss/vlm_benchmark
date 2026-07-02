#!/usr/bin/env python3
"""
Local VLM Benchmark Script (Synthetic Test Suite)
Benchmarks vision-language models running locally via mlx_vlm using the
full synthetic test suite (full_test.json) with 31 test cases including
Part 1 (single-frame understanding) and Part 2 (two-image change detection).
Uses OpenRouter API for LLM judge scoring with category-specific rubrics.
Supports benchmarking a single model or all models from localmodels.json.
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
JUDGE_MODEL = "deepseek/deepseek-v4-flash"

LOCAL_MODELS_FILES = ["local_qwen_models.json"
                    , "local_gemini_models.json"
                    , "local_glm_models.json"
                    , "local_meta_models.json"
                    , "local_deepseek_models.json"
                    ]

# Use the full synthetic test suite
TEST_CASES_FILE = "full_test.json"
MAX_TOKENS = 512

# Hard cap on an image's longest edge before inference
MAX_IMAGE_SIDE = 1920


def provider_key_from_file(models_file):
    """Derive a provider key from a *_models.json filename."""
    base = os.path.splitext(os.path.basename(models_file))[0]
    return base.replace("local_", "", 1).replace("_models", "")


def provider_display(key):
    """Human-readable label for a provider key (e.g. 'qwen' -> 'Qwen')."""
    return key.capitalize() if key else "Other"


def provider_for_model(model_name):
    """Best-effort provider for a single model run (no source file known)."""
    n = model_name.lower()
    for models_file in LOCAL_MODELS_FILES:
        key = provider_key_from_file(models_file)
        if key and key in n:
            return provider_display(key)
    return "Other"


def sanitize_model_name(model_name):
    return model_name.replace("/", "_").strip()


def load_image(image_path, max_side=MAX_IMAGE_SIDE):
    """Open an image and downscale so its longest edge is <= max_side."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


def encode_image_to_base64(image_path):
    """Read an image file and return a base64 data URI."""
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
    return f"data:{mime_type};base64},{encoded}"


def call_openrouter(model, messages, max_tokens):
    """Call the OpenRouter chat completions API (used for judge scoring)."""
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


def run_local_inference(model, processor, image_path, question, max_tokens):
    """Run inference on a local mlx_vlm model and return results."""
    prompt = apply_chat_template(
        processor,
        model.config,
        question,
        num_images=1,
        enable_thinking=False,
    )

    image = load_image(image_path)

    start = time.time()
    result = mlx_generate(
        model,
        processor,
        prompt=prompt,
        image=image,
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


def run_local_inference_multi(model, processor, image_paths, question, max_tokens):
    """Run multi-image inference on a local mlx_vlm model (for Part 2 change detection).

    Args:
        model: mlx_vlm model
        processor: mlx_vlm processor
        image_paths: list of image file paths (typically 2 for before/after)
        question: the question text
        max_tokens: max generation tokens

    Returns:
        dict with response_text, prompt_tokens, generation_tokens, etc.

    NOTE: Not all mlx_vlm models support multi-image. Qwen2-VL, Qwen2.5-VL, and Pixtral
    are confirmed to support multi-image. Other models may fail in their chat template.
    """
    num_images = len(image_paths)
    prompt = apply_chat_template(
        processor,
        model.config,
        question,
        num_images=num_images,
        enable_thinking=False,
    )

    # Load all images as PIL objects
    images = [load_image(p) for p in image_paths]

    start = time.time()
    try:
        result = mlx_generate(
            model,
            processor,
            prompt=prompt,
            image=images,  # pass list of PIL Images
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
        # Some models don't support multi-image in their chat template
        raise RuntimeError(f"Multi-image inference failed: {e}")


# ---------------------------------------------------------------------------
# Judge rubric system (from local_benchmark_w_custom_api.py)
# ---------------------------------------------------------------------------

def get_general_rubric():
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


def get_category_rubric(category):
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


def judge_response(question, grounded_answer, model_response, category=""):
    """Use an LLM judge to score the model's response on a scale of 0-10.

    Enhanced with rubrics and category-specific guidance.
    """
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


def judge_change_detection(question, expected_changes, model_response, is_trivial, category=""):
    """Judge a change-detection response with partial credit and rubrics.

    For non-trivial cases, the model should list the expected changes. For
    trivial cases (caret blink, clock tick), the model should report no meaningful
    change. Returns a score 0-10 based on coverage of expected changes.
    """
    general_rubric = get_general_rubric()

    # Category-specific rubric for change detection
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
        # Positive case: model should list the expected changes
        changes_str = "\n".join(f"- {c}" for c in expected_changes)
        judge_prompt = (
            f"You are an expert judge scoring a Vision-Language Model's change detection.\n\n"
            f"{general_rubric}\n"
            f"{change_rubric}\n"
            f"QUESTION:\n\"{question}\"\n\n"
            f"EXPECTED CHANGES:\n{changes_str}\n\n"
            f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
            f"Rate how completely and accurately the model identified the expected changes:\n"
            f"10 = all expected changes covered, no false positives\n"
            f"7-8 = most changes covered, minor misses or extra details\n"
            f"5-6 = some changes covered, significant misses\n"
            f"0 = no changes covered or hallucinates extra changes\n\n"
            f"Reply with only a single number."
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


# ---------------------------------------------------------------------------
# Benchmark loop (hybrid: local inference + full test suite + rubrics)
# ---------------------------------------------------------------------------

def run_benchmark(model_name, model, processor, tests, max_tokens):
    """Run benchmark for a single local model using the full synthetic test suite."""
    print(f"\n{'=' * 70}")
    print(f"LOCAL VLM BENCHMARK (Synthetic): {model_name}")
    print(f"{'=' * 70}")

    results = []
    total_start = time.time()
    total_input_tokens = 0
    total_output_tokens = 0

    for i, case in enumerate(tests, 1):
        case_id = case.get("id", f"case-{i}")
        part = case.get("part", 1)
        question = case["question"]
        grounded = case.get("grounded_answer", "")
        category = case.get("category", "")
        is_trivial = case.get("trivial", False)
        expected_changes = case.get("expected_changes", [])

        # Get image(s): handle both single "image" and two-image "images"
        image_paths = case.get("images", [])
        if image_paths:
            # Part 2: two-image case
            pass
        else:
            # Part 1: single-image case
            single_img = case.get("image", "")
            if single_img:
                image_paths = [single_img]

        if not image_paths:
            print(f"\n  ❌ No image(s) specified for test case {i}")
            continue

        # Verify all images exist
        missing = [img for img in image_paths if not os.path.exists(img)]
        if missing:
            print(f"\n  ❌ Images not found: {missing}")
            continue

        print(f"\n  [{case_id}] Part {part} | {category}")
        if len(image_paths) > 1:
            print(f"  Images: {', '.join(image_paths)}")
        else:
            print(f"  Image: {image_paths[0]}")

        # Dispatch inference
        try:
            if len(image_paths) > 1:
                # Part 2: multi-image case
                print(f"  (Multi-image inference via mlx_vlm)")
                inference = run_local_inference_multi(
                    model, processor, image_paths, question, max_tokens
                )
            else:
                # Part 1: single-image case
                inference = run_local_inference(
                    model, processor, image_paths[0], question, max_tokens
                )
        except Exception as e:
            print(f"  ❌ Local inference failed: {e}")
            results.append({
                "id": case_id,
                "part": part,
                "question": question,
                "model_response": f"ERROR: {e}",
                "grounded_answer": grounded,
                "images": image_paths,
                "category": category,
                "is_trivial": is_trivial,
                "accuracy_score": None,
                "time_seconds": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "tokens_per_second": 0,
                "peak_memory_gb": 0,
            })
            continue

        response_text = inference["response_text"]
        input_tokens = inference["prompt_tokens"]
        output_tokens = inference["generation_tokens"]
        tps = inference["generation_tps"]
        elapsed = inference["time_seconds"]
        peak_memory = inference["peak_memory_gb"]

        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        # Dispatch judge scoring
        if part == 2:
            # Change detection case
            print(f"  🤖 Asking judge ({JUDGE_MODEL}) for change detection...")
            if is_trivial:
                print(f"  (Trivial/no-change case)")
            accuracy_score = judge_change_detection(
                question, expected_changes, response_text, is_trivial, category
            )
        else:
            # Single-image case
            if grounded.strip():
                print(f"  🤖 Asking judge ({JUDGE_MODEL})...")
                accuracy_score = judge_response(question, grounded, response_text, category)
            else:
                accuracy_score = None

        if accuracy_score is not None:
            if accuracy_score >= 7:
                status = f"✅ {accuracy_score}/10"
            elif accuracy_score >= 4:
                status = f"⚠️  {accuracy_score}/10"
            else:
                status = f"❌ {accuracy_score}/10"
        else:
            status = "📝 JUDGE FAILED" if grounded.strip() else "📝 INFO"

        print(f"  {status}")
        print(f"  Q:      {question[:100]}...")
        print(f"  Model:  {response_text[:400]}")
        if grounded.strip():
            print(f"  Truth:  {grounded}")
        if accuracy_score is not None:
            print(f"  Judge:  {accuracy_score}/10")
        print(f"  Time:   {elapsed:.2f}s | Input: {input_tokens} | Output: {output_tokens} | TPS: {tps:.1f} | Peak Mem: {peak_memory:.2f} GB")

        results.append({
            "id": case_id,
            "part": part,
            "question": question,
            "model_response": response_text,
            "grounded_answer": grounded,
            "images": image_paths,  # always a list
            "category": category,
            "is_trivial": is_trivial,
            "accuracy_score": accuracy_score,
            "time_seconds": round(elapsed, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "tokens_per_second": round(tps, 1),
            "peak_memory_gb": round(peak_memory, 2),
        })

    total_elapsed = time.time() - total_start

    # Compute summary stats
    valid_results = [r for r in results if r["time_seconds"] > 0]
    avg_tps = (
        sum(r["tokens_per_second"] for r in valid_results) / len(valid_results)
        if valid_results
        else 0
    )
    avg_time = (
        sum(r["time_seconds"] for r in valid_results) / len(valid_results)
        if valid_results
        else 0
    )
    avg_peak_memory = (
        sum(r["peak_memory_gb"] for r in valid_results) / len(valid_results)
        if valid_results
        else 0
    )

    scored_results = [r for r in results if r["accuracy_score"] is not None]
    total_scored = len(scored_results)
    avg_score = (
        sum(r["accuracy_score"] for r in scored_results) / total_scored
        if total_scored > 0
        else None
    )

    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"Model:            {model_name}")
    print(f"Test cases:       {len(results)}")
    if avg_score is not None:
        print(f"Avg judge score:  {avg_score:.1f}/10 ({total_scored} scored)")
    print(f"Total time:       {total_elapsed:.2f}s")
    print(f"Avg per case:     {avg_time:.2f}s")
    print(f"Avg TPS:          {avg_tps:.1f}")
    print(f"Avg peak memory:  {avg_peak_memory:.2f} GB")
    print(f"Total tokens in:  {total_input_tokens}")
    print(f"Total tokens out: {total_output_tokens}")

    summary = {
        "model": model_name,
        "total_cases": len(results),
        "scored_cases": total_scored,
        "avg_judge_score": round(avg_score, 1) if avg_score is not None else None,
        "total_time_s": round(total_elapsed, 2),
        "avg_per_case_s": round(avg_time, 2),
        "avg_tokens_per_second": round(avg_tps, 1),
        "avg_peak_memory_gb": round(avg_peak_memory, 2),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "results": results,
    }

    return summary


def generate_html_report(summaries, output_path, skipped_models=None):
    """Generate an HTML report from benchmark results.

    Enhanced from local_benchmark_w_custom_api.py with:
    - Test case IDs (S1-01, C7-02) instead of numbers
    - Category badges and trivial badges
    - Side-by-side Before/After images for Part 2
    - Multi-model comparison table
    - Provider grouping
    """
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
  <title>Local VLM Benchmark Results (Synthetic) - {timestamp}</title>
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
    <h1>🖥️ Local VLM Benchmark Results (Synthetic)</h1>
    <p class="timestamp">Generated: {timestamp} | Models: {len(summaries)} | Judge: {html.escape(JUDGE_MODEL)}</p>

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


def main():
    global API_KEY, JUDGE_MODEL

    parser = argparse.ArgumentParser(description="Local VLM Benchmark (Synthetic Test Suite)")
    parser.add_argument("--model", type=str, default=None,
                        help="Single model to benchmark (e.g., mlx-community/Qwen3-VL-4B-Instruct-4bit)")
    parser.add_argument("--all", action="store_true",
                        help="Benchmark all models in localmodels.json")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                        help=f"Max tokens to generate (default: {MAX_TOKENS})")
    parser.add_argument("--api-key", type=str, default=None,
                        help="OpenRouter API key for judge scoring (overrides env var)")
    parser.add_argument("--judge-model", type=str, default=JUDGE_MODEL,
                        help=f"Model to use for judge scoring (default: {JUDGE_MODEL})")
    args = parser.parse_args()

    # Override API key if provided
    if args.api_key:
        API_KEY = args.api_key
    JUDGE_MODEL = args.judge_model

    # Load test cases (dual-format loader: supports both test_case.json and full_test.json)
    with open(TEST_CASES_FILE) as f:
        test_data = json.load(f)
    tests = test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data

    # Validate images in test cases
    for i, case in enumerate(tests, 1):
        # Check for single "image" field or "images" array
        img = case.get("image", "")
        imgs = case.get("images", [])
        if not img and not imgs:
            print(f"ERROR: Test case {i} has no image(s) specified")
            sys.exit(1)

        # Validate all images exist
        all_imgs = [img] if img else imgs
        for test_img in all_imgs:
            if not os.path.exists(test_img):
                print(f"ERROR: Image not found: {test_img} (test case {i})")
                sys.exit(1)

    # Determine which models to benchmark
    skipped_models = []
    if args.all:
        models = []
        for models_file in LOCAL_MODELS_FILES:
            with open(models_file) as f:
                models_config = json.load(f)
            provider = provider_display(provider_key_from_file(models_file))
            for entry in models_config:
                name = entry["name"] if isinstance(entry, dict) else entry
                if isinstance(entry, dict) and entry.get("skip"):
                    skipped_models.append((name, provider, entry.get("reason", "")))
                else:
                    models.append((name, provider))
        print(f"Found {len(models)} model(s) across {len(LOCAL_MODELS_FILES)} file(s)")
        if skipped_models:
            print(f"Skipping {len(skipped_models)} model(s) flagged as resolution-unsupported:")
            for name, _provider, reason in skipped_models:
                print(f"   - {name}: {reason}")
    elif args.model:
        models = [(args.model, provider_for_model(args.model))]
    else:
        print("ERROR: Specify --model <model_id> or --all")
        sys.exit(1)

    print("=" * 70)
    print("  LOCAL VLM BENCHMARK SUITE (Synthetic)")
    print(f"  Models:     {len(models)}")
    print(f"  Test cases: {len(tests)}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Judge:      {JUDGE_MODEL} (via OpenRouter)")
    print("=" * 70)

    summaries = []
    failed = []

    for model_name, provider in models:
        print(f"\n{'─' * 70}")
        print(f"  Loading model: {model_name} ({provider})")
        print(f"{'─' * 70}")

        try:
            model, processor = mlx_load(model_name)
        except Exception as e:
            print(f"\n  ❌ Failed to load model: {e}")
            failed.append(model_name)
            continue

        try:
            summary = run_benchmark(model_name, model, processor, tests, args.max_tokens)
            summary["provider"] = provider
            summaries.append(summary)
        except Exception as e:
            print(f"\n  ❌ FAILED: {model_name}: {e}")
            failed.append(model_name)
        finally:
            # Unload model to free memory before loading the next one
            del model
            del processor
            gc.collect()

    if failed:
        print(f"\n⚠️  {len(failed)} model(s) failed:")
        for f_name in failed:
            print(f"   - {f_name}")

    # Comparison table
    if len(summaries) > 1:
        print("\n\n" + "=" * 70)
        print("  LOCAL MODEL COMPARISON")
        print("=" * 70)

        print(f"\n{'Model':<50} {'Avg TPS':>10} {'Avg/Case':>10} {'Avg Score':>10} {'Peak Mem':>10}")
        print("-" * 92)
        for s in summaries:
            short = s["model"]
            avg_judge = s.get("avg_judge_score")
            score_str = f"{avg_judge}/10" if avg_judge is not None else "N/A"
            print(f"{short:<50} {s['avg_tokens_per_second']:>9.1f} {s['avg_per_case_s']:>9.2f}s {score_str:>10} {s.get('avg_peak_memory_gb', 0):>9.2f} GB")

    # Build a model label for filenames
    if args.all:
        model_label = "+".join(os.path.splitext(f)[0] for f in LOCAL_MODELS_FILES)
    elif args.model:
        model_label = sanitize_model_name(args.model)
    else:
        model_label = "unknown"

    # Save combined results to a single JSON file
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    combined_output = os.path.join(output_dir, f"local_synth_results_{model_label}_{timestamp}.json")
    with open(combined_output, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nCombined results saved to: {combined_output}")

    # Generate HTML report
    html_output = os.path.join(output_dir, f"local_synth_results_{model_label}_{timestamp}.html")
    generate_html_report(summaries, html_output, skipped_models=skipped_models)
    print(f"HTML report saved to: {html_output}")

    print("\n" + "=" * 70)
    print("  Local VLM Benchmarks (Synthetic) complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
