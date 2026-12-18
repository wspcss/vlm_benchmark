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

# Load .env file if it exists
if os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip()
import sys
import time
import base64
import urllib.request
import urllib.error

# Import shared HTML generation
from html_generator import generate_benchmark_html

# Local inference imports
from PIL import Image
import mlx.core as mx
from mlx_vlm import load as mlx_load
from mlx_vlm.generate import generate as mlx_generate
from mlx_vlm.prompt_utils import apply_chat_template

# OpenRouter judge constants
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
JUDGE_MODEL = "openai/gpt-5.4-mini"

LOCAL_MODELS_FILES = [
                    # "local_test_models.json"
                    "local_qwen_models.json",
                    "local_gemini_models.json",
                    "local_glm_models.json",
                    "local_meta_models.json",
                    "local_deepseek_models.json",
                    "local_openbmb_models.json",
                    "local_liquid_models.json"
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
    special = {"openbmb": "OpenBMB", "glm": "GLM"}
    return special.get(key, key.capitalize()) if key else "Other"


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
    return f"data:{mime_type};base64,{encoded}"


def call_openrouter(model, messages, max_tokens):
    """Call the OpenRouter chat completions API (used for judge scoring).

    `model` may end in "@Provider" (e.g. "deepseek/deepseek-v4.1-flash-1214@DeepInfra")
    to pin the request to one OpenRouter provider with no fallbacks.
    """
    model, _, provider = model.partition("@")
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if provider:
        payload["provider"] = {"order": [provider], "allow_fallbacks": False}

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


# Opt-in stricter scoring: hard caps the judge applies before using the rubric.
# Off by default; enable with --strict-rubric (or set STRICT_RUBRIC = True).
STRICT_RUBRIC = False

STRICT_RULES = """
HARD CAPS (apply these BEFORE the rubric; the final score may not exceed any cap that applies):
- Treat the EXPECTED ANSWER as a list of key facts (names, values, states, the change itself).
- Missing ANY key fact from the expected answer: maximum 7.
- Missing the MAIN fact (the core thing the question asks about): maximum 4.
- ONE detail that is wrong or invented (a value, text, UI element or change not in the expected
  answer and not visible on screen): maximum 5. TWO OR MORE such details: maximum 3.
- The response contradicts itself (e.g. says something changed AND that nothing changed): 0-2.
- Correct but generic, i.e. it could describe almost any similar screen without the specific
  details asked for: maximum 6.
- 10 only if EVERY key fact is present and NOTHING is wrong or invented.
  9 = every key fact present, nothing wrong, with only harmless wording/format differences.
- Do not give credit for effort, plausibility, or for facts the expected answer does not contain.
"""

STRICT_RULES_NO_CHANGE = """
HARD CAPS (apply these BEFORE the rubric; the final score may not exceed any cap that applies):
- The response contradicts itself (e.g. says something changed AND that nothing changed): 0-2.
- Reports ANY change, difference, new element or new text as real (other than explicitly
  dismissing a trivial caret blink or clock tick): 0-2.
- Says there is no change but adds invented details about the screen: maximum 6.
- 10 only for a clear, brief "no (meaningful) change" with nothing invented.
"""


def strict_block(no_change=False):
    """Hard-cap rules inserted into judge prompts when STRICT_RUBRIC is on."""
    if not STRICT_RUBRIC:
        return ""
    return (STRICT_RULES_NO_CHANGE if no_change else STRICT_RULES) + "\n"


# Room for reasoning judges (e.g. DeepSeek) to think before answering.
JUDGE_MAX_TOKENS = 4000
JUDGE_ATTEMPTS = 3


def ask_judge(judge_prompt):
    """Send a judge prompt and return the 0-10 score from the reply, or None.

    The score is read from the reply content only. An empty or unparseable reply
    (e.g. a reasoning model that ran out of tokens) is retried rather than
    scored from its reasoning text.
    """
    messages = [{"role": "user", "content": judge_prompt}]
    for attempt in range(1, JUDGE_ATTEMPTS + 1):
        try:
            response_data, _ = call_openrouter(JUDGE_MODEL, messages, max_tokens=JUDGE_MAX_TOKENS)
        except Exception as e:
            print(f"    ⚠️  Judge API call failed (attempt {attempt}): {e}")
            time.sleep(3 * attempt)
            continue
        choices = response_data.get("choices") or [{}]
        text = (choices[0].get("message", {}).get("content") or "").strip()
        num_match = re.search(r'\b(10|\d)\b', text)
        if num_match:
            return int(num_match.group())
        print(f"    ⚠️  Judge gave no score (attempt {attempt}, "
              f"finish={choices[0].get('finish_reason')}): {text[:80]!r}")
    return None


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


def build_prompt(model, processor, question, num_images):
    """Build the chat prompt with thinking disabled.

    Qwen4 ships its chat template on the tokenizer (remote code), not the
    processor, so mlx_vlm's apply_chat_template silently falls back to the bare
    question with no turn markers and no thinking control. For Qwen4 only, use
    the tokenizer's own template; every other model keeps the mlx_vlm path.
    """
    model_type = getattr(model.config, "model_type", "") or ""
    tokenizer = getattr(processor, "tokenizer", None)
    if model_type.startswith("qwen4") and not getattr(processor, "chat_template", None) \
            and hasattr(tokenizer, "apply_chat_template"):
        messages = [{
            "role": "user",
            "content": [{"type": "image"} for _ in range(num_images)]
                       + [{"type": "text", "text": question}],
        }]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    return apply_chat_template(
        processor,
        model.config,
        question,
        num_images=num_images,
        enable_thinking=False,
    )


def run_local_inference(model, processor, image_path, question, max_tokens):
    """Run inference on a local mlx_vlm model and return results."""
    prompt = build_prompt(model, processor, question, num_images=1)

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
    prompt = build_prompt(model, processor, question, num_images=num_images)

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
10: Perfect text content - all correct words/numbers, no errors
9: Excellent - perfect content, tiny differences (extra spaces, capitalization)
8: Very good - correct content, very minor omissions or additions
7: Good - mostly correct content, minor errors/omissions
6: Fair - correct main content, noticeable errors
5: Mixed correct/incorrect content
0-4: Poor to terrible extraction

CRITICAL INSTRUCTIONS:
- Focus on TEXT CONTENT ACCURACY - the actual words and numbers
- IGNORE formatting differences: line breaks, extra spaces, indentation
- IGNORE if text is split across more/fewer lines than expected
- Score based on whether all important content is present and correct
- Minor spacing/line break variations should NOT reduce the score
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
        f"{strict_block()}"
        f"QUESTION:\n\"{question}\"\n\n"
        f"EXPECTED ANSWER:\n\"{grounded_answer}\"\n\n"
        f"MODEL RESPONSE:\n\"{model_response}\"\n\n"
        f"Based on the rubric above, rate the model's response on a scale of 0 to 10. "
        f"Consider accuracy, completeness, and for applicable categories, conciseness.\n\n"
        f"Reply with only a single number (0-10)."
    )

    return ask_judge(judge_prompt)


def judge_change_detection(question, grounded_answer, model_response, is_trivial, category=""):
    """Judge a change-detection response with partial credit and rubrics.

    For non-trivial cases, the model should describe the change(s) in the
    grounded answer. For trivial cases (caret blink, clock tick), the model should
    report no meaningful change. Returns a score 0-10 based on coverage of the
    expected change(s).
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
            f"{strict_block(no_change=True)}"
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
            f"{strict_block()}"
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

    return ask_judge(judge_prompt)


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
                question, grounded, response_text, is_trivial, category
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
    """Generate an HTML report from benchmark results using the shared HTML generator."""
    # Use the shared HTML generation module
    generate_benchmark_html(
        summaries,
        output_path,
        title_prefix="Local VLM Benchmark Results (Synthetic)",
        judge_model=JUDGE_MODEL,
        updated_cases=None
    )


def main():
    global API_KEY, JUDGE_MODEL, STRICT_RUBRIC

    parser = argparse.ArgumentParser(description="Local VLM Benchmark (Synthetic Test Suite)")
    parser.add_argument("--model", type=str, default=None,
                        help="Single model to benchmark (e.g., mlx-community/Qwen3-VL-4B-Instruct-4bit)")
    parser.add_argument("--all", action="store_true",
                        help="Benchmark all models in LOCAL_MODELS_FILES")
    parser.add_argument("--models-file", type=str, default=None,
                        help="Specific models JSON file (e.g., local_test_models.json)")
    parser.add_argument("--test-cases", type=str, default=None,
                        help="Comma-separated test case IDs (e.g., 'S5-01,C4-01,C4-02')")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                        help=f"Max tokens to generate (default: {MAX_TOKENS})")
    parser.add_argument("--api-key", type=str, default=None,
                        help="OpenRouter API key for judge scoring (overrides env var)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow every model repo's own Python code to run. Prefer "
                             "\"trust_remote_code\": true on just the models that need it (e.g. Qwen4) in a models file")
    parser.add_argument("--strict-rubric", action="store_true",
                        help="Add hard score caps to the judge prompts (missing/invented facts, contradictions)")
    parser.add_argument("--judge-model", type=str, default=JUDGE_MODEL,
                        help=f"Model to use for judge scoring (default: {JUDGE_MODEL})")
    args = parser.parse_args()

    # Override API key if provided
    if args.api_key:
        API_KEY = args.api_key
    JUDGE_MODEL = args.judge_model
    STRICT_RUBRIC = args.strict_rubric

    # Load test cases (dual-format loader: supports both test_case.json and full_test.json)
    with open(TEST_CASES_FILE) as f:
        test_data = json.load(f)
    tests = test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data

    # Filter test cases if --test-cases specified
    if args.test_cases:
        target_cases = [tc.strip() for tc in args.test_cases.split(",")]
        original_count = len(tests)
        tests = [case for case in tests if case.get("id") in target_cases]
        filtered_count = len(tests)
        print(f"Filtered test cases: {original_count} → {filtered_count} (selected: {', '.join(target_cases)})")
        if filtered_count == 0:
            print(f"ERROR: No test cases found matching IDs: {target_cases}")
            sys.exit(1)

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
    if args.models_file:
        # Load from specific models file
        if not os.path.exists(args.models_file):
            print(f"ERROR: Models file not found: {args.models_file}")
            sys.exit(1)
        with open(args.models_file) as f:
            models_config = json.load(f)
        provider = provider_display(provider_key_from_file(args.models_file))
        models = []
        for entry in models_config:
            name = entry["name"] if isinstance(entry, dict) else entry
            if isinstance(entry, dict) and entry.get("skip"):
                skipped_models.append((name, provider, entry.get("reason", "")))
            else:
                models.append((name, provider, isinstance(entry, dict) and entry.get("trust_remote_code", False)))
        print(f"Loaded {len(models)} model(s) from {args.models_file}")
    elif args.all:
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
                    models.append((name, provider, isinstance(entry, dict) and entry.get("trust_remote_code", False)))
        print(f"Found {len(models)} model(s) across {len(LOCAL_MODELS_FILES)} file(s)")
        if skipped_models:
            print(f"Skipping {len(skipped_models)} model(s) flagged as resolution-unsupported:")
            for name, _provider, reason in skipped_models:
                print(f"   - {name}: {reason}")
    elif args.model:
        models = [(args.model, provider_for_model(args.model), False)]
    else:
        print("ERROR: Specify --model <model_id>, --models-file <file.json>, or --all")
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

    for model_name, provider, model_trusts_code in models:
        print(f"\n{'─' * 70}")
        print(f"  Loading model: {model_name} ({provider})")
        print(f"{'─' * 70}")

        # Peak memory is a process-wide high-water mark that mlx_vlm reports per
        # generation; reset it so each model reports its own peak, not the
        # largest model loaded earlier in this run.
        mx.reset_peak_memory()

        try:
            # Per-model "trust_remote_code": true in a models file, or --trust-remote-code for the whole run
            if args.trust_remote_code or model_trusts_code:
                model, processor = mlx_load(model_name, trust_remote_code=True)
            else:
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
            mx.clear_cache()  # release freed GPU buffers before the next model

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
