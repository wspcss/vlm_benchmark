#!/usr/bin/env python3
"""
Re-score saved benchmark answers with several LLM judges, N runs each.

No models are run: the answers come from an existing results JSON. Every judge
gets exactly the prompt the benchmark itself would send (built by the judge
functions in local_benchmark_synthetic.py, from the current full_test.json), so
the only thing that varies is the judge.

Robustness vs. the benchmark's own judge call:
  - larger output budget (reasoning judges no longer run out of tokens)
  - the score is read from the reply content only; an empty or unparseable reply
    is retried, never scored from reasoning text
  - optional provider pinning per judge (JUDGE@Provider), no fallbacks
  - every judgment (raw reply, tokens, cost, provider) is cached in a JSONL file,
    so runs are resumable and nothing is paid for twice

Usage:
    python3.11 multi_judge_rescore.py RESULTS.json \\
        --judge openai/gpt-5.4-mini@OpenAI --judge z-ai/glm-5.3-flash@Z.AI \\
        --reps 3 --exclude deepseek-vl2 [--models-limit 1] [--report]
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
SCORE_RE = re.compile(r"\b(10|[0-9])\b")


def load_env():
    if os.path.exists(".env"):
        for line in open(".env"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def build_prompt_fn(strict=False):
    """Return f(case, response) -> exact judge prompt the benchmark would send."""
    sys.argv = sys.argv[:1]
    import local_benchmark_synthetic as bench
    bench.STRICT_RUBRIC = strict

    captured = {}

    def capture(model, messages, max_tokens):
        captured["prompt"] = messages[0]["content"]
        return {"choices": [{"message": {"content": "0"}}]}, 0

    bench.call_openrouter = capture

    def prompt_for(case, response):
        if case.get("part", 1) == 2:
            bench.judge_change_detection(case["question"], case.get("grounded_answer", ""), response,
                                         case.get("trivial", False), case.get("category", ""))
        else:
            bench.judge_response(case["question"], case.get("grounded_answer", ""), response,
                                 case.get("category", ""))
        return captured.pop("prompt")

    return prompt_for


def call_judge(api_key, model, provider, prompt, max_tokens):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0.0, "usage": {"include": True}}
    if provider:
        payload["provider"] = {"order": [provider], "allow_fallbacks": False}
    req = urllib.request.Request(OPENROUTER_API_URL, data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {api_key}",
                                          "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def judge_once(api_key, model, provider, prompt, max_tokens, max_attempts=3):
    """One judgment with retries. Returns a record dict (score may be None)."""
    rec = {"attempts": 0, "cost": 0.0, "errors": []}
    for attempt in range(1, max_attempts + 1):
        rec["attempts"] = attempt
        try:
            data = call_judge(api_key, model, provider, prompt, max_tokens)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300] if e.fp else ""
            rec["errors"].append(f"HTTP {e.code}: {body}")
            if e.code in (402,):  # out of credit: stop immediately
                rec["fatal"] = True
                break
            time.sleep(min(60, 5 * 2 ** attempt) if e.code == 429 else 3 * attempt)
            continue
        except Exception as e:
            rec["errors"].append(f"{type(e).__name__}: {e}")
            time.sleep(3 * attempt)
            continue
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        usage = data.get("usage", {}) or {}
        content = (msg.get("content") or "").strip()
        rec.update({"content": content, "finish": choice.get("finish_reason"),
                    "provider": data.get("provider"), "served_model": data.get("model"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "completion_tokens": usage.get("completion_tokens")})
        rec["cost"] += float(usage.get("cost") or 0)
        m = SCORE_RE.search(content)
        if m:
            rec["score"] = int(m.group(1))
            return rec
        rec["errors"].append(f"no score in content (finish={choice.get('finish_reason')})")
    rec["score"] = None
    return rec


def main():
    ap = argparse.ArgumentParser(description="Multi-judge re-scoring of saved benchmark answers")
    ap.add_argument("results_json")
    ap.add_argument("--judge", action="append", required=True,
                    help="Judge model id, optionally @Provider to pin (repeatable)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--test-cases", default="full_test.json")
    ap.add_argument("--exclude", action="append", default=[], help="Skip models whose id contains this")
    ap.add_argument("--models-limit", type=int, default=0, help="Only the first N models (pilot)")
    ap.add_argument("--cases", default="", help="Only these comma-separated test IDs (e.g. S1-01,S4-01)")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=6, help="Parallel calls per judge")
    ap.add_argument("--budget", type=float, default=0, help="Stop starting new calls once spend exceeds this ($)")
    ap.add_argument("--cache", default="output/multi_judge_cache.jsonl")
    ap.add_argument("--strict-rubric", action="store_true", help="Use the benchmark's strict (hard-cap) judge prompts")
    ap.add_argument("--out", default=None, help="Output JSON (default: output/multi_judge_<timestamp>.json)")
    args = ap.parse_args()

    load_env()
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY not set")

    summaries = [s for s in json.load(open(args.results_json))
                 if not any(x in s["model"] for x in args.exclude)]
    if args.models_limit:
        summaries = summaries[:args.models_limit]
    test_data = json.load(open(args.test_cases))
    cases = {c["id"]: c for c in (test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data)}
    prompt_for = build_prompt_fn(args.strict_rubric)

    cache, lock = {}, threading.Lock()
    if os.path.exists(args.cache):
        for line in open(args.cache):
            try:
                r = json.loads(line); cache[r["key"]] = r
            except Exception:
                pass
    spent = {"total": sum(r.get("cost", 0) for r in cache.values()), "new": 0.0}
    stop = threading.Event()

    judges = []
    for j in args.judge:
        model, _, provider = j.partition("@")
        judges.append((j, model, provider or None))

    jobs = []
    for s in summaries:
        for r in s["results"]:
            if args.cases and r["id"] not in args.cases.split(","):
                continue
            case = cases.get(r["id"])
            if not case or not r.get("model_response") or r["model_response"].startswith("ERROR"):
                continue
            prompt = prompt_for(case, r["model_response"])
            for jname, model, provider in judges:
                for rep in range(args.reps):
                    key = hashlib.sha1(f"{jname}|{rep}|{prompt}".encode()).hexdigest()
                    jobs.append((key, s["model"], r["id"], jname, model, provider, rep, prompt))
    todo = [j for j in jobs if j[0] not in cache or cache[j[0]].get("score") is None]
    print(f"Models: {len(summaries)} | judgments: {len(jobs)} | cached: {len(jobs) - len(todo)} | to run: {len(todo)}")

    def work(job):
        key, mname, cid, jname, model, provider, rep, prompt = job
        if stop.is_set():
            return
        rec = judge_once(api_key, model, provider, prompt, args.max_tokens)
        rec.update({"key": key, "model": mname, "case": cid, "judge": jname, "rep": rep})
        with lock:
            cache[key] = rec
            spent["new"] += rec.get("cost", 0)
            with open(args.cache, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec.get("fatal") or (args.budget and spent["new"] >= args.budget):
                stop.set()

    by_judge = {}
    for j in todo:
        by_judge.setdefault(j[3], []).append(j)
    threads = []
    for jname, jj in by_judge.items():
        def run(jj=jj, jname=jname):
            with ThreadPoolExecutor(args.workers) as ex:
                for i, _ in enumerate(ex.map(work, jj), 1):
                    if i % 100 == 0 or i == len(jj):
                        print(f"  {jname}: {i}/{len(jj)} | spent this run ${spent['new']:.3f}", flush=True)
        t = threading.Thread(target=run); t.start(); threads.append(t)
    for t in threads:
        t.join()
    if stop.is_set():
        print("STOPPED EARLY (budget reached or out of credit) — rerun the same command to resume.")

    # Assemble output
    out = {"results_json": args.results_json, "test_cases": args.test_cases, "reps": args.reps,
           "strict_rubric": args.strict_rubric,
           "judges": [j[0] for j in judges], "spent_this_run": round(spent["new"], 4), "models": {}}
    for key, mname, cid, jname, model, provider, rep, prompt in jobs:
        rec = cache.get(key, {})
        cell = out["models"].setdefault(mname, {}).setdefault(cid, {}).setdefault(jname, [None] * args.reps)
        cell[rep] = rec.get("score")
    out["answers"] = {s["model"]: {r["id"]: r.get("model_response") for r in s["results"]} for s in summaries}
    cost_by_judge, n_by_judge, fail_by_judge, rt_by_judge = {}, {}, {}, {}
    for key, _, _, jname, *_ in jobs:
        rec = cache.get(key)
        if not rec:
            continue
        cost_by_judge[jname] = cost_by_judge.get(jname, 0) + rec.get("cost", 0)
        n_by_judge[jname] = n_by_judge.get(jname, 0) + 1
        fail_by_judge[jname] = fail_by_judge.get(jname, 0) + (rec.get("score") is None)
        if rec.get("reasoning_tokens") is not None:
            rt_by_judge.setdefault(jname, []).append(rec["reasoning_tokens"])
    out["judge_stats"] = {j: {"calls": n_by_judge.get(j, 0), "failed": fail_by_judge.get(j, 0),
                              "cost": round(cost_by_judge.get(j, 0), 4),
                              "cost_per_call": round(cost_by_judge.get(j, 0) / max(1, n_by_judge.get(j, 0)), 6),
                              "median_reasoning_tokens": statistics.median(rt_by_judge[j]) if rt_by_judge.get(j) else None}
                          for j in out["judges"]}
    path = args.out or f"output/multi_judge_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nSaved: {path}")
    for j, st in out["judge_stats"].items():
        print(f"  {j:45s} calls={st['calls']:5d} failed={st['failed']:3d} cost=${st['cost']:.4f} "
              f"(${st['cost_per_call']:.6f}/call) median reasoning tokens={st['median_reasoning_tokens']}")


if __name__ == "__main__":
    main()
