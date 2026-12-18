#!/usr/bin/env python3
"""
HTML report for multi_judge_rescore.py output.

Shows, for saved benchmark answers scored by several judges N times each:
  - each model's score under each judge (mean over tests of the per-test median)
  - each judge's ranking and how much rankings agree (Spearman)
  - judge noise: how often a judge gives the same score on identical input
  - judge strictness, tests where judges disagree most, and a self-judging check
  - per-model drill-down with every judge's scores per test

Usage: python3.11 multi_judge_report.py output/multi_judge_ALL26_20261217.json
"""

import html
import json
import os
import statistics as st
import sys
import time

E = html.escape


def short(m):
    return m.split("/")[-1]


def judge_label(j):
    model, _, prov = j.partition("@")
    return short(model).replace(":free", " (free)")


def ranks(values):
    """Rank (1 = best) with ties averaged."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def main():
    path = sys.argv[1]
    d = json.load(open(path))
    judges = d["judges"]
    models = list(d["models"].keys())
    test_data = json.load(open(d.get("test_cases", "full_test.json")))
    cases = {c["id"]: c for c in (test_data.get("cases", test_data) if isinstance(test_data, dict) else test_data)}

    def med(scores):
        v = [s for s in scores if s is not None]
        return st.median(v) if v else None

    # model x judge average of per-test medians
    avg = {m: {} for m in models}
    coverage = {m: {} for m in models}
    for m in models:
        for j in judges:
            vals = [med(d["models"][m][cid].get(j, [])) for cid in d["models"][m]]
            got = [v for v in vals if v is not None]
            avg[m][j] = st.mean(got) if got else None
            coverage[m][j] = (len(got), len(vals))
    consensus = {m: st.mean([avg[m][j] for j in judges if avg[m][j] is not None]) for m in models}
    models.sort(key=lambda m: -consensus[m])
    judge_rank = {j: dict(zip(models, ranks([avg[m][j] or 0 for m in models]))) for j in judges}

    # judge noise: identical-input repeat agreement
    noise = {}
    for j in judges:
        spreads, same = [], 0
        for m in models:
            for cid, by in d["models"][m].items():
                v = [s for s in by.get(j, []) if s is not None]
                if len(v) >= 2:
                    spreads.append(max(v) - min(v)); same += (max(v) == min(v))
        noise[j] = {"n": len(spreads), "same": same / len(spreads) if spreads else None,
                    "avg_spread": st.mean(spreads) if spreads else None,
                    "max_spread": max(spreads) if spreads else None}
    strict = {j: st.mean([avg[m][j] for m in models if avg[m][j] is not None]) for j in judges}

    # pairwise agreement
    pair = {}
    for a in judges:
        for b in judges:
            xs = [(avg[m][a], avg[m][b]) for m in models if avg[m][a] is not None and avg[m][b] is not None]
            pair[(a, b)] = spearman([x for x, _ in xs], [y for _, y in xs]) if len(xs) > 2 else float("nan")

    # tests where judges disagree most: mean over models of (max - min) of judge medians
    dis = []
    for cid in cases:
        spreads, per_j = [], {j: [] for j in judges}
        for m in models:
            by = d["models"][m].get(cid)
            if not by:
                continue
            meds = {j: med(by.get(j, [])) for j in judges}
            v = [x for x in meds.values() if x is not None]
            if len(v) >= 2:
                spreads.append(max(v) - min(v))
            for j, x in meds.items():
                if x is not None:
                    per_j[j].append(x)
        if spreads:
            dis.append((cid, st.mean(spreads), {j: (st.mean(v) if v else None) for j, v in per_j.items()}))
    dis.sort(key=lambda t: -t[1])

    def fmt(x, nd=2):
        return "–" if x is None else f"{x:.{nd}f}"

    def badge(x):
        if x is None:
            return '<span class="sc na">–</span>'
        cls = "hi" if x >= 8 else "mid" if x >= 6 else "lo"
        return f'<span class="sc {cls}">{x:.2f}</span>'

    jh = "".join(f"<th>{E(judge_label(j))}</th>" for j in judges)
    rows = ""
    for i, m in enumerate(models, 1):
        cells = ""
        for j in judges:
            got, tot = coverage[m][j]
            cov = "" if got == tot else f'<div class="tiny">{got}/{tot} tests</div>'
            cells += f'<td>{badge(avg[m][j])}<div class="tiny">rank {judge_rank[j][m]:g}</div>{cov}</td>'
        rk = [judge_rank[j][m] for j in judges]
        rows += (f'<tr><td>{i}</td><td class="mname"><a href="#m-{E(short(m))}">{E(short(m))}</a></td>{cells}'
                 f'<td><b>{consensus[m]:.2f}</b></td><td>{min(rk):g}–{max(rk):g}</td></tr>')

    noise_rows = "".join(
        f"<tr><td>{E(judge_label(j))}</td><td>{E(j.partition('@')[2] or 'auto (free tier)')}</td>"
        f"<td>{fmt(strict[j])}</td><td>{fmt(100 * noise[j]['same'] if noise[j]['same'] is not None else None, 0)}%</td>"
        f"<td>{fmt(noise[j]['avg_spread'])}</td><td>{noise[j]['max_spread']}</td>"
        f"<td>{d['judge_stats'][j]['failed']} / {d['judge_stats'][j]['calls']}</td>"
        f"<td>{d['judge_stats'][j]['median_reasoning_tokens']}</td><td>${d['judge_stats'][j]['cost']:.3f}</td></tr>"
        for j in judges)

    pair_rows = ""
    for a in judges:
        pair_rows += f"<tr><th>{E(judge_label(a))}</th>" + "".join(
            f'<td style="background:rgba(37,99,235,{max(0, pair[(a, b)]) * 0.35:.2f})">{pair[(a, b)]:.2f}</td>' for b in judges) + "</tr>"

    dis_rows = "".join(
        f"<tr><td>{cid}</td><td>{E(cases[cid]['category'])}</td><td><b>{sp:.2f}</b></td>"
        + "".join(f"<td>{fmt(pj[j])}</td>" for j in judges) + "</tr>" for cid, sp, pj in dis[:10])

    # self-judging check: judge's own family vs other judges
    self_rows = ""
    for j in judges:
        fam = "qwen4" if "qwen4" in j.lower() else "gemma-4-31b" if "gemma-4-31b" in j.lower() else None
        if not fam:
            continue
        for m in models:
            if fam in m.lower():
                others = [avg[m][k] for k in judges if k != j and avg[m][k] is not None]
                self_rows += (f"<tr><td>{E(judge_label(j))}</td><td>{E(short(m))}</td><td>{fmt(avg[m][j])}</td>"
                              f"<td>{fmt(st.mean(others))}</td><td>{avg[m][j] - st.mean(others):+.2f}</td></tr>")

    drill = ""
    for m in models:
        trs = ""
        for cid in cases:
            by = d["models"][m].get(cid)
            if not by:
                continue
            ans = (d["answers"].get(m, {}).get(cid) or "")
            tds = ""
            for j in judges:
                sc = by.get(j, [])
                mm = med(sc)
                tds += f'<td>{badge(mm) if mm is not None else badge(None)}<div class="tiny">{", ".join("–" if s is None else str(s) for s in sc)}</div></td>'
            trs += (f'<tr><td>{cid}</td><td class="ans"><div class="tiny">{E(cases[cid]["grounded_answer"][:160])}</div>'
                    f'<pre>{E(ans[:600])}</pre></td>{tds}</tr>')
        drill += (f'<details id="m-{E(short(m))}"><summary><b>{E(short(m))}</b> — consensus {consensus[m]:.2f}</summary>'
                  f'<table><thead><tr><th>Test</th><th>Expected (small) / model answer</th>{jh}</tr></thead><tbody>{trs}</tbody></table></details>')

    total_cost = sum(v["cost"] for v in d["judge_stats"].values())
    doc = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-judge comparison — {len(models)} models × {len(judges)} judges</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#f8fafc; color:#1e293b; padding:2rem; line-height:1.45; }}
.container {{ max-width:1500px; margin:0 auto; }}
h1 {{ font-size:1.8rem; color:#0f172a; margin-bottom:.4rem; }} .sub {{ color:#64748b; margin-bottom:1.5rem; }}
.card {{ background:#fff; border-radius:12px; padding:1.3rem 1.5rem; margin-bottom:1.5rem; box-shadow:0 1px 3px rgba(0,0,0,.1); overflow-x:auto; }}
.card h2 {{ font-size:1.15rem; color:#334155; margin-bottom:.6rem; }} .card p.note {{ color:#475569; font-size:.88rem; margin-bottom:.8rem; }}
ul {{ margin-left:1.2rem; }} li {{ margin:.2rem 0; }}
table {{ width:100%; border-collapse:collapse; font-size:.85rem; font-variant-numeric:tabular-nums; }}
th, td {{ padding:.45rem .7rem; border-bottom:1px solid #f1f5f9; text-align:left; vertical-align:top; }}
thead th {{ background:#f1f5f9; color:#475569; border-bottom:2px solid #e2e8f0; position:sticky; top:0; }}
.sc {{ display:inline-block; min-width:3.2em; text-align:center; padding:.05rem .4rem; border-radius:6px; font-weight:700; }}
.sc.hi {{ background:#dcfce7; color:#166534; }} .sc.mid {{ background:#fef3c7; color:#92400e; }} .sc.lo {{ background:#fee2e2; color:#991b1b; }} .sc.na {{ background:#f1f5f9; color:#64748b; }}
.tiny {{ font-size:.72rem; color:#64748b; }} .mname {{ font-weight:600; white-space:nowrap; }}
details {{ background:#fff; border-radius:10px; margin-bottom:.6rem; box-shadow:0 1px 2px rgba(0,0,0,.08); padding:.6rem 1rem; }}
summary {{ cursor:pointer; }} details table {{ margin-top:.6rem; }}
td.ans {{ max-width:420px; }} pre {{ white-space:pre-wrap; font-family:inherit; font-size:.8rem; background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:.35rem .5rem; margin-top:.2rem; }}
a {{ color:#2563eb; text-decoration:none; }}
</style></head><body><div class="container">
<h1>Multi-judge comparison: {len(models)} models × {len(judges)} judges × {d["reps"]} runs</h1>
<p class="sub">Generated {time.strftime("%Y-%m-%d %H:%M")} · answers from <code>{E(os.path.basename(d["results_json"]))}</code> · expected answers from <code>{E(d.get("test_cases", ""))}</code> · total judge cost ${total_cost:.2f}</p>
<div class="card"><h2>How to read this</h2><ul>
<li>The model answers are fixed (no models were re-run). Every judge received the benchmark's exact judge prompt; only the judge differs.</li>
<li>Each test is judged {d["reps"]} times per judge; a model's score for a judge is the average over its tests of the <b>median</b> of those runs.</li>
<li><b>Consensus</b> = mean of all {len(judges)} judges' scores. <b>Rank range</b> = best and worst rank the model gets from any judge.</li>
<li>Temperature 0 is requested from every judge. The OpenAI and Anthropic endpoints (GPT-5.4-mini, GPT-6 Luna, Claude Haiku 5.5) do not accept that setting, so they run at their defaults.</li>
<li>Qwen4-35B-A3B and gemma-4-31b are both judges and contestants — see the self-judging check.</li>
<li>Answers come from mlx_vlm 0.8.1 except the two Qwen4 rows (0.8.5); deepseek-vl2 is excluded (broken output).</li>
</ul></div>
<div class="card"><h2>Scores by judge</h2><table><thead><tr><th>#</th><th>Model</th>{jh}<th>Consensus</th><th>Rank range</th></tr></thead><tbody>{rows}</tbody></table></div>
<div class="card"><h2>Judges: strictness, repeatability and cost</h2>
<p class="note"><b>Same score on all {d["reps"]} runs</b> = share of tests where the judge gave an identical score every time for identical input. <b>Avg spread</b> = average (max − min) across those runs.</p>
<table><thead><tr><th>Judge</th><th>Provider</th><th>Avg score (strictness)</th><th>Same score on all runs</th><th>Avg spread</th><th>Max spread</th><th>Failed / calls</th><th>Median reasoning tokens</th><th>Cost</th></tr></thead><tbody>{noise_rows}</tbody></table></div>
<div class="card"><h2>Do the judges rank models the same way?</h2><p class="note">Spearman rank correlation of model scores between judges (1.00 = identical ranking).</p>
<table><thead><tr><th></th>{jh}</tr></thead><tbody>{pair_rows}</tbody></table></div>
<div class="card"><h2>Tests where judges disagree most</h2><p class="note">Average over models of the gap between the most generous and the strictest judge on that test; columns show each judge's average score on it.</p>
<table><thead><tr><th>Test</th><th>Category</th><th>Avg gap</th>{jh}</tr></thead><tbody>{dis_rows}</tbody></table></div>
<div class="card"><h2>Self-judging check</h2><p class="note">A judge scoring answers from its own model family, compared with the other judges' average for the same answers.</p>
<table><thead><tr><th>Judge</th><th>Contestant</th><th>Its score</th><th>Other judges' avg</th><th>Difference</th></tr></thead><tbody>{self_rows}</tbody></table></div>
<div class="card"><h2>Per-model detail</h2><p class="note">Click a model to see every test: the expected answer (small), the model's answer, and each judge's median with its individual runs.</p>{drill}</div>
</div></body></html>'''
    out = os.path.splitext(path)[0] + ".html"
    open(out, "w").write(doc)
    print(out)


if __name__ == "__main__":
    main()
