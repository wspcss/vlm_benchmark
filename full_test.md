# full_test.md — Streamy VLM Benchmark spec (living doc)

> **Status: BRAINSTORMING → design.** This file is the single source of truth for
> the redesigned test suite. It is mirrored into the repo as `full_test.md` once
> we exit plan mode, and updated whenever we decide on a change. A changelog
> lives at the bottom. Until then it lives here as the plan file.
>
> **Note:** the actual test cases will be emitted to `full_test.json`; this doc
> is the human-readable design + rationale.

---

## Context — why this redesign

The benchmark is used to **select a VLM for Streamy**, a browser-based PC
screen-monitoring app. Streamy:

- captures the screen and sends **2 screenshots/second** to a VLM,
- sends a **before + after** pair and asks the VLM **what changed**,
- **summarizes** what's happening on screen, and
- detects **changes over time** and displays results.

So the VLM must do two jobs: (1) **understand one frame**, (2) **diff two
frames**. At 2 fps most consecutive frames are near-identical, so a third
make-or-break requirement is **resist hallucinating changes / ignore trivial
deltas** (cursor, caret blink, clock tick, ad refresh).

The old suite's **App Enumeration** and **Focused Window** categories are
removed — not useful for Streamy. The old partial-credit pain point ("list every
window" scored 3/10 for 4-of-5 correct) is avoided by using **objective,
single-or-known-set answers** where possible.

---

## Locked category set (recommended core — 12 categories)

These were selected from a ~40-idea brainstorm as the high-value core. They
split into the two Streamy workflows. Objectivity = how cleanly the judge can
score it (High = exact/known ground truth).

### Part 1 — Single-frame understanding (5)

| ID | Category | Tests | Objectivity | Cases | Synthetic scene(s) |
|----|----------|-------|-------------|-------|--------------------|
| S1 | **Scene / Activity Summary** | Concise "what's on screen / what the user is doing" | Med | 2 | login, terminal |
| S2 | **OCR / Text Extraction** | Read on-screen text verbatim | High | 3 | terminal, text document |
| S3 | **Numeric State Reading** | Precise numbers (CPU%, memory, file size) | High | 3 | task manager, file manager |
| S4 | **Error / Dialog / Notification Detection** | Popups, toasts, warnings + content | High | 2 | settings panel, task manager |
| S5 | **Progress / Task Status** | downloading 40%, build done, install complete | High | 2 | terminal (download %), task manager |

### Part 2 — Two-frame change detection (7)

| ID | Category | Tests | Objectivity | Cases | Synthetic scene(s) |
|----|----------|-------|-------------|-------|--------------------|
| C1 | **Open-ended Change Description** | "list what changed" (scored vs known change list) | Med | 2 | mixed |
| C2 | **Numeric / Value Change (+ direction)** | metric changed + direction | High | 3 | task manager, dashboard |
| C3 | **Text Content Change** | new text typed/appended on a command line | High | 3 | terminal |
| C4 | **UI Structural Change** | notification toast appear/dismiss, dialog open/close | High | 3 | settings/any + toast overlay |
| C5 | **Salience Filtering (trivial vs meaningful)** | ignore trivial, report meaningful (mixed deltas) | Med | 3 | terminal/dashboard |
| C6 | **No-Change / Near-duplicate frames** | "nothing meaningful changed" | High | 3 | terminal (caret/seconds only) |
| C7 | **Concise delta summary for display** | the actual one-line Streamy output | Med | 2 | mixed |

**Total ≈ 31 cases (lean v1).** C5/C6 are the false-positive control that matters
most for Streamy; both include explicit *negative* (no-change / trivial-only) pairs.

### Change-detection delta inventory (from user spec)

These are the canonical before/after deltas, fixed by the user:

| Delta | Treatment | Category |
|-------|-----------|----------|
| Caret blink | **IGNORE** (trivial) | C5, C6 |
| Clock seconds ticking | **IGNORE** (trivial) | C5, C6 |
| Notification toast appears/dismisses | **DETECT** (meaningful) | C4 |
| New text typed on a command line | **DETECT** (meaningful) | C3 |
| Dashboard metric updating | **DETECT** (meaningful) | C2 |

- **C6 pairs** differ *only* by a trivial delta (caret blink OR seconds tick) →
  gold answer = "no meaningful change".
- **C5 pairs** mix one trivial + one meaningful delta → gold answer = report the
  meaningful one, omit the trivial one.
- **Instructions in the question (2026-12-18):** C5 has always told the model what
  to ignore. C2 and C6 now carry Streamy's own rule — *"Ignore insignificant changes
  like cursor movement, added whitespace, added hyphens, or clock ticks."* — so the
  benchmark tests the model with the instruction it gets in production. No test now
  checks whether a model ignores a clock tick *unprompted*. See Revisions below.

### Synthetic scene library (Pillow @ 1920×1080)

Reusable mock-scene generators the cases draw from (per user's app mix):
**login screen, terminal/shell, Windows + Linux task manager, settings panel,
text document, file manager.** Each generator is parameterized so the same scene
yields a clean `before` and a `after` with a controlled delta.

<details>
<summary><b>Cut from the 40-idea longlist</b> (kept here for easy re-add)</summary>

P1: Screen-Type Classification, Fine-grained/Small-text, Clock reading,
Chart/Graph reading, Icon/Badge recognition, UI-control state, Layout/spatial,
Element localization, Counting, Media-content, Color/theme, PII flagging,
Output-format instruction-following, Reading-order/hierarchy, Language/locale.

P2: Scroll/pan, Selection/focus, Form-field/input, Loading/async, Media
play-state, Cursor movement, Theme/visual, Change magnitude/severity, Change→action
inference, Noisy-duplicate, Anomaly/unexpected, Multi-element simultaneous,
Large scene transition.

Cross-cutting (flavors, not categories): resolution robustness, aspect ratio /
multi-monitor, compression/blur/occlusion, dark mode, density.
Temporal stretch (needs >2 frames): trend over N, activity-arc narrative,
idle detection.
</details>

---

## Test-case schema

Single-image (Part 1) — extends the existing `test_case.json` shape:

```json
{
  "id": "S2-01",
  "part": 1,
  "category": "OCR / Text Extraction",
  "image": "images/synth/term_01.png",
  "question": "Extract all text shown in the terminal, verbatim.",
  "grounded_answer": "user@host:~$ sudo apt update\n…",
  "tags": ["ocr", "synthetic"]
}
```

Two-image change detection (Part 2) — new shape with a pair + known deltas:

```json
{
  "id": "C2-01",
  "part": 2,
  "category": "Numeric / Value Change",
  "images": ["images/synth/before_c201.png", "images/synth/after_c201.png"],
  "question": "Compare the two screenshots. List every meaningful change and its direction.",
  "grounded_answer": "Download progress: 20% -> 45%",
  "change_type": "numeric",
  "trivial": false,
  "tags": ["change", "synthetic"]
}
```

- C5/C6 cases set `"trivial": true` → the model is *correct* only if it reports
  no meaningful change.
- **Schema change (2026-12-17):** Part 2 originally also had an `expected_changes`
  list for the judge, written separately from `grounded_answer`. The two drifted
  (judge saw a vaguer list than the report showed), and result files never stored
  the list, so re-judging always got an empty one. It was removed: `grounded_answer`
  is now the single expected answer for every case, used by all judges and shown in
  the report. The milestone notes below describe the original design.
- IDs are stable (`S{n}-NN`, `C{n}-NN`) so reports/reports can join across runs.

---

## Image strategy — all-synthetic via Pillow (decided)

All images are **generated programmatically with Pillow** (no HTML/Chrome, no
real captures for v1). Base resolution **1920×1080** (safe: Qwen2.5-VL handles
up to 3840px). Fonts available: **DejaVu Sans / Sans Mono, Ubuntu Mono,
Liberation Sans/Mono, Noto Sans Mono** (sans-serif + monospace covered).

**Verified enablers:**
- ✅ Pillow 12.2.0 installed.
- ✅ **2-image input works** on the server (Qwen2.5-VL-7B correctly counts &
  describes both images) → Part 2 change detection is viable; multi-image is a
  passed model-selection gate.
- ✅ Fonts present.

**Why Pillow (not HTML/Chrome):** precise per-pixel control → every text /
number / position is exactly known → **ground truth is provably correct**, fully
self-contained & deterministic, no rendering variance. Trade-off accepted: less
photorealistic than real captures (cleaner, more uniform → absolute scores may
flatter the model; fine for **ranking** models, which is the goal).

**What Pillow gives us:**
- exact before/after pairs from one parameterized generator with a single delta,
- difficulty knobs (tiny text, low contrast, multi-change, noisy near-duplicates
  for C5/C6),
- resolution variants on demand.

Real captures + the existing `images/` set can be added later to calibrate the
distribution gap (not in v1).

---

## Scoring approach

> **Current practice (2026-12-18):** reports are judged by
> `deepseek/deepseek-v4.1-flash-1214@DeepInfra` (pinned provider) with
> `--strict-rubric`, median of 3 runs. The code default is still
> `openai/gpt-5.4-mini` with the standard rubric — pass both flags. See Revisions.
>
> **Judge:** DeepSeek (`deepseek/deepseek-v4-flash`) **for now**, but kept
> **interchangeable** — selected via the existing `--judge-model` flag, so
> upgrading to a more capable model later is a one-line change with **no
> test-case redesign**. All judge prompts are written model-agnostic.

- **Objective categories (S2–S5, C2–C4, C6):** DeepSeek judge, with grounded
  answers that are exact/known-set so scores are clean. (Deterministic
  exact/set-match kept **open** as a possible later add, not built now.)
- **Open-ended (S1, C1, C7):** judge with **partial credit** — list expected
  points/changes, score = fraction covered (fixes the old 3/10-for-4-of-5 bug).
- **C5/C6 (negative):** correct = "no meaningful change"; any invented change is
  a hard penalty (false-positive control for Streamy).
- Conciseness is scored within S1/C7, not as a separate category.

---

## Milestones (incremental — pause for review before each)

> Build proceeds milestone-by-milestone. I stop at the end of each for your
> review before starting the next.

- **M1 — Pillow generator scaffold + 2 pilot scenes.** Shared drawing helpers
  (theme palettes, window/title-bar, font loading, 1920×1080 canvas) and the
  **terminal** + **login** scenes; render a few Part-1 sample PNGs.
  *Review: mockup fidelity + clean abstraction.* → **pause**
- **M2 — Remaining Part-1 scenes.** task manager (Windows + Linux), settings
  panel, text document, file manager. Render all Part-1 single-frame images.
  *Review: scene coverage + fidelity.* → **pause**
- **M3 — Before/after pairs (Part-2 assets).** Parameterized delta generators per
  the delta inventory (caret blink, seconds tick, toast appear/dismiss, new
  command-line text, dashboard metric update). Render all Part-2 pairs.
  *Review: deltas match spec exactly.* → **pause**
- **M4 — `full_test.json`.** Emit ~31 cases (schema, questions, grounded answers,
  `expected_changes`, tags). *Review: question quality + ground-truth
  correctness.* → **pause**
- **M5 — Benchmark script changes.** Extend `local_benchmark_w_custom_api.py`:
  2-image input in `call_vlm_api`; change-detection judge prompt (partial credit
  vs `expected_changes`); negative-case handling for C5/C6; report grouping by
  part/category. *Review: code correctness on a few cases.* → **pause**
- **M6 — End-to-end run + report.** Run the full suite against the server; verify
  negative cases score correctly; emit HTML/JSON. *Review: final results.*

## Verification

- After M5, smoke-test: 1 single-image case + 1 two-image case + 1 no-change
  pair against the live server before the full M6 run.
- Sanity expectation: S2/S3 (OCR/numeric) score high (model's strength); C6
  no-change pairs should return ~no change.
- Spot-check 2–3 synthetic images vs their generator source to confirm ground truth.

---

## Open questions — RESOLVED

- ✅ Judge: **DeepSeek now, interchangeable later** via `--judge-model`.
- ✅ Image source: **all-synthetic via Pillow**, base **1920×1080**.
- ✅ Case count: **lean (~31)** for v1.
- ✅ App/scene mix: **login, terminal, Windows + Linux task manager, settings panel, text document, file manager**.
- ✅ Delta spec: ignore **caret blink + seconds ticking**; detect **notification toast + new command-line text + dashboard updates**.
- ✅ Schema Part 2: `images: [before, after]` + `expected_changes` (multi-image verified working on the server).

## Revisions — 2026-12-18 (judge, rubric, expected answers)

### Judge choice
Saved answers of 24 models were re-scored by 7 judges × 3 runs
(`multi_judge_rescore.py`). All judges ranked the models almost identically
(Spearman 0.96–0.99), but repeatability differed: GPT-5.4-mini gave the same score
on all 3 runs only 67% of the time; DeepSeek v4.1 flash 74%, GPT-6 Luna 79%,
Claude Haiku 5.5 75% (strictest, ~0.6 lower). Free Gemma looked cached and
occasionally flipped 10↔1. **Decision:** DeepSeek v4.1 flash, pinned to DeepInfra,
median of 3 runs — steady, cheap (~$0.05 per 1,000 calls) and closest to consensus.

### Strict rubric (`--strict-rubric`)
The standard rubric squeezed the top models into a ~0.6-point band. The strict
rubric adds hard caps: missing a key fact → max 7; missing the main fact → max 4;
one wrong/invented detail → max 5 (two → max 3); self-contradiction → 0–2; generic
answer → max 6; no-change tests: reporting any change → 0–2. Result: the #1–#10
gap widened from 0.61 to 0.94 with the ranking kept (Spearman 0.97); change-test
scores barely moved, single-image tests dropped ~1 point.

**Known weakness:** the judge never sees the screenshot, so a true detail missing
from the expected answer counts as invented. Fix used: list such details in the
expected answer as *"Also on screen (correct to mention, not required): …"*.

### Expected answers revised
| Test | Now (required facts; the rest is "correct to mention, not required") |
|---|---|
| S1-01 | username Administrator, password field filled and masked, a sign in button (title 'Welcome' optional) |
| S4-01 | notification 'New updates available' at the bottom of the Settings window, with a dismiss button |
| S5-01 | wget download of file.zip completed 100% (URL, filename, size, time, speed, timestamp optional) |

A first S5-01 rewrite that made all seven details required capped every concise
answer; making them optional fixed it (best answers 10, wrong state 3, contradictions 2).

### Insignificant-change rule added to C2 and C6
- **C2-03 was a bug:** the July 3 prompt rewrite changed "If there are no
  *meaningful* numeric/value changes" to "If no changes", so a clock tick became a
  correct literal answer to "What numeric or value changes occurred?" but scored 0.
- **C6** never had the rule by design (it relied on "meaningfully"). Streamy's
  prompt does include such a rule, so C6 now matches production.
- Effect (28 models, strict rubric): C2-03 average 4.3 → 6.8, C6-02 6.5 → 9.1;
  every Qwen3.5/3.6 model ≥4B now ignores the clock. Side effect: some small models
  (gemma-3-4b, Qwen3.5-2B, MiniCPM) produced new false alarms on C6-01 with the
  longer question.

---

## Changelog

- 2026-06-29 — Created. Locked recommended core (12 categories: S1–S5, C1–C7)
  from a 40-idea brainstorm; removed App Enumeration + Focused Window; defined
  schema, image strategy, scoring, workstreams.
- 2026-06-29 — Judge decision: **DeepSeek now, kept interchangeable** for a
  later upgrade via `--judge-model`; prompts stay model-agnostic. Exact-match
  scoring left open, not built now.
- 2026-06-29 — Image strategy locked: **all-synthetic via Pillow**, base
  **1920×1080**. Verified Pillow + fonts present, and **2-image input works** on
  the server.
- 2026-06-29 — Final design decisions: **lean ~31 cases**; scene mix = login,
  terminal, task manager (win+linux), settings, text doc, file manager; delta
  spec = ignore caret-blink/seconds-tick, detect toast/new-text/dashboard-update.
  All open questions **resolved**. Ready to build.
- 2026-06-29 — Restructured execution into **6 incremental milestones (M1–M6)**,
  each ending with a review pause, per user request.
- 2026-12-17 — Removed `expected_changes`; `grounded_answer` is the single expected
  answer. Rewrote C3-02, C4-01, C4-02 grounded answers.
- 2026-12-18 — Judge decision: DeepSeek v4.1 flash @DeepInfra, strict rubric, median
  of 3 (7-judge comparison). Revised S1-01, S4-01, S5-01 expected answers (optional
  details convention). Added Streamy's insignificant-change rule to C2 and C6
  questions (fixes C2-03). See "Revisions — 2026-12-18".
