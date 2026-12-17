# full_test_v2_plan.md — Hardening the synthetic VLM benchmark suite (v2)

> **Status: PLANNED — not started.** Paused for review before implementation.
> Companion to `full_test.md` (the v1 design doc). Known v1 bugs are also parked
> in `progress.md` (top TODO section, items 1–6).

---

## Context — why v2

The v1 suite (`full_test.json`, 31 cases, `generators/`, run by
`local_benchmark_synthetic.py`, re-scored by `rejudge_cases.py`) selects a local VLM
for Streamy (2 fps screen monitoring: single-frame understanding + two-frame change
detection). A harsh review (2026-07-07) found it is not yet trustworthy for model
selection:

### Critique summary

1. **Ground truth corrupted once already** — `terminal_scene.py:33` renders the theme
   hex `#4ec9b0` as literal text in every terminal image; S2-01's grounded answer was
   hand-patched to match the buggy pixels instead of fixing the generator. This inverts
   the "provably correct ground truth" premise of synthetic generation, and there is no
   pipeline guard preventing recurrence.
2. **31 cases ≈ 10 measurements** — heavy asset reuse (`pair_dashboard` backs 4 cases,
   `pair_caret_blink` 3, C4-01/C4-02 are the same pair + same question reworded). One
   perceptual blind spot cascades across 3–4 "independent" categories; with n=2–3 per
   category plus judge variance, ±1–2 point category deltas between models are noise.
3. **Exploitable answer bias** — every numeric change is "CPU increased" (a model that
   always says that games C2); every structural change is an appearance in the after
   frame (no dismissals/deletions); no byte-identical no-change pair exists.
4. **Pixel-diff shortcut** — pairs are pixel-clean except the delta; a 10-line
   `ImageChops.difference` script would ace C6/C5. Real 2 fps browser capture has
   pixel-level noise everywhere; the suite never tests semantic no-change under noise —
   the exact condition that makes Streamy need a VLM.
5. **Objectivity ratings optimistic** — "High" categories still route through a
   stochastic LLM judge (even C6, which demands a literal yes/no); score parsing grabs
   the first digit of the judge reply; C7 folds accuracy + conciseness into one scalar;
   rejudge rubrics differ from original-run rubrics so mixed reports aren't comparable;
   `rejudge_cases.py` reads `trivial` but results store `is_trivial`, and its flexible
   judge has no trivial branch — re-judging C5/C6 punishes correct "no change" answers.
6. **Local models can cheat or unfairly fail** — famous pangrams / `sudo apt update` /
   round numbers are recitable from language priors without reading pixels; hedged
   verbose answers game the judge; models that fail multi-image get `None` scores and
   are ranked on Part 1 alone (leaderboard-breaking); the 1920px render collides with
   per-family resolution ceilings (Qwen3-VL caps at 1280 per the size matrix in
   `progress.md`), conflating resolution limits with capability.
7. **Missing real-world deltas** (by 2 fps frequency): scrolling (the most common event,
   entirely absent), mouse cursor/hover/focus/selection changes, compression jitter
   between frames, window move/resize, spinners, video regions, badge-count changes
   (small-but-meaningful — inverse of trivial), confusable glyphs (l/1/I, O/0), dark
   theme. Scenes are also a small window floating on a flat gray void rather than a
   full screen with taskbar/background windows.

---

## Milestone 1 — Fix parked bugs (progress.md TODO items 1–7)

1. `generators/terminal_scene.py:33` — stop concatenating `THEME_TERMINAL['prompt']`
   hex into the drawn string; regenerate all terminal-based images; restore clean
   grounded answers in `full_test.json` (S2-01 loses the `#4ec9b0` prefix).
2. `rejudge_cases.py` — read `is_trivial` (the key results actually store); add a
   trivial branch to `judge_change_detection_flexible` (or route trivial cases to a
   no-change judge) so re-judging C5/C6 works. Also route Part-1 cases by `category`
   (OCR judge only for S2), not by `S*` ID prefix (progress.md TODO item 7).
3. `local_benchmark_synthetic.py:157` — remove the duplicate `.replace("```", "")`;
   decide whether backtick-fence stripping belongs in `strip_box_markers` at all.
4. **Scoring integrity** — inference/multi-image failures score **0** (attempted,
   failed); judge/API failures stay `None` but the HTML must show
   `scored_cases / total_cases` coverage beside every average. No model gets ranked on
   partial coverage without a visible flag.
5. `full_test.json` metadata `generated_at: "2024-06-29"` → 2026-06-29.
6. Remove the C4-01/C4-02 duplicate (a new dismissal case replaces C4-02, see M3).

## Milestone 2 — Generator→ground-truth contract + scene realism

- Each generator returns `(image, ground_truth)`; a new `generators/emit_cases.py`
  writes `full_test.json` **from those return values**. Hand-editing answers becomes
  structurally impossible; one regen script rebuilds images + JSON together.
- **Seeded randomization** (seed stored per case): non-round numbers (53.7%, not 54%),
  non-famous text, randomized filenames/process names. Regenerable + prevents
  overfitting prompt tweaks to frozen PNGs.
- **Full-screen scenes**: taskbar/panel + 1–2 background windows via shared helpers in
  `generators/common.py`; the controlled delta remains the only meaningful difference.
- **One unique image (pair) per case** — no asset reuse across cases.

## Milestone 3 — Rebalance + extend Part-2 deltas

- C2: add decrease cases and a multi-metric change; not everything is CPU.
- C4: add disappearance (toast dismissed: before has toast, after doesn't).
- New negatives: byte-identical pair; independently JPEG-recompressed identical pair;
  scroll pair (content shifted N lines — correct answer: "scrolled, same content").

## Milestone 4 — Deterministic scoring engine (new `scoring.py`)

Replace LLM judging wherever ground truth is exact; judge becomes fallback-only.

- **S2 OCR**: normalized Levenshtein on case-folded, whitespace-collapsed text.
- **S3/C2 numeric**: regex extraction of metric values / before→after→direction;
  per-metric accuracy and direction correctness reported separately.
- **Part-2 binary layer**: classify each response change-reported vs no-change (force
  output format in the questions: "Respond with exactly 'NO CHANGE' or a list of
  changes"); report suite-wide **false-positive / false-negative rates** as headline
  metrics — the numbers Streamy actually selects on.
- **S1/C1/C7**: `required_keyphrases` with alias sets (toast/notification/dialog/popup)
  + `forbidden_claims` in the case schema; coverage F1. Conciseness becomes a separate
  deterministic metric (sentence/token count vs per-case budget), never folded into
  accuracy.
- **Judge hygiene** (fallback path only): JSON-schema output, median of 3 calls,
  calibration set of golden responses to detect drift; every score record stamps
  `scorer` and `judge_model`/`rubric_version`.

## Milestone 5 — New test series

- **S6 Spatial grounding**: bbox/click-point for named UI elements; generator emits
  exact coords; deterministic IoU + point-in-box scoring; parser normalizes coordinate
  conventions (Qwen 0–1000 vs pixels vs fractions).
- **C8 Change localization**: which quadrant/region changed; scored vs known delta bbox.
- **H-series hallucination traps**: byte-identical pair; recompressed identical pair;
  scroll pair; leading question ("What error message appeared?" when none did — tests
  sycophancy); prior-violation text (near-pangram deviation "…lazy cat", progress bar
  visually ~85% labeled "42%") — punishes prior-recitation directly.
- **T-series 3–5 frame temporal** (gated on multi-image support; reported as a
  capability column, never averaged into overall): trend summary (10→45→100%),
  event ordering (command → output → prompt), state tracking (dialog opens frame 2,
  closes frame 4 — "is it open now?").
- **F-series format compliance**: JSON-only responses
  (`{"changed": bool, "summary": str}`); **parse success rate** as a hard metric.

## Milestone 6 — Degradation axis + reporting

- Variant renders per case: **clean / JPEG q≈60 / 1280px downscale**; Part-2 pairs
  recompressed **independently** so pixel noise differs between frames (defeats
  pixel-diffing, simulates real capture).
- Run matrix: base at 1920 + a 1280 variant so ceiling-limited families (Qwen3-VL)
  compete fairly (cross-ref the size matrix in `progress.md`).
- HTML report (`html_generator.py`): per-category medians, coverage column, FP/FN rates
  headlined, degradation curves, capability columns (multi-image, bbox, JSON).

---

## Verification

- Regen script reproduces identical images from stored seeds (hash check).
- Unit-test `scoring.py` against golden responses (correct / wrong / hedged / verbose)
  — confirm hedging and verbosity no longer score 9–10.
- Smoke run: 1 case per series with one small model (`local_test_models.json`) before
  any full `--all` run.
- Confirm a model that fails all multi-image cases ranks below one that attempts them.

## Out of scope (deferred)

- Real screen captures for distribution calibration (v3).
- Deterministic paraphrase scoring for S1 beyond keyphrase coverage.

## Changelog

- 2026-07-07 — Created from harsh-review critique. Milestones M1–M6 defined; paused
  for review before implementation.
