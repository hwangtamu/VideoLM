# Sampling-rate experiments on Diving48 (plan)

The explainer video (`explainer/`) argues from theory and a toy model. This plan tests its claims on real clips and real models:
- three effects of frame rate: redundancy (acquisition), the token bottleneck (preservation) and attention dilution (utilization);
- the adaptive-sampling fix.

**None of this has been run yet.** It needs a GPU machine with Diving48 and the model weights; neither was reachable from the environment that made the video.

## Setup

- **Data:** Diving48 V2 annotations (train/test JSON plus the vocabulary file), with the test split for final numbers. Use a fixed subset of about 500 test clips for sweeps, and report the full split for the main curves.
- **Tasks:**
  - **T1:** 48-way dive classification, posed as multiple choice over the label strings. Also report per-attribute accuracy: take-off, somersaults, twists, position.
  - **T2:** somersault count. This task depends on motion and is the most exposed to aliasing.
- **Models:** at least two architectures that handle time differently. For example, Qwen2.5-VL-7B (dynamic frame rate, time-aligned positions) and InternVL3-8B or LLaVA-OneVision-7B (fixed frame counts). Run zero-shot with greedy decoding and identical prompts.
- **Log for every run:** accuracy with a 95% bootstrap interval, visual tokens, context length, latency and peak memory.
- **Fano check:** compute H(Y) from the empirical class prior. log₂ 48 only applies if the classes are balanced.

## E1. Accuracy vs. frame rate

Use frame rates f ∈ {0.5, 1, 2, 4, 8, 16} fps, capped at each clip's native rate.

- **E1a, fixed tokens per frame:** fixed resolution, so total tokens grow with f.
- **E1b, fixed total budget B** (for example 2k, 4k and 8k visual tokens): tokens per frame = B / (f · T).

**Predictions:**
- E1a rises, then levels off (redundancy). It may fall once inputs exceed the model's training lengths (attention fading, context rot).
- E1b peaks at an intermediate f, because past that point frames get too coarse (the bottleneck).
- T2 needs a higher f than T1.

## E2. Real vs. duplicated frames

Compare at matched token counts N:

1. real frames at rate f;
2. frames at f/2, each shown twice: the same N, with no new temporal information;
3. real frames at f/2, padded to N with irrelevant frames, for example pre-dive frames from other clips.

**How to read it:**
- (1) − (2) is the value of new temporal information.
- (2) minus the plain f/2 run is the effect of extra tokens alone.
- (3) varies the evidence fraction p = k/N directly. If attention dilution matters, accuracy should fall as p falls.

## E3. Fixed frame rate, varying token budget

Fix f (for example 4 fps) and vary tokens per frame through resolution or pooling. This tests whether per-frame detail is the binding constraint. Together with E1b, it maps accuracy over frame rate × tokens per frame at a fixed budget.

## E4. Uniform vs. adaptive sampling

Use matched budgets and frame counts N ∈ {8, 16, 32}. Compare these samplers:

- uniform sampling;
- adaptive sampling: importance = low-resolution frame difference × CLIP/SigLIP similarity to the question, then inverse-CDF sampling;
- adaptive with a uniform floor, λ ∈ {0.1, 0.3};
- adaptive with clips (bursts of 3 consecutive frames);
- adaptive with timestamps in the prompt;
- greedy marginal gain, an approximation of U(t | S, Q) using a small model's predictive entropy, as a stronger but costlier reference.

Remove one guardrail at a time to measure each. Report results per task and per clip length.

## Mechanism probe (open-weight models)

Measure the attention mass from answer tokens to flight-frame tokens, averaged over layers and heads, under E1a and E2(3). Relate it to p and to accuracy.

The single-head model in the video predicts that this mass depends on p and on how separable the evidence is (Δ), not on the context length N alone. Under a fixed budget, Δ may fall as tokens get coarser.

## Deliverables

- Accuracy vs. frame rate curves for E1a and E1b, per model and task. These replace the hypothesis curves in scene `S13_Evidence`.
- A bar chart for E2 that separates new information from extra tokens.
- Accuracy vs. budget for every E4 sampler.
- Attention mass vs. p, for the mechanism probe.
