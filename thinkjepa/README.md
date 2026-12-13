# ThinkJEPA, explained (explainer video)

A 3Blue1Brown-style introduction to **ThinkJEPA**, from "ThinkJEPA: Empowering Latent World Models with Large Vision–Language Reasoning Models" (Haichao Zhang, Yijiang Li, Shwai He, Tushar Nagarajan, Mingfei Chen, Jianglin Lu, Ang Li and Yun Fu, [arXiv:2603.22281](https://arxiv.org/abs/2603.22281)). It is made with [Manim Community](https://www.manim.community/) and uses a light theme. The video covers:

- what a latent world model like V-JEPA 2 predicts, and the two blind spots the paper names: a short temporal window and weak semantic grounding;
- why a vision-language model (VLM) can't simply take over as the predictor (compute, the language bottleneck, forgetting), and the numbers behind that;
- dual-temporal sampling: a short dense window for the JEPA branch, and a few frames spread over the whole clip for the VLM "thinker";
- the architecture: a frozen, cached Qwen3-VL (Thinking) guiding a V-JEPA predictor;
- the pyramid: reading eight VLM layers plus the vision tokens, and the ablations behind that choice;
- FiLM, the way the guidance enters each predictor block;
- results on EgoDex, EgoExo4D, BAIR and Physion, and recursive rollout to longer horizons;
- a close reading of the tables;
- a recap.

It runs about 9 minutes (8:57) at 1920×1080, 30 fps.

The rendered video is committed here as [`thinkjepa.mp4`](thinkjepa.mp4). Re-running `./render.sh` overwrites it.

**What is real and what is schematic.**
- Every number on screen comes from the paper's current arXiv version (v2), as listed below.
- The hand-and-mug scenes in the first two scenes are illustrations, not data. So is the VLM's caption in scene 3 ("A person reaches for the mug to pick it up").
- The frame strips in the sampling scene are schematic: the paper uses 64-frame clips split 32/32 between past and future, while the strip shows 29 observed and 7 future frames. The frames-per-second vs time-span budget curve is illustrative. Both are tagged that way on screen.
- The pyramid grid draws the 480 encoding tokens and 15 autoregressive tokens as 12 and 4 columns. The FiLM bars (8 channels, the γ and β values) are made-up numbers that show the operation, and are tagged "illustrative values".
- The three-panel trajectory picture in the rollout scene is a schematic of what the authors describe in Fig. 2 (V-JEPA's forecasts collapsing in time, a phantom hand from the VLM-only model, smooth progression from ThinkJEPA). It is not real model output and is tagged that way.
- One inconsistency in the paper is shown rather than smoothed over. Tables 1 and 5 both give ThinkJEPA an EgoDex ADE of 0.061, but they report different latent feature distances: 74.032 in Table 1 (better than no thinker's 74.223) and 74.747 in Table 5 (worse). The paper reports no seeds or error bars.

## Story

| Scene | Idea |
|---|---|
| `T01_Hook` | A hand reaches toward a mug. Predicting where each finger will be takes two kinds of foresight. Dynamics (this speed, this direction, smooth motion) needs many closely spaced frames. Meaning (that is a mug, this is a reach to grasp it) needs a long view of the event and knowledge about the world. Today's video world models and VLMs are each good at one of these; ThinkJEPA makes them work together. |
| `T02_LatentWM` | A latent world model in the style of V-JEPA 2 encodes frames into latents and predicts the latents of future frames, never pixels. Its predictor sees only a short, dense window, so it extrapolates locally. Its self-supervised features capture how things move but not what they are. The paper calls these limits a *limited temporal perspective* and *weak semantic grounding*. |
| `T03_WhyNotVLM` | VLMs have the opposite profile: a few frames across the whole clip, read with broad world knowledge. The paper gives three reasons not to make one the predictor. Quadratic attention cost forces sparse frames. Language-shaped outputs squeeze out contact points and precise trajectories. Adapting a big VLM to a small dataset risks catastrophic forgetting. Prompted directly, Qwen3-VL (Thinking) is off by 10.855 m on average, and its outputs often fail to parse. Even with a trained head on its features it scores 0.142 m, twice the 0.071 m of a plain V-JEPA predictor. So the VLM should be a thinker that guides the predictor. |
| `T04_TwoClocks` | Dual-temporal sampling. The JEPA branch gets a contiguous window of consecutive frames (Eq. 2) to catch fast motion and contact. The thinker gets frames spaced evenly over the whole observation (Eq. 1) to see how the event unfolds. Under a fixed frame budget, a single rate trades span for density. Two samplers take one end each, which resolves the trade-off from the [frame-rate video](../explainer). Both branches see only observed frames. |
| `T05_Architecture` | Fig. 1, redrawn. Along the bottom runs a V-JEPA pipeline: encode the dense frames, then predict future latents with the predictor blocks. Along the top, Qwen3-VL (Thinking) reads the sparse frames and a general summarization prompt. Pyramid extraction turns its internal states into guidance φ(v_u), which FiLM injects into every predictor block. Predicted latents are appended to the past ones, and a small head regresses 32 future steps × 52 hand joints in 3D. Eq. 5 is the whole model in one line. The thinker is frozen, and its features are computed once and cached. |
| `T06_Pyramid` | Final-layer VLM states are shaped toward predicting the next word, while intermediate layers keep more visual detail. ThinkJEPA taps layers 0, 4, 8, 12, 16, 20, 24 and 27 plus the vision encoder's tokens, at 480 encoding-token positions and 15 autoregressive-token positions. Everything is pooled, projected to the predictor's width and mapped to per-block FiLM parameters by small MLPs. The ablations are stark: every partial variant (one token type, one depth, or no dual sampling) scores 0.128, worse than no thinker at 0.071. VLM tokens alone, without the JEPA, score 0.142–0.143. Only the full pyramid reaches 0.061. |
| `T07_FiLM` | Feature-wise linear modulation (Eq. 6): for predictor block ℓ, the guidance produces a scale γ_ℓ and a shift β_ℓ, and every channel becomes γ_ℓ ⊙ z + β_ℓ. Each of the 12 predictor blocks gets its own pair, computed per video. The thinker adds no tokens to the predictor's sequence, so the output is still an ordinary V-JEPA latent. In the appendix, FiLM, cross-attention and AdaLN score 0.0706, 0.0707 and 0.0708. |
| `T08_Results` | EgoDex: average joint error 0.142 / 0.071 / 0.061 m for VLM-only / V-JEPA / ThinkJEPA; joints within 5 cm 8.4% / 47.1% / 59.6%. EgoExo4D is much harder: 0.661 / 0.659 / 0.622 m, and 3.8% / 7.4% / 17.1%. Against the six trajectory predictors of the EgoDex benchmark, the best is decoder-only behaviour cloning at 0.0767. BAIR robot pushing, latent distance after a 3-block rollout: persistence 86.4, DINO-WM 71.7, V-JEPA predictor 68.7, ThinkJEPA 67.0. Physion contact prediction: DINO-WM 64.8%, V-JEPA observed-only 73.8%, V-JEPA predictor 74.1%, ThinkJEPA 75.4%. The gains are consistent but small. |
| `T09_Rollout` | Recursive rollout (Eqs. 3–4): predicted latents become the next step's past, so errors compound. In four-step windows out to 32 steps, the VLM alone goes from 0.140 to 0.819, 1.375 and 1.026. V-JEPA scores 0.121 / 0.126 / 0.134 / 0.142 and ThinkJEPA 0.071 / 0.078 / 0.092 / 0.111, so its lead shrinks from 0.050 to 0.031. Then a schematic of Fig. 2: V-JEPA's points pile up in time, the VLM-only model invents a phantom hand, and ThinkJEPA's points move smoothly from early to late. |
| `T10_FinePrint` | Every EgoDex ADE in the paper on one axis. The full design sits alone at 0.061. No thinker (0.071) and eight controlled appendix variants (0.069–0.073) form one cluster. The five partial thinkers sit at 0.128, VLM-feature-only models at 0.142–0.143, and the prompted VLM at 10.855, past an axis break. A cliff this sharp deserves replication. Latent quality on EgoDex is mixed: feature distance improves with the thinker in Table 1 but worsens in Table 5. On EgoExo4D it improves clearly (89.2 → 79.7). No seeds or error bars are reported, so the BAIR and Physion differences deserve caution. |
| `T11_Recap` | The authors' metaphor (Appendix I): a cortex-like VLM for meaning, guiding a cerebellum-like JEPA for fine motion. Four takeaways: a thinker, not a predictor; a long sparse view for the VLM and a short dense one for the JEPA; read many depths, not just the last layer; inject by modulation so the latent interface stays intact. The authors' next steps: closed-loop planning, broader generalization, and longer videos with more adaptive temporal guidance. End card with the paper, project page and code. |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover. Regenerate it with `./make_narration.sh` after editing captions.

Every caption stays on screen long enough to be read aloud at about 155 words per minute. `Explainer.hold()` in `style.py` pauses before the next caption whenever the animation is shorter than the line.

## Facts and where they come from

All references are to [arXiv:2603.22281v2](https://arxiv.org/abs/2603.22281). ADE and FDE are in metres; Acc is the share of predicted joint positions within 0.05 m of the truth (Appendix A.2).

| On screen | Source |
|---|---|
| The two limits of latent world models: limited temporal perspective, weak semantic grounding | Section 1 |
| Why a VLM is a poor dense predictor: quadratic attention cost and sparse frames, the language-output bottleneck, catastrophic forgetting | Section 1 |
| Prompted Qwen3-VL (Thinking): ADE 10.855, FDE 10.927, Acc 0; poor parsing success | Table 12, Appendix G |
| Dual-temporal sampling: uniform indices for the thinker (Eq. 1), a contiguous dense window for the JEPA (Eq. 2); observed frames only | Section 3.2 |
| The architecture, the general summarization prompt, and the one-line model (Eq. 5) | Fig. 1, Sections 3.1 and 3.3 |
| Qwen3-VL (Thinking) as the thinker, with its intermediate features cached. The paper says "cached"; the video's "frozen" follows from that, since cached features are not trained | Sections 3.1–3.2, Appendix B.2, Table 13 |
| Pyramid layers {0, 4, 8, 12, 16, 20, 24, 27} plus ViT tokens; 480 encoding tokens and 15 AR tokens; pooled, projected and mapped to per-block FiLM parameters by MLP adapters | Section 3.3, Appendix B.2, Table 13 |
| Predictor depth 12 (width 384, 6 heads); output 32 × 52 × 3 | Table 13, Appendix B.3–B.4 |
| FiLM(z; γ_ℓ, β_ℓ) = γ_ℓ ⊙ z + β_ℓ | Eq. 6, Section 3.3 |
| FiLM 0.0706, cross-attention 0.0707, AdaLN 0.0708 ADE; FiLM as the lighter default | Table 10, Appendix E, Appendix F.4 |
| Ablations: encoding or AR tokens + predictor 0.128, no dual-temporal sampling 0.128, no thinker 0.071, encoding-only 0.143, AR-only 0.142; last layer 0.128, middle layer 0.128; full model 0.061 | Tables 5 and 6 |
| EgoDex and EgoExo4D ADE and Acc for Qwen3-VL Thinking, V-JEPA predictor and ThinkJEPA; latent FD 74.223 → 74.032 (EgoDex) and 89.244 → 79.654 (EgoExo4D) | Table 1 |
| EgoDex trajectory baselines: decoder-only / encoder-decoder with behaviour cloning (0.0767 / 0.0774), DDPM (0.1148 / 0.1272) and flow matching (0.1527 / 0.1736) | Table 2 |
| BAIR: persistence 86.385, DINO-WM 71.720, V-JEPA predictor 68.711, ThinkJEPA 67.049 (feature distance after a 3-block rollout) | Table 3 |
| Physion contact accuracy: DINO-WM 0.648, V-JEPA observed-only 0.738, V-JEPA predictor 0.741, ThinkJEPA 0.754 | Table 4 |
| Recursive rollout (Eqs. 3–4) and ADE at H = 4, 8, 16, 32 | Section 3.3, Table 7, Appendix B.9 |
| Collapsed-in-time V-JEPA forecasts, the VLM-only phantom hand, ThinkJEPA's smooth progression | Fig. 2 and Section 4.2 (shown as a schematic) |
| Eight controlled appendix variants: prompt + video conditioning 0.069; temporal stride 1 and 2, 0.071 and 0.073; FiLM / cross-attention / AdaLN 0.0706 / 0.0707 / 0.0708; direct visual conditioning 0.071; dropping deepstack tokens 0.072 | Tables 8–11 |
| ThinkJEPA's EgoDex latent FD of 74.747 in the ablation table, against 74.032 in the main table | Tables 5 and 6 vs Table 1 |
| Cortex-like VLM and cerebellum-like JEPA; future directions | Appendix I |

## Rendering

The requirements are the same as for `../explainer`: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo, the CMU Serif font and ffmpeg. See [`../explainer/README.md`](../explainer/README.md#rendering) for the install commands. NumPy is the only other dependency.

Render everything, 4 scenes in parallel, which writes `thinkjepa.mp4`. A scene that collides with another in Manim's LaTeX cache is retried on its own.

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql thinkjepa.py T04_TwoClocks
```

`style.py` holds the shared look: the light palette, the caption system (`Explainer.say`), the narration hold and the narration log.

## Credits

- H. Zhang, Y. Li, S. He, T. Nagarajan, M. Chen, J. Lu, A. Li and Y. Fu, "ThinkJEPA: Empowering Latent World Models with Large Vision–Language Reasoning Models", arXiv:2603.22281, 2026. Project page: [zhanghaichao.xyz/ThinkJEPA](https://www.zhanghaichao.xyz/ThinkJEPA/). Code: [github.com/Hai-chao-Zhang/ThinkJEPA](https://github.com/Hai-chao-Zhang/ThinkJEPA).
- Models, datasets and baselines named on screen, as cited in the paper: V-JEPA 2, Qwen3-VL, EgoDex, EgoExo4D, BAIR robot pushing, Physion, DINO-WM, FiLM, AdaLN, and the EgoDex benchmark's behaviour-cloning, DDPM and flow-matching predictors.
- Related videos in this repository: [V-JEPA 2, explained](../vjepa2) and [Is a higher frame rate always better?](../explainer).
