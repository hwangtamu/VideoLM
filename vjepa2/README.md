# V-JEPA 2, explained (explainer video)

A 3Blue1Brown-style introduction to **V-JEPA 2** (Assran et al., Meta FAIR, 2025), made with [Manim Community](https://www.manim.community/). It is a companion to the frame-rate explainer in [`../explainer`](../explainer) and reuses its synthetic diver. The video covers four things: why V-JEPA 2 predicts in representation space rather than in pixels, how it is trained, what the frozen encoder can do, and how a small action-conditioned extension lets a robot arm plan by imagination. It runs about 4 minutes (4:12) at 1920×1080, 30 fps.

The rendered video is committed here as [`vjepa2.mp4`](vjepa2.mp4). Re-running `./render.sh` overwrites it.

**What is real and what is schematic.**
- Every number on screen comes from the V-JEPA 2 paper ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)), except the 65–80% pick-and-place range, which is from Meta's announcement ([blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)).
- The diver is the synthetic one from `../explainer/diver.py`.
- The robot arm is a two-link drawing.
- Its planner runs a real cross-entropy-method search, but over a toy world model: the "representation" of a scene is a fixed linear map of the gripper position, and candidate paths are kept above the table and within reach.
- The bar heights in the scaling scene are schematic, and are tagged as such.

## Story

| Scene | Idea |
|---|---|
| `V01_Hook` | The dive stops just before entry; you know what comes next. Predicting what you can't see is a test of understanding. V-JEPA 2 learns from over a million hours of video with no labels, then goes on to understand, predict and plan. |
| `V02_WhatToPredict` | Three possible futures: the same entry, with different splashes. A pixel predictor trained with squared error outputs their average, *argmin E‖ŷ − y‖² = E[y]*, which is a blur. An encoder can map all three close together ("the diver is in the water") and drop the unpredictable detail. This is the joint-embedding predictive architecture (JEPA). |
| `V03_Recipe` | Tokens are 16 × 16 patches, two frames deep. Large tubes are masked through every frame, since small holes would leak the answer from neighbouring frames. A context encoder reads the visible tokens and a predictor guesses the hidden tokens' representations. A target encoder (a moving average of the encoder, no gradients) supplies the answers. The loss is the L1 distance on hidden tokens only. The collapse trap (everything maps to one point), and what keeps it away in practice. |
| `V04_Scale` | Four scaling ingredients: data (about 2M → 22M videos and images), model (300M → 1B parameters), training (up to 252K iterations) and resolution. Together they add about +4 points on a six-benchmark average. Progressive resolution: most of training at 16 frames and 256 px, then a short cool-down at 64 frames and 384 px. |
| `V05_Understand` | A frozen encoder plus a small attentive probe: one learned query attends over all tokens. Something-Something v2, where motion decides the label: 77.3% top-1. Diving-48 is among the six benchmarks used to track progress. |
| `V06_PredictAnswer` | Action anticipation: name the action that starts one second after the clip ends. Epic-Kitchens-100: 39.7 recall@5, ahead of task-specific models. Connected to a language model through an adapter, it answers questions about video: PerceptionTest 84.0 and TempCompass 76.9 at the 8B scale, although the encoder saw no text in pretraining. |
| `V07_WorldModel` | V-JEPA 2-AC adds actions. The encoder stays frozen, and a new 300M-parameter block-causal predictor maps *(z_t, a_t) → ẑ_{t+1}*. It is trained on under 62 hours of DROID robot video with no rewards or task labels, using both teacher-forced and multi-step rollout losses. |
| `V08_Plan` | Planning by imagination. A goal image becomes a point in representation space. The planner samples action sequences, rolls each out with the predictor, and scores it by the L1 energy *E = ‖ẑ_T − z_goal‖₁*. The cross-entropy method keeps the best few and resamples around them. The robot executes only the first action, then replans (receding horizon). Sub-goal images handle longer tasks like pick-and-place. Zero-shot, in two labs, it achieves 65–80% pick-and-place success, far above a behavior-cloning baseline. |
| `V09_Limits` | What it can't do yet: it is sensitive to camera position (the action axes are inferred from one view), long horizons are hard (errors compound and the search space explodes), and goals are images rather than language. |
| `V10_Recap` | Five takeaways, and the tagline "Learn the world by predicting what you can't see." |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover; regenerate it with `./make_narration.sh` after editing captions.

## Facts and where they come from

| On screen | Source |
|---|---|
| Over 1M hours of video, no labels; SSv2 77.3 top-1; EK100 anticipation 39.7 recall@5; PerceptionTest 84.0 and TempCompass 76.9 at 8B; V-JEPA 2-AC trained on under 62 hours of DROID video; zero-shot on Franka arms in two labs with no task-specific data, training or reward | Abstract of [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 2 × 16 × 16 tubelet tokens; multi-block (tube) masking; L1 loss in representation space; EMA target encoder with stop-gradient | V-JEPA ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471)), kept in V-JEPA 2 |
| Scaling ingredients (data, ViT-L → ViT-g, 252K iterations, progressive resolution with a 64-frame, 384 px cool-down) and the roughly +4-point six-task average | V-JEPA 2 paper, scaling section |
| 300M-parameter block-causal action-conditioned predictor; teacher-forcing and rollout losses; CEM planning on an L1 goal energy; receding horizon; visual sub-goals for pick-and-place | V-JEPA 2 paper, V-JEPA 2-AC sections |
| 65–80% pick-and-place success | Meta's [V-JEPA 2 announcement](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/); the paper's comparison with Octo (a behavior-cloning policy) shows the baseline far lower |
| Limitations: camera sensitivity, long-horizon planning, image goals | V-JEPA 2 paper, limitations discussion |

## Rendering

The requirements are the same as for `../explainer`: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo, the CMU Serif font and ffmpeg. See [`../explainer/README.md`](../explainer/README.md#rendering) for the install commands. The diver is imported from `../explainer/diver.py`, so keep the two folders side by side.

Render everything (4 scenes in parallel; a scene that collides with another in Manim's LaTeX cache is retried on its own), which writes `vjepa2.mp4`:

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql vjepa2.py V08_Plan
```

`style.py` holds the shared look: colours, the caption system (`Explainer.say`) and the narration log.

## Credits

- M. Assran, A. Bardes, D. Fan, Q. Garrido, R. Howes, et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", arXiv:2506.09985, 2025.
- A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran and N. Ballas, "Revisiting Feature Prediction for Learning Visual Representations from Video" (V-JEPA), 2024.
- Y. LeCun, "A Path Towards Autonomous Machine Intelligence", 2022 (JEPA).
- Robot data: DROID (A. Khazatsky et al., 2024). Benchmarks: Something-Something v2, Diving-48, Epic-Kitchens-100, PerceptionTest, TempCompass.
