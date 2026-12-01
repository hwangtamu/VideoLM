# Is a higher frame rate always better? (explainer video)

A 3Blue1Brown-style animated explainer, made with [Manim Community](https://www.manim.community/). It explains the gains and losses of pushing a video-language model's input frame rate up, and why adaptive frame sampling is a better use of a fixed token budget. It runs about 8 minutes (8:15) at 1920×1080, 30 fps.

The rendered video is committed here as [`fps_explainer.mp4`](fps_explainer.mp4). Re-running `./render.sh` overwrites it.

The argument is built from first principles. No benchmark numbers from papers appear on screen. Every quantity comes from basic physics or from the toy diver model in `diver.py`.

## Story

The video runs in three parts: the problem, three lenses on why extra frames can make answers worse, and the fix.

| Scene | Idea |
|---|---|
| **The problem** | |
| `S01_Hook` | A dive, in real time and in slow motion. In Diving48 the label (take-off, somersaults, twists, position) describes motion, so one frame can't give the class. |
| `S02_Budget` | A model sees sampled frames cut into tokens, under a fixed budget, *N = f × T × n ≤ B*. Doubling the frame rate halves either the detail per frame or the time covered. |
| `S03_Aliasing` | What a higher frame rate buys. At 2 fps the flight is three poses; at 12 fps every quarter turn is visible. The wagon-wheel effect: 4 fps makes a backward spin look forward, 3 fps freezes it. The Nyquist rule *f_sample > 2 f_spin*, plus the fall time from 10 m, gives more than 6 fps, and about 12 to follow the spin. |
| `S04_Uneven` | Information is uneven in time. The frame rate each moment needs, against constant 12 fps (about 72 frames paid for, about 25 needed) and constant 2 fps (aliased flight). Waste = peak rate ÷ average need, which grows as the action gets rarer. |
| `S05_Cost` | Compute grows with *f* and attention with *N²*. Then a roadmap of the three lenses. |
| **Three lenses** | |
| `S06_Redundancy` | Lens 1, redundancy: how much new information each frame carries. A frame adds only what changed since the last one, so information captured levels off at what the clip contains (the same 25 frames' worth) while cost grows as *f T*. Codecs spend bits on change; a uniform sampler spends the same tokens on every frame. |
| `S07_Bottleneck` | Lens 2, the bottleneck: how much information about the answer gets through. What counts depends on the question. Sampling keeps only *B* tokens, so the goal is *max I(Z; Y \| Q)*, not *max I(Z; X)*. |
| `S08_Fano` | Lens 2, continued. Data-processing inequality: *H(Y) ≥ I(X; Y) ≥ I(Z; Y) ≥ I(Ŷ; Y)*, so what the sampler drops no model can recover. Fano's inequality turns the bits still unknown into an error floor: naming one of 48 dives takes about 5.6 bits, and leaving 3 unknown means at least 37% error for any model. Adding frames never raises the floor; under a fixed budget, where frames go decides it. |
| `S09_Dilution` | Lens 3, attention dilution: how much of that information a model can use. The event's share of attention is *m = k e^Δ / (k e^Δ + N − k)*. A uniform frame-rate increase leaves it unchanged and only lengthens the context; a longer video under the same budget shrinks it. Holding the share needs logit gaps that grow like log *N*, and past training lengths attention flattens (context rot). Near-duplicate frames add up and pull the output toward the background. Fano bounds the best case; dilution is why real models fall short of it. |
| **The fix** | |
| `S10_Allocation` | Importance = how fast the picture changes (Lens 1) × relevance to the question (Lens 2). With a fixed budget the ideal allocation is water-filling: frames go where the next one is worth most, until that value is equal everywhere. |
| `S11_Adaptive` | A cheap way to pour: add up importance over time and place one frame at each equal share (inverse transform sampling). Same 16 frames: uniform puts 4 in the air, adaptive puts 15. |
| `S12_Guardrails` | Keep a uniform floor. Sample clips, not lone frames. Timestamp every frame. Score cheaply, and in a way that understands time words. |
| `S13_Recap` | A higher frame rate helps only where the video changes fast; beyond that frames are redundant; what the budget keeps caps accuracy and dilution keeps models below the cap; so spend frames by importance. Not more frames. Better-placed frames. |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover; regenerate it with `./make_narration.sh` after editing captions.

## The diver

The example is a synthetic dive of a Diving48-style class, "Back, 3½ somersaults, no twist, tuck", from a 10 m platform (`diver.py`):

- A jointed stick figure with keyframed poses: stand, arm swing, crouch, take-off, tuck, kick-out, entry.
- Spin follows conservation of angular momentum (ω ∝ 1/I), normalised to 3½ turns. That gives about 3 turns per second while tucked.
- The flight is ballistic, timed so the fingertips reach the water at entry.
- A follow camera produces the thumbnails a model would see. `pixel_frame` box-filters a frame into a grid of "tokens".
- "Frames per second needed" is about 4 × spin rate (a frame every quarter turn). Limb motion, the splash and a small floor for stillness are added on top.

Synthetic footage was a deliberate choice: the rotation rate and timing are known exactly, which the aliasing demo depends on. It also avoids redistributing dataset frames. If you have Diving48 locally, you can open the video with a real clip:

```bash
DIVING48_CLIP=/path/to/Diving48/rgb/<clip>.mp4 ./render.sh
```

## Rendering

Requirements: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo development headers, the CMU Serif font and ffmpeg. On Debian or Ubuntu:

```bash
sudo apt-get install libpango1.0-dev libcairo2-dev pkg-config ffmpeg fonts-cmu \
    texlive-latex-base texlive-latex-recommended texlive-latex-extra \
    texlive-fonts-recommended texlive-science dvisvgm cm-super
pip install manim
```

Render everything (4 scenes in parallel; a scene that collides with another in Manim's LaTeX cache is retried on its own), which writes `fps_explainer.mp4`:

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql fps_explainer.py S03_Aliasing
```

## Credits

- Diving example in the style of Diving48: Y. Li, Y. Li and N. Vasconcelos, "RESOUND: Towards Action Recognition without Representation Bias", ECCV 2018.
- Lenses: the data-processing and Fano inequalities (standard information theory); the information bottleneck (N. Tishby, F. Pereira and W. Bialek, 1999); usable information (Y. Xu et al., "A Theory of Usable Information Under Computational Constraints", ICLR 2020); attention fading and log-length scaling (Scalable-Softmax, Nakanishi 2025); and context rot (Chroma, 2025).
- The ideas are distilled from work on frame and token allocation (Apollo, Opt-Visor), high-frame-rate video LLMs (F-16, MotionBench) and adaptive frame selection (AKS, BOLT, F2C, LoHi, KFS-Bench).
