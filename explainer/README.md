# Is a higher frame rate always better? (explainer video)

A 3Blue1Brown-style animated explainer, made with [Manim Community](https://www.manim.community/). It explains the gains and losses of pushing a video-language model's input frame rate up, and why adaptive frame sampling is a better use of a fixed token budget. It runs about 8 minutes at 1920×1080, 30 fps.

The rendered video is committed here as [`fps_explainer.mp4`](fps_explainer.mp4). Re-running `./render.sh` overwrites it.

The argument is built from first principles. No benchmark numbers from papers appear on screen. Every quantity comes from basic physics or from the toy diver model in `diver.py`.

## Story

| Scene | Idea |
|---|---|
| `S1_Hook` | A dive, in real time and in slow motion. In Diving48 the label (take-off, somersaults, twists, position) describes motion, so one frame can't give the class. |
| `S2_Budget` | A model sees sampled frames cut into tokens, under a fixed budget, *N = f × T × n ≤ B*. Doubling the frame rate halves either the detail per frame or the time covered. |
| `S3_Aliasing` | What a higher frame rate buys. At 2 fps the flight is three poses. At 12 fps every quarter turn is visible. The wagon-wheel effect: 4 fps makes a backward spin look forward, and 3 fps freezes it. Nyquist rule *f_sample > 2 f_spin*, plus fall time from 10 m, gives about 6 fps minimum and about 12 fps to follow the spin. |
| `S4_Uneven` | Information is uneven in time. The frame rate each moment needs, against constant 12 fps (wasted frames) and constant 2 fps (aliased flight). Waste factor = peak rate ÷ average need, which grows as the action gets rarer. |
| `S5_Cost` | The bill: compute grows with *f*, attention with *N²*, sequences run past the lengths seen in training, and extra frames are mostly redundant. |
| `S5b_Redundancy` | Lens 1, redundancy. What a frame adds is its difference from the last one. Information captured levels off at what actually changes, while cost grows as *f T*. Video codecs spend bits on change; a uniform sampler spends the same tokens on every frame. |
| `S5c_Attention` | Lens 2, attention. The event's share of attention is *m = k e^Δ / (k e^Δ + N − k)*. Uniform frame-rate increases scale *k* and *N* together, so the share never improves. Longer videos shrink it, and holding it needs logit gaps that grow like log *N*; past training lengths attention flattens (context rot). Near-duplicate frames add up coherently and pull the output toward the background. |
| `S6_Question` | What matters depends on the question. Importance = how fast the picture changes × relevance to the question. |
| `S6b_Bottleneck` | Lens 3, the information bottleneck. Maximize *I(Z; Y \| Q)* under the token budget, not *I(Z; X)*. Water-filling: pour frames where the next frame is worth most, until that value is equal everywhere. Token merging and pooling follow the same rule. |
| `S7_Adaptive` | Adaptive sampling by inverse transform: add up importance over time and place one frame at each equal share. Same 16 frames: uniform puts 4 in the air, adaptive puts 15. |
| `S8_Guardrails` | Keep a uniform floor. Sample clips, not lone frames. Timestamp every frame. Score cheaply and in a way that understands time words. |
| `S9_Recap` | Higher frame rates help only where the video changes fast; elsewhere frames are redundant and dilute attention; the best budget puts each frame where it tells you most about the answer. Not more frames. Better-placed frames. |

`narration.md` lists every caption in order, for a voiceover.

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

Render everything (4 scenes in parallel), which writes `fps_explainer.mp4`:

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql fps_explainer.py S3_Aliasing
```

## Credits

- Diving example in the style of Diving48: Y. Li, Y. Li and N. Vasconcelos, "RESOUND: Towards Action Recognition without Representation Bias", ECCV 2018.
- Lenses: the information bottleneck (N. Tishby, F. Pereira and W. Bialek, 1999), attention fading and log-length scaling (Scalable-Softmax, Nakanishi 2025), and context rot (Chroma, 2025).
- The ideas are distilled from work on frame and token allocation (Apollo, Opt-Visor), high-frame-rate video LLMs (F-16, MotionBench) and adaptive frame selection (AKS, BOLT, F2C, LoHi, KFS-Bench).
