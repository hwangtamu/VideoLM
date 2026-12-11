# Generative modeling via drifting, explained (explainer video)

A 3Blue1Brown-style introduction to **Drifting Models**, from "Generative Modeling via Drifting" (Deng, Li, Li, Du and He, 2026, [arXiv:2602.04770](https://arxiv.org/abs/2602.04770)). It is made with [Manim Community](https://www.manim.community/) and uses a light theme. The video covers:

- how a drifting model moves the iteration from sampling time into training time, so a trained generator needs only one network pass;
- the drifting field: attraction to data minus repulsion from generated samples;
- why the field is zero at equilibrium;
- how the field becomes a simple regression loss;
- how the method scales to images through a feature encoder and guidance;
- how it compares with diffusion, flows, GANs and MMD.

It runs about 7½ minutes (7:40) at 1920×1080, 30 fps.

The rendered video is committed here as [`drifting.mp4`](drifting.mp4). Re-running `./render.sh` overwrites it.

**What is real and what is schematic.**
- Every number on screen comes from the paper's current arXiv version (v3, 24 November 2026), as listed below.
- **The 2D toys are our own small reproduction, not figures from the paper.** They are in [`toy.py`](toy.py): a NumPy MLP generator trained with the paper's loss and its field (Algorithm 2: a softmax over positives and negatives, normalized along both axes, with the batch itself as the negatives). They run on 2D point clouds (a spiral and two blobs) with a few temperatures. The point clouds show real training runs of that code.
- The single-sample diagrams in the field and equilibrium scenes use hand-placed points.
- In the equilibrium scene, a scripted motion (not a training run) stretches the generated cloud and slides it onto the data. It shows the field going to exactly zero when the two distributions coincide.
- The pictures in the feature-space scene, and the 1D curves in the guidance scene, are schematic and are tagged as such on screen.

## Story

| Scene | Idea |
|---|---|
| `D01_Hook` | A generative model maps noise to data. Diffusion and flow models take many small steps, and every step is a full network pass. A drifting model makes the jump in one pass, because the iteration happens during training instead. |
| `D02_Pushforward` | The generator's outputs form a distribution, the pushforward *q = f#p_ε*. Each training step moves every sample a little. The paper calls this movement the drift, *Δx_i = f_{i+1}(ε) − f_i(ε)*. If a field told every sample where to go, *x_{i+1} = x_i + V(x_i)*, training could carry the samples there. |
| `D03_Field` | One generated sample, *x*. It is attracted to nearby data, *V⁺* (a kernel-weighted mean shift), and repelled by the other generated samples, *V⁻*. The drift is *V = V⁺ − V⁻*, with kernel *k(x, y) = exp(−‖x − y‖/τ)* and a few temperatures. The field is then shown at every generated sample. |
| `D04_Equilibrium` | The field is anti-symmetric, *V_{p,q} = −V_{q,p}*. So *q = p* forces *V = 0* (Proposition 3.1). The field fades as the generated cloud lands on the data. The converse, that zero drift implies a match, is open in general. |
| `D05_Training` | The loss *‖f(ε) − stopgrad(f(ε) + V)‖²*: the stop-gradient freezes the drifted target, so the gradient pulls the output along the drift, and the loss value is the squared drift. Then one training step (Algorithm 1), and a toy run: a small network learns a spiral, the field fades and the loss falls. After training, sampling is one pass on fresh noise. |
| `D06_Repulsion` | With attraction only, every sample collapses to a point on one mode. The full drift covers both modes, from any start. On ImageNet, scaling either side breaks the anti-symmetry: FID goes from 8.46 to 41–113, and 177 with attraction only (Table 1). |
| `D07_Features` | Pixel distances are a poor measure of image similarity, so the kernel and the drift are computed in a frozen, pretrained encoder's feature space. Each image contributes many features: every location, 2×2 and 4×4 patch means and standard deviations, and global ones, at several depths. Each feature gets its own drift loss. Gradients flow back through the frozen encoder into the generator, and sampling never uses the encoder. A better encoder gives a better FID, from 11.05 (SimCLR) to 3.36 (Table 3). The authors could not make the method work on ImageNet without an encoder. |
| `D08_Guidance` | Classifier-free guidance moves into training. The negatives mix generated samples with a fraction γ of real images from any class. At equilibrium *q_θ(·\|c) = α p(·\|c) − (α − 1) p(·\|∅)*, with *α = 1/(1 − γ)*. The generator takes α as an input, so it is chosen at sampling time. |
| `D09_Results` | ImageNet 256×256, latent space: FID 1.54 in one pass (L/2), against 1.13–2.27 for diffusion and flow models using 100–500 passes, and 1.72–34.24 for earlier one-pass methods (Table 5, left). Pixel space: 1.61 in one pass, matching PixelDiT/16's 1.61 at 400 passes, with 87 GFLOPs against StyleGAN-XL's 1574 (Table 5, right, and Section 5.2). Robot control: roughly on par with a 100-pass Diffusion Policy (Table 6). |
| `D10_Context` | Diffusion iterates at sampling time, and GANs need an adversary. With an unnormalized kernel, the field reduces to an MMD gradient. A plain MMD generator scores FID 214.6 in the paper's comparison, and the paper's additions bring it to 8.46 (Table 17). The positives, negatives and softmax weights resemble contrastive learning. Open questions: the converse of the equilibrium result, the reliance on a feature encoder, and design choices the authors say may remain sub-optimal. |
| `D11_Recap` | Five takeaways, and the tagline "Many steps in training. One step to sample." |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover. Regenerate it with `./make_narration.sh` after editing captions.

Every caption stays on screen long enough to be read aloud at about 155 words per minute. `Explainer.hold()` in `style.py` pauses before the next caption whenever the animation is shorter than the line.

## Facts and where they come from

All references are to [arXiv:2602.04770v3](https://arxiv.org/abs/2602.04770).

| On screen | Source |
|---|---|
| Pushforward *q = f#p*; drift *Δx_i = f_{i+1}(ε) − f_i(ε)*; update *x_{i+1} = x_i + V_{p,q_i}(x_i)*; one-step inference | Section 3, Eq. (1)–(2) |
| *V = V⁺ − V⁻* with kernel-weighted means; kernel *exp(−‖x − y‖/τ)*; softmax normalization over both axes; batch as negatives | Section 3.3, Eq. (8)–(11); Algorithms 1 and 2; Appendices B.4–B.5 (Tables 10 and 14) |
| Anti-symmetry and Proposition 3.1; the general converse *V ≡ 0 ⇒ p = q* "remains open" | Section 3, Eq. (3) and Proposition 3.1; Appendix D.1; Section 6 |
| Loss *‖f(ε) − stopgrad(f(ε) + V)‖²*, whose value is *‖V‖²* | Section 3, Eq. (6) |
| Ablation: 8.46 / 41.05 / 46.28 / 86.16 / 112.84 / 177.14 | Table 1 (B/2, 100 epochs) |
| Multi-scale, multi-location features; temperatures {0.02, 0.05, 0.2}, one loss per temperature; "unable to make our method work on ImageNet without a feature encoder" | Section 3.4, Eq. (14); Appendices A.5–A.6; Table 7; Section 5.2 |
| Encoder ablation: SimCLR 11.05, MoCo-v2 8.41, latent-MAE 8.46 → 6.30 (wider) → 4.28 (longer) → 3.36 (classifier fine-tuning) | Table 3 (B/2, 100 epochs) |
| Guidance: *q̃ = (1 − γ) q_θ + γ p(·\|∅)* ⇒ *q_θ = α p(·\|c) − (α − 1) p(·\|∅)*, *α = 1/(1 − γ)*; α sampled in training and fed to the generator | Section 3.5, Eq. (15)–(16); Section 4; Appendix A.7 |
| Latent-space FIDs: DiT-XL/2 2.27, SiT-XL/2 2.06, SiT-XL/2 + REPA 1.42, LightningDiT-XL/2 1.35, RAE + DiT^DH-XL/2 1.13; iCT 34.24, Shortcut 10.60, MeanFlow 3.43, AdvFlow 2.38, iMeanFlow 1.72; Drifting L/2 1.54 | Table 5, left (a selection; the table also lists DDT, TiM and α-Flow) |
| Pixel space: Drifting L/16 1.61 (1 pass), StyleGAN-XL 2.30, PixelDiT/16 1.61 (200 × 2 passes); 87 vs 1574 GFLOPs | Table 5, right; Section 5.2 |
| Robot control, state inputs: Lift 0.98 / 1.00, Can 0.96 / 0.98, ToolHang 0.30 / 0.38, PushT 0.91 / 0.86, BlockPush phase 1 0.36 / 0.56, Kitchen phase 4 0.99 / 0.96 (Diffusion Policy at 100 passes / drifting at 1) | Table 6 |
| MMD as the unnormalized-kernel special case; MMD generator 214.6 → 18.61 → 10.72 → 8.46 | Appendix D.2; Table 17 |
| Design choices "may remain sub-optimal"; reliance on a feature encoder | Section 6; Appendix E.1 |

Not on screen, but worth knowing: the best L/2 model (FID 1.54) uses a guidance scale of α = 1, which the paper notes corresponds to "no CFG" in flow-based methods.

## Rendering

The requirements are the same as for `../explainer`: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo, the CMU Serif font and ffmpeg. The algorithm box also uses JetBrains Mono. See [`../explainer/README.md`](../explainer/README.md#rendering) for the install commands. NumPy is the only other dependency.

First, train the 2D toys once (about 12 minutes on 4 cores). The results are cached in `.cache/`, and the scenes read them from there:

```bash
python toy.py
```

Then render everything, 4 scenes in parallel, which writes `drifting.mp4`. A scene that collides with another in Manim's LaTeX cache is retried on its own.

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql drifting.py D03_Field
```

`style.py` holds the shared look: the light palette, the caption system (`Explainer.say`), the narration hold and the narration log. `toy.py` holds the toy data, the drifting field and the MLP generator.

## Credits

- M. Deng, H. Li, T. Li, Y. Du and K. He, "Generative Modeling via Drifting", arXiv:2602.04770, 2026. Project page: [lambertae.github.io/projects/drifting](https://lambertae.github.io/projects/drifting/); code: [github.com/lambertae/drifting](https://github.com/lambertae/drifting).
- Baselines named on screen: DiT, SiT, REPA, LightningDiT, RAE, iCT, Shortcut models, MeanFlow, AdvFlow, improved MeanFlow, StyleGAN-XL, PixelDiT and Diffusion Policy, as cited in the paper.
