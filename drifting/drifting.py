"""A 3Blue1Brown-style explainer of "Generative Modeling via Drifting"
(Deng, Li, Li, Du & He, 2026), on a light theme.

  D01 Hook: one step from noise to data; the iteration moves from sampling into training.
  D02 Pushforward: the generator's outputs form a distribution, and it drifts as training updates the network.
  D03 Field: the drifting field, attraction to data minus repulsion from generated samples (kernel mean shift).
  D04 Equilibrium: anti-symmetry makes the field vanish when the two distributions match.
  D05 Training: regress each sample onto its frozen, drifted copy; the loss is ||V||^2. A toy run.
  D06 Repulsion: without repulsion samples collapse; any start reaches both modes; the ImageNet ablation.
  D07 Features: for images, the drift is computed in the feature space of a pretrained encoder.
  D08 Guidance: classifier-free guidance by mixing unconditional data into the negatives.
  D09 Results: ImageNet 256 FID against network passes; pixel space; robot control.
  D10 Context: diffusion, GANs, MMD, contrastive learning; open questions.
  D11 Recap.

The 2D toys are our own small reproductions (toy.py): an MLP generator trained with the paper's
loss and drifting field. Numbers on screen are from the paper (arXiv:2602.04770).
Render with ./render.sh, or one scene with `manim -ql drifting.py D03_Field`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import toy  # noqa: E402
from style import (C_BAD, C_DATA, C_DATA_L, C_DRIFT, C_GEN, C_GOOD, C_NOISE, FAINT, INK, SOFT, Explainer,  # noqa: E402
                   tag, tex, txt)

MONO = "JetBrains Mono"
C_GEN_L = "#F2B98A"      # generated samples, faded


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
class Panel:
    """Maps 2D toy coordinates into the frame: screen = centre + scale * point."""

    def __init__(self, center, scale):
        self.c = np.array([center[0], center[1], 0.0])
        self.s = float(scale)

    def pt(self, p):
        return self.c + self.s * np.array([p[0], p[1], 0.0])

    def pts(self, P):
        P = np.asarray(P, dtype=float)
        return self.c + self.s * np.column_stack([P[:, 0], P[:, 1], np.zeros(len(P))])


def cloud(panel: Panel, P, color, r=0.035, opacity=1.0) -> VGroup:
    return VGroup(*[Dot(q, radius=r, color=color, fill_opacity=opacity) for q in panel.pts(P)])


def interp(S, u):
    """Snapshot positions at a fractional snapshot index u."""
    u = float(np.clip(u, 0, len(S) - 1))
    i = int(u)
    j = min(i + 1, len(S) - 1)
    a = u - i
    return (1 - a) * S[i] + a * S[j]


def follow(dots: VGroup, panel: Panel, S, tracker: ValueTracker, clip=None) -> VGroup:
    """Move the dots along the snapshots; with clip=(half_w, half_h), hide dots outside the panel."""
    def upd(g):
        P = interp(S, tracker.get_value())
        for d, p, q in zip(g, P, panel.pts(P)):
            d.move_to(q)
            if clip is not None:
                d.set_opacity(1.0 if abs(p[0]) <= clip[0] and abs(p[1]) <= clip[1] else 0.0)
    dots.add_updater(upd)
    return dots


def box(label: str, color=INK, w=2.2, h=0.9, size=24) -> VGroup:
    r = RoundedRectangle(width=w, height=h, corner_radius=0.12, color=color, stroke_width=2.5).set_fill(color, 0.07)
    t = txt(label, size).move_to(r)
    if t.width > w - 0.2:
        t.scale_to_fit_width(w - 0.2)
    return VGroup(r, t)


def arrow(a, b, color=SOFT, sw=3, buff=0.1) -> Arrow:
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw, max_tip_length_to_length_ratio=0.15)


def vec(start, v, color, sw=5, tip=0.22) -> Arrow:
    """An arrow from `start` along the screen vector `v`."""
    start = np.asarray(start, dtype=float)
    end = start + np.array([v[0], v[1], 0.0])
    return Arrow(start, end, buff=0, color=color, stroke_width=sw, tip_length=tip, max_tip_length_to_length_ratio=0.4)


def quiver(panel: Panel, grid, V, scale=4.0, max_len=0.42, min_len=0.025, color=C_DRIFT, sw=2.2) -> VGroup:
    g = VGroup()
    for p, v in zip(grid, V):
        w = np.asarray(v) * scale * panel.s
        L = float(np.linalg.norm(w))
        if L < min_len:
            continue
        if L > max_len:
            w = w / L * max_len
        a = panel.pt(p)
        g.add(Arrow(a, a + np.array([w[0], w[1], 0]), buff=0, color=color, stroke_width=sw, tip_length=0.09,
                    max_tip_length_to_length_ratio=0.45))
    return g


def grid_points(lim=2.3, n=11):
    xs = np.linspace(-lim, lim, n)
    return np.array([(x, y) for y in xs for x in xs])


def frame_box(panel: Panel, half_w, half_h, color=FAINT) -> RoundedRectangle:
    return RoundedRectangle(width=2 * half_w * panel.s, height=2 * half_h * panel.s, corner_radius=0.12,
                            color=color, stroke_width=1.5).move_to(panel.c)


def hbars(rows, x0, length_per_unit, bar_h=0.36, gap=0.2, size=22, label_x=None, fmt="{:.2f}"):
    """Horizontal bars: rows = [(label, value, color)]. Returns (bars, labels, values)."""
    bars, labels, values = VGroup(), VGroup(), VGroup()
    for k, (lab, val, col) in enumerate(rows):
        y = -k * (bar_h + gap)
        b = Rectangle(width=max(val * length_per_unit, 0.02), height=bar_h, stroke_width=0)
        b.set_fill(col, 0.85).move_to([x0, y, 0], aligned_edge=LEFT)
        t = txt(lab, size).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
        if label_x is not None:
            t.move_to([label_x, y, 0], aligned_edge=LEFT)
        v = txt(fmt.format(val), size, col).next_to(b, RIGHT, buff=0.12)
        bars.add(b)
        labels.add(t)
        values.add(v)
    return bars, labels, values


# --------------------------------------------------------------------------
# D01: the hook
# --------------------------------------------------------------------------
class D01_Hook(Explainer):
    TITLE = "One step from noise to data"

    def construct(self):
        title = txt("Generative Modeling via Drifting", 58)
        by = txt("Deng, Li, Li, Du & He · 2026", 28, SOFT)
        sub = txt("a one-step generator, trained by letting its samples drift", 28, C_DRIFT)
        VGroup(title, by, sub).arrange(DOWN, buff=0.35)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(by, shift=0.1 * UP), FadeIn(sub, shift=0.1 * UP))
        self.wait(2.2)
        self.play(FadeOut(VGroup(title, by, sub)))

        rng = np.random.default_rng(3)
        left, right = Panel((-4.6, 0.45), 0.62), Panel((4.3, 0.45), 0.66)
        noise = rng.standard_normal((300, 2)) * 0.95
        noise = noise[np.linalg.norm(noise, axis=1) < 2.3][:260]
        data = toy.sample_data("spiral", 650, rng)
        n_cloud = cloud(left, noise, C_NOISE, r=0.03)
        d_cloud = cloud(right, data, C_DATA, r=0.03)
        n_lab = txt("noise", 26, SOFT).move_to(left.pt((0, -2.75)))
        d_lab = txt("data", 26, C_DATA).move_to(right.pt((0, -2.75)))
        gen = box("generator", INK, w=2.4).move_to([0, 0.45, 0])
        a1 = arrow(left.pt((2.2, 0)), gen.get_left(), color=SOFT)
        a2 = arrow(gen.get_right(), right.pt((-2.35, 0)), color=SOFT)
        self.say("A generative model turns noise into data: random numbers in, a sample out.", wait=0)
        self.play(FadeIn(n_cloud), FadeIn(n_lab), run_time=0.9)
        self.play(GrowArrow(a1), FadeIn(gen), GrowArrow(a2), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d) for d in d_cloud], lag_ratio=0.002), FadeIn(d_lab), run_time=1.4)
        self.wait(1.4)
        self.hold()
        self.play(FadeOut(gen), FadeOut(a1), FadeOut(a2), run_time=0.5)

        # many small steps
        start, end = left.pt((0.5, 0.4)), right.pt(data[np.argmax(data[:, 0] - 0.2 * data[:, 1])])
        c1, c2 = start + np.array([2.6, 2.3, 0]), end + np.array([-2.6, 2.3, 0])
        n_steps = 48
        ts = np.linspace(0, 1, n_steps + 1)
        bez = [(1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * end for t in ts]
        jit = rng.normal(0, 0.16, (n_steps + 1, 2)) * (1 - ts)[:, None] ** 1.5
        hops = np.array([b + np.array([j[0], j[1], 0]) for b, j in zip(bez, jit)])
        hops[-1] = end
        k = ValueTracker(0)
        trail = always_redraw(lambda: VGroup(*[Dot(h, radius=0.03, color=C_GEN, fill_opacity=0.55)
                                               for h in hops[:int(k.get_value()) + 1]]))
        head = always_redraw(lambda: Dot(hops[int(k.get_value())], radius=0.08, color=C_GEN))
        cnt_lab = txt("network passes:", 26, SOFT).move_to([-1.0, 3.25, 0])
        cnt = always_redraw(lambda: txt(str(int(k.get_value())), 30, C_GEN).next_to(cnt_lab, RIGHT, buff=0.18))
        self.say("Diffusion and flow models get there in many small steps, often dozens to hundreds,\n"
                 "and every step is a full pass through the network.", wait=0)
        self.add(trail, head)
        self.play(FadeIn(cnt_lab), FadeIn(cnt), run_time=0.4)
        self.play(k.animate.set_value(n_steps), run_time=4.0, rate_func=linear)
        self.wait(1.2)
        frozen = VGroup(*[Dot(h, radius=0.03, color=C_GEN, fill_opacity=0.25) for h in hops])
        self.remove(trail, head, cnt)
        self.add(frozen)
        cnt_done = txt(str(n_steps), 30, C_GEN_L).next_to(cnt_lab, RIGHT, buff=0.18)
        self.add(cnt_done)

        # one step
        s2, e2 = left.pt((0.2, -0.6)), right.pt(data[np.argmin(np.abs(data[:, 0] + 0.6) + np.abs(data[:, 1] + 1.4))])
        jump = Arrow(s2, e2, buff=0.05, color=C_DRIFT, stroke_width=5, max_tip_length_to_length_ratio=0.05,
                     path_arc=0.35)
        one_lab = txt("network passes:", 26, SOFT).move_to([-1.0, -2.25, 0])
        one = txt("1", 30, C_DRIFT).next_to(one_lab, RIGHT, buff=0.18)
        self.say("A drifting model makes the whole jump in a single pass.", wait=0,
                 anims=[cnt_lab.animate.set_opacity(0.45), cnt_done.animate.set_opacity(0.45)])
        self.play(GrowArrow(jump), FadeIn(one_lab), FadeIn(one), run_time=1.2)
        self.play(Flash(e2, color=C_DRIFT, line_length=0.18, flash_radius=0.2), run_time=0.6)
        self.wait(1.6)
        self.clear_all()

        # where the iteration lives
        hdr_t = txt("training", 28, SOFT).move_to([-1.2, 2.3, 0])
        hdr_s = txt("sampling", 28, SOFT).move_to([3.9, 2.3, 0])
        rows = VGroup()
        for y, name, n_train, n_sample, col in ((1.05, "diffusion / flow", 0, 11, C_GEN), (-0.75, "drifting", 11, 1,
                                                                                           C_DRIFT)):
            lab = txt(name, 28, INK).move_to([-5.3, y, 0])
            bt = RoundedRectangle(width=4.2, height=0.9, corner_radius=0.12, color=FAINT, stroke_width=2).move_to([-1.2, y, 0])
            bs = RoundedRectangle(width=3.9, height=0.9, corner_radius=0.12, color=FAINT, stroke_width=2).move_to([3.9, y, 0])
            rows.add(VGroup(lab, bt, bs, self.chain(bt, n_train, col), self.chain(bs, n_sample, col)))
        note_d = txt("many passes per sample", 22, C_GEN).next_to(rows[0][2], DOWN, buff=0.15)
        note_t = txt("the samples drift as the network learns", 22, C_DRIFT).next_to(rows[1][1], DOWN, buff=0.15)
        note_o = txt("one pass", 22, C_DRIFT).next_to(rows[1][2], DOWN, buff=0.15)
        self.say("Drifting models move that iteration out of sampling and into training.", wait=0)
        self.play(FadeIn(hdr_t), FadeIn(hdr_s), FadeIn(rows[0][:3]), run_time=0.8)
        self.play(Create(rows[0][4]), FadeIn(note_d), run_time=1.2)
        self.play(FadeIn(rows[1][:3]), run_time=0.6)
        self.play(Create(rows[1][3]), FadeIn(note_t), run_time=1.2)
        self.play(Create(rows[1][4]), FadeIn(note_o), run_time=0.6)
        self.wait(2.6)
        self.clear_all()

    @staticmethod
    def chain(frame, n, color):
        """n small hops inside a box, drawn as dots joined by short lines."""
        if n == 0:
            return VGroup()
        w = frame.width - 0.6
        xs = [frame.get_left()[0] + 0.3 + (w * i / max(n - 1, 1) if n > 1 else w / 2) for i in range(n)]
        y = frame.get_center()[1]
        dots = VGroup(*[Dot([x, y, 0], radius=0.06, color=color) for x in xs])
        links = VGroup(*[Line([xs[i] + 0.08, y, 0], [xs[i + 1] - 0.08, y, 0], color=SOFT, stroke_width=1.8)
                         for i in range(n - 1)])
        return VGroup(links, dots)


# --------------------------------------------------------------------------
# D02: the pushforward distribution, drifting during training
# --------------------------------------------------------------------------
class D02_Pushforward(Explainer):
    TITLE = "A distribution that moves during training"

    def construct(self):
        title = txt("A distribution that moves", 40).to_edge(UP, buff=0.4)
        run = toy.run("spiral")
        S, eps, steps = run["snaps"], run["eps"], run["steps"]
        noise_p, main = Panel((-5.3, 0.15), 0.5), Panel((2.6, 0.15), 0.95)
        noise = cloud(noise_p, eps, C_NOISE, r=0.028)
        n_lab = tex(r"\epsilon \sim p_\epsilon", 32, SOFT).move_to(noise_p.pt((0, -2.9)))
        f_box = box("generator  f", INK, w=2.3).move_to([-2.25, 0.15, 0])
        f_lab = tex(r"\theta", 30, SOFT).next_to(f_box, DOWN, buff=0.12)
        a1 = arrow(noise_p.pt((2.3, 0)), f_box.get_left())
        a2 = arrow(f_box.get_right(), main.pt((-2.45, 0)))
        gen = cloud(main, S[0], C_GEN, r=0.03)
        data = cloud(main, run["data"][:900], C_DATA_L, r=0.024)
        push = tex(r"q = f_{\#}\, p_\epsilon", 40).move_to([-2.25, 1.75, 0])
        push_l = txt("the pushforward", 22, SOFT).next_to(push, UP, buff=0.12)
        self.say("Push many noise samples through the generator,\nand its outputs form a distribution, q.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(noise), FadeIn(n_lab), run_time=0.8)
        self.play(GrowArrow(a1), FadeIn(f_box), FadeIn(f_lab), GrowArrow(a2), run_time=0.8)
        self.play(LaggedStart(*[TransformFromCopy(a, b) for a, b in zip(noise, gen)], lag_ratio=0.002),
                  run_time=1.8)
        self.remove(*gen)
        self.add(gen)  # add the group itself so its updater runs later
        self.play(Write(push), FadeIn(push_l), run_time=1.0)
        self.wait(1.4)
        d_lab = txt("data, p", 24, C_DATA).move_to(main.pt((1.75, 2.15)))
        q_lab = txt("generated, q", 24, C_GEN).move_to(main.pt((-1.55, 2.15)))
        self.say("The goal is for q to match the data distribution, p.", wait=0)
        self.play(FadeIn(data), FadeIn(d_lab), FadeIn(q_lab), run_time=1.0)
        self.wait(1.2)

        u = ValueTracker(0)
        u_end = int(np.searchsorted(steps, 290))
        follow(gen, main, S, u, clip=(3.0, 2.5))
        r0, r1 = np.linalg.norm(S[0], axis=1), np.linalg.norm(S[u_end], axis=1)
        k = int(np.argmax((r1 - r0) * (r0 < 0.45)))
        trail = always_redraw(lambda: VMobject().set_points_as_corners(
            main.pts(np.vstack([S[:int(u.get_value()) + 1, k], interp(S, u.get_value())[k][None]]))).set_stroke(
            C_DRIFT, 3))
        star = always_redraw(lambda: Circle(radius=0.09, color=C_DRIFT, stroke_width=3).move_to(
            main.pt(interp(S, u.get_value())[k])))
        counter = always_redraw(lambda: txt(f"training step {int(round(steps[int(u.get_value())]))}", 24, SOFT)
                                .move_to(main.pt((0, -2.82))))
        self.say("Each training step changes the network a little, so every sample moves a little.\n"
                 "The paper calls this movement the drift.", wait=0,
                 anims=[FadeOut(noise), FadeOut(n_lab), FadeOut(a1), FadeOut(a2), FadeOut(f_lab), FadeOut(push_l),
                        f_box.animate.set_opacity(0.0), push.animate.move_to([-4.3, 2.0, 0])])
        self.remove(f_box)
        self.add(trail, star, counter)
        self.play(u.animate.set_value(u_end), run_time=6.0, rate_func=linear)
        self.wait(0.6)
        d1 = tex(r"\Delta x_i = f_{i+1}(\epsilon) - f_i(\epsilon)", 36).move_to([-4.3, 0.85, 0])
        d1_l = txt("the drift of one sample", 22, SOFT).next_to(d1, UP, buff=0.12)
        d2 = tex(r"x_{i+1} = x_i + \mathbf{V}_{p,q_i}(x_i)", 40, C_DRIFT).move_to([-4.3, -0.55, 0])
        d2_l = txt("a field V says where to move", 22, SOFT).next_to(d2, DOWN, buff=0.15)
        self.say("If a field V told every sample where to go, training could carry them there,\n"
                 "one small update at a time.", wait=0)
        self.play(FadeIn(d1_l), Write(d1), run_time=1.2)
        self.play(Write(d2), FadeIn(d2_l), run_time=1.2)
        self.wait(2.0)
        self.say("Diffusion runs an update like this at sampling time. Drifting runs it across training,\n"
                 "so that once training is done, a single pass is enough.", wait=3.6)
        self.clear_all()


# --------------------------------------------------------------------------
# D03: the drifting field
# --------------------------------------------------------------------------
class D03_Field(Explainer):
    TITLE = "The drifting field: attraction and repulsion"
    X0 = np.array([-3.4, -0.5])
    POS = np.array([(-0.9, 1.3), (-0.45, 1.6), (-1.3, 1.75), (-0.6, 0.95), (-0.1, 1.95), (-1.5, 1.15), (-0.95, 2.15),
                    (0.35, 0.6)])
    NEG = np.array([(-2.4, -1.4), (-1.9, -0.9), (-2.8, -1.9), (-1.7, -1.8), (-3.1, -1.25), (-4.3, -1.5),
                    (-4.5, -0.1)])
    TAU = 1.1

    def weights(self, Y):
        d = np.linalg.norm(Y - self.X0, axis=1)
        k = np.exp(-d / self.TAU)
        return k / k.sum()

    def construct(self):
        title = txt("The drifting field", 40).to_edge(UP, buff=0.4)
        P = lambda q: np.array([q[0], q[1], 0.0])  # noqa: E731
        x = VGroup(Dot(P(self.X0), radius=0.1, color=C_GEN), Circle(radius=0.17, color=INK, stroke_width=2.5)
                   .move_to(P(self.X0)))
        x_lab = tex("x", 36).next_to(x, DL, buff=0.05)
        pos = VGroup(*[Dot(P(q), radius=0.085, color=C_DATA) for q in self.POS])
        neg = VGroup(*[Dot(P(q), radius=0.085, color=C_GEN) for q in self.NEG])
        p_lab = txt("data samples  y⁺", 24, C_DATA).move_to([-0.6, 2.75, 0])
        q_lab = txt("generated samples  y⁻", 24, C_GEN).move_to([-5.0, -2.45, 0])
        self.say("Take one generated sample, x. Around it are data samples, and other generated samples.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(x), FadeIn(x_lab), run_time=0.6)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in pos], lag_ratio=0.08), FadeIn(p_lab), run_time=1.0)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in neg], lag_ratio=0.08), FadeIn(q_lab), run_time=1.0)
        self.wait(1.2)

        wp, wn = self.weights(self.POS), self.weights(self.NEG)
        vp = (wp[:, None] * (self.POS - self.X0)).sum(0)
        vn = (wn[:, None] * (self.NEG - self.X0)).sum(0)
        pl = VGroup(*[Line(P(self.X0), P(q), color=C_DATA, stroke_width=1 + 6 * w / wp.max(),
                           stroke_opacity=0.25 + 0.6 * w / wp.max()) for q, w in zip(self.POS, wp)])
        nl = VGroup(*[Line(P(self.X0), P(q), color=C_GEN, stroke_width=1 + 6 * w / wn.max(),
                           stroke_opacity=0.25 + 0.6 * w / wn.max()) for q, w in zip(self.NEG, wn)])
        a_pos = vec(P(self.X0), vp, C_DATA, sw=6)
        a_neg = DashedLine(P(self.X0), P(self.X0 + vn), color=C_GEN, stroke_width=3, dash_length=0.08)
        a_rep = vec(P(self.X0), -vn, C_GEN, sw=6)
        a_v = vec(P(self.X0), vp - vn, C_DRIFT, sw=7, tip=0.26)
        para = VGroup(DashedLine(P(self.X0 + vp), P(self.X0 + vp - vn), color=SOFT, stroke_width=1.5),
                      DashedLine(P(self.X0 - vn), P(self.X0 + vp - vn), color=SOFT, stroke_width=1.5))

        fx = 4.05
        f_pos = tex(r"\mathbf{V}^+_p(x)=\frac{1}{Z_p}\,\mathbb{E}_{y^+\sim p}\big[k(x,y^+)\,(y^+-x)\big]", 32,
                    C_DATA).move_to([fx, 1.85, 0])
        f_neg = tex(r"\mathbf{V}^-_q(x)=\frac{1}{Z_q}\,\mathbb{E}_{y^-\sim q}\big[k(x,y^-)\,(y^--x)\big]", 32,
                    C_GEN).move_to([fx, 0.6, 0])
        f_v = tex(r"\mathbf{V}_{p,q}(x)=\mathbf{V}^+_p(x)-\mathbf{V}^-_q(x)", 38, C_DRIFT).move_to([fx, -0.75, 0])
        f_k = tex(r"k(x,y)=\exp\!\big(-\|x-y\|/\tau\big)", 32).move_to([fx, -1.95, 0])
        for f in (f_pos, f_neg):
            if f.width > 6.0:
                f.scale_to_fit_width(6.0)

        self.say("Attraction: x is pulled toward nearby data. Closer samples pull harder,\n"
                 "through a kernel, so the pull points at a weighted mean: a mean-shift step.", wait=0)
        self.play(Create(pl), run_time=1.0)
        self.play(GrowArrow(a_pos), Write(f_pos), run_time=1.4)
        self.wait(2.2)
        self.say("Repulsion works the same way with the other generated samples,\n"
                 "but x is pushed away from them instead.", wait=0, anims=[pl.animate.set_opacity(0.12)])
        self.play(Create(nl), run_time=1.0)
        self.play(Create(a_neg), Write(f_neg), run_time=1.2)
        self.play(ReplacementTransform(a_neg.copy(), a_rep), run_time=0.9)
        self.wait(1.8)
        self.say("The drift is attraction minus repulsion.", wait=0, anims=[nl.animate.set_opacity(0.12)])
        self.play(Create(para), run_time=0.6)
        self.play(GrowArrow(a_v), Write(f_v), run_time=1.2)
        self.wait(1.6)
        self.say("The kernel decays with distance, and a temperature τ sets how far each sample looks.\n"
                 "The paper uses a few temperatures, with one loss term for each.", wait=0)
        self.play(Write(f_k), run_time=1.0)
        self.wait(2.6)
        self.clear_all()

        # the field over a whole cloud
        rng = np.random.default_rng(7)
        panel = Panel((0, 0.15), 0.98)
        data = toy.sample_data("ring", 640, rng)
        gen = rng.standard_normal((90, 2)) * 0.55 + np.array([0.35, -0.2])
        V = toy.drift(gen, data, gen, taus=(0.05, 0.2, 0.6))
        dc = cloud(panel, data, C_DATA_L, r=0.03)
        gc = cloud(panel, gen, C_GEN, r=0.045)
        arrows = VGroup()
        for g, v in zip(gen, V):
            w = v * 0.4 * panel.s
            L = np.linalg.norm(w)
            if L > 0.75:
                w = w / L * 0.75
            if L > 0.03:
                arrows.add(vec(panel.pt(g), w, C_DRIFT, sw=2.4, tip=0.1))
        title2 = txt("The field, at every generated sample", 40).to_edge(UP, buff=0.4)
        self.say("Computed at every generated sample, the drift sends samples toward data that is\n"
                 "under-covered, and away from places where they already crowd.", wait=0, anims=[FadeIn(title2)])
        self.play(FadeIn(dc), FadeIn(gc), run_time=0.9)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.01), run_time=2.0)
        self.add(tag("arrows drawn at 40% length").to_corner(DR, buff=0.4).shift(1.0 * UP))
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# D04: equilibrium
# --------------------------------------------------------------------------
class D04_Equilibrium(Explainer):
    TITLE = "When does the drift stop?"

    def construct(self):
        title = txt("When does the drift stop?", 40).to_edge(UP, buff=0.4)
        A = np.array([(0.9, 0.9), (1.25, 0.6), (0.6, 1.2), (1.4, 1.15), (0.85, 0.45)])
        B = np.array([(-0.9, -0.5), (-1.2, -0.1), (-0.6, -0.9), (-1.35, -0.75), (-0.4, -0.35)])
        X = np.array([-0.15, 0.05])

        def V(pos, neg, tau=0.9):
            def ms(Y):
                k = np.exp(-np.linalg.norm(Y - X, axis=1) / tau)
                return ((k / k.sum())[:, None] * (Y - X)).sum(0)
            return ms(pos) - ms(neg)

        def scene(center, pos_col, neg_col):
            pnl = Panel(center, 0.95)
            g = VGroup(frame_box(pnl, 2.05, 1.75),
                       *[Dot(pnl.pt(q), radius=0.08, color=pos_col) for q in A],
                       *[Dot(pnl.pt(q), radius=0.08, color=neg_col) for q in B],
                       Circle(radius=0.12, color=INK, stroke_width=2.5).move_to(pnl.pt(X)))
            return pnl, g

        lp, left = scene((-3.3, 0.35), C_DATA, C_GEN)
        rp, right = scene((3.3, 0.35), C_GEN, C_DATA)
        v1 = V(A, B)
        a1 = vec(lp.pt(X), v1 * lp.s, C_DRIFT, sw=6)
        a2 = vec(rp.pt(X), -v1 * rp.s, C_DRIFT, sw=6)
        l1 = tex(r"\mathbf{V}_{p,q}(x)", 34, C_DRIFT).next_to(left, DOWN, buff=0.2)
        l2 = tex(r"\mathbf{V}_{q,p}(x)", 34, C_DRIFT).next_to(right, DOWN, buff=0.2)
        swap = tex(r"\mathbf{V}_{p,q}(x) = -\,\mathbf{V}_{q,p}(x)", 40).move_to([0, 2.55, 0])
        sw_l = txt("swap the roles of\ndata and generated", 20, SOFT).move_to([0, 0.75, 0])
        sw_a = Arrow([-0.8, -0.05, 0], [0.8, -0.05, 0], buff=0, color=SOFT, stroke_width=3)
        self.say("The field is built to be anti-symmetric: swap the roles of data and generated samples,\n"
                 "and every arrow flips.", wait=0, anims=[FadeIn(title)])
        self.play(FadeIn(left), run_time=0.8)
        self.play(GrowArrow(a1), FadeIn(l1), run_time=0.8)
        self.play(FadeIn(sw_a), FadeIn(sw_l), FadeIn(right), run_time=0.9)
        self.play(GrowArrow(a2), FadeIn(l2), run_time=0.8)
        self.play(Write(swap), run_time=1.0)
        self.wait(2.0)

        proof = VGroup(tex(r"q = p \;\Rightarrow\; \mathbf{V}_{p,p}(x) = -\,\mathbf{V}_{p,p}(x)", 40),
                       tex(r"\;\Rightarrow\; \mathbf{V}_{p,p}(x) = \mathbf{0}\quad \text{for every } x", 40, C_DRIFT))
        proof.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, 0.6, 0])
        prop = txt("Proposition 3.1 of the paper", 22, SOFT).next_to(proof, UP, buff=0.3)
        self.say("So if the generated distribution equals the data, the field equals minus itself.\n"
                 "It must be zero: nothing moves. That is the equilibrium training aims for.", wait=0,
                 anims=[FadeOut(VGroup(left, right, a1, a2, l1, l2, sw_l, sw_a))])
        self.play(swap.animate.move_to([0, 2.45, 0]).set_opacity(0.5), FadeIn(prop), Write(proof[0]), run_time=1.2)
        self.play(Write(proof[1]), run_time=1.0)
        self.wait(2.4)
        self.hold()
        self.play(FadeOut(VGroup(proof, prop, swap)), run_time=0.6)

        # watch the field die out as q lands on p
        rng = np.random.default_rng(2)
        panel = Panel((0, 0.15), 1.0)
        P = toy.sample_data("bimodal", 260, rng) * np.array([0.85, 1.0])
        offset = np.array([0.5, -1.2])
        t = ValueTracker(0.0)

        def Q():  # squeezed sideways and shifted at t = 0; equal to the data at t = 1
            u = 1 - t.get_value()
            return P * np.array([1 - 0.55 * u, 1.0]) + u * offset
        grid = grid_points(2.2, 12) * np.array([1.2, 0.85])
        pc = cloud(panel, P, C_DATA, r=0.02)  # drawn on top, smaller, so both show once they coincide
        qc = always_redraw(lambda: cloud(panel, Q(), C_GEN, r=0.042, opacity=0.85))
        field = always_redraw(lambda: quiver(panel, grid, toy.field_on_grid(grid, Q(), P, taus=(0.2, 0.6)),
                                             scale=1.0, max_len=0.55))
        title2 = txt("Drift vanishes at equilibrium", 40).to_edge(UP, buff=0.4)
        self.say("Watch it happen: as the generated samples settle onto the data,\n"
                 "attraction and repulsion cancel, and the field fades to zero.", wait=0,
                 anims=[ReplacementTransform(title, title2)])
        self.play(FadeIn(qc), FadeIn(field), run_time=0.6)
        self.play(FadeIn(pc), run_time=0.4)
        self.wait(0.6)
        self.play(t.animate.set_value(1.0), run_time=4.5, rate_func=smooth)
        self.wait(1.0)
        conv = VGroup(tex(r"q = p \;\Rightarrow\; \mathbf{V} = \mathbf{0}", 40),
                      txt("✓", 34, C_GOOD),
                      tex(r"\mathbf{V} = \mathbf{0} \;\Rightarrow\; q = p", 40),
                      txt("?", 34, C_BAD)).arrange(RIGHT, buff=0.3)
        conv[2].shift(0.6 * RIGHT)
        conv[3].shift(0.6 * RIGHT)
        conv.move_to([0, 2.55, 0])
        self.say("The reverse is not guaranteed in general: zero drift does not by itself prove a match.\n"
                 "The paper argues it holds under extra assumptions, and leaves it open.", wait=0)
        self.play(FadeIn(conv), run_time=0.9)
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# D05: from field to loss, and a toy run
# --------------------------------------------------------------------------
class D05_Training(Explainer):
    TITLE = "Turning the field into a loss"

    def construct(self):
        title = txt("Turning the field into a loss", 40).to_edge(UP, buff=0.4)
        loss = tex(r"\mathcal{L} = \mathbb{E}_{\epsilon}\Big[\big\|\, f_\theta(\epsilon) - "
                   r"\mathrm{stopgrad}\big(f_\theta(\epsilon) + \mathbf{V}_{p,q_\theta}(f_\theta(\epsilon))\big)"
                   r"\,\big\|^2\Big]", 38).move_to([0, 2.35, 0])
        x0, tgt = np.array([-5.4, -1.25, 0]), np.array([-2.5, 0.75, 0])
        x = Dot(x0, radius=0.12, color=C_GEN)
        x_l = tex(r"f_\theta(\epsilon)", 32, C_GEN).next_to(x, DOWN, buff=0.15)
        t_c = Circle(radius=0.14, color=C_DRIFT, stroke_width=3.5).move_to(tgt)
        t_l = tex(r"f_\theta(\epsilon) + \mathbf{V}", 32, C_DRIFT).next_to(t_c, UP, buff=0.15)
        t_f = txt("frozen: no gradient", 22, SOFT).next_to(t_c, LEFT, buff=0.25).shift(0.15 * UP)
        v_a = vec(x0, tgt - x0, C_DRIFT, sw=4, tip=0.2)
        self.say("We can't move the samples directly. We can only change the network's weights.\n"
                 "So treat each drifted sample as a fixed target, and regress onto it.", wait=0,
                 anims=[FadeIn(title)])
        self.play(Write(loss), run_time=1.8)
        self.play(FadeIn(x), FadeIn(x_l), run_time=0.5)
        self.play(GrowArrow(v_a), FadeIn(t_c), FadeIn(t_l), run_time=0.9)
        self.play(FadeIn(t_f), run_time=0.5)
        self.wait(1.6)
        pts = [
            txt("the target is frozen by stopgrad", 26),
            txt("so the gradient pulls f(ε) toward f(ε) + V", 26),
            txt("and the loss equals the squared drift, ‖V‖²", 26, C_DRIFT),
            txt("zero loss means zero drift: equilibrium", 26),
        ]
        bl = VGroup(*pts).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([-0.4, -0.45, 0], aligned_edge=LEFT)
        self.say("The stop-gradient keeps the target still, so the update pulls the output toward it.\n"
                 "The loss is just the squared drift, so driving it down drives the system to equilibrium.",
                 wait=0)
        self.play(FadeIn(bl[0]), FadeIn(bl[1]), run_time=0.8)
        new = x0 + 0.6 * (tgt - x0)
        self.play(x.animate.move_to(new), x_l.animate.next_to(Dot(new), DOWN, buff=0.15),
                  Transform(v_a, vec(new, tgt - new, C_DRIFT, sw=4, tip=0.16)), run_time=1.2)
        self.play(FadeIn(bl[2]), FadeIn(bl[3]), run_time=0.8)
        self.wait(2.6)
        self.clear_all()

        # the algorithm
        lines = [("eps   = randn(N)", "# noise"),
                 ("x     = f(eps)", "# generated: also the negatives"),
                 ("y_pos = sample_data(N_pos)", "# real samples: the positives"),
                 ("V     = drift(x, y_pos, y_neg=x)", ""),
                 ("loss  = mse(x, stopgrad(x + V))", "")]
        code = VGroup()
        for i, (c, cm) in enumerate(lines):
            y = 1.6 - 0.56 * i
            row = VGroup(Text(c, font=MONO, font_size=24, color=INK).move_to([-5.5, y, 0], aligned_edge=LEFT))
            if cm:
                row.add(Text(cm, font=MONO, font_size=22, color=SOFT).move_to([0.5, y, 0], aligned_edge=LEFT))
            code.add(row)
        code.move_to([0, 0.5, 0])
        frame = SurroundingRectangle(code, buff=0.35, corner_radius=0.12, color=FAINT, stroke_width=2)
        frame.set_fill("#F1EEE6", 1)
        head = txt("one training step (Algorithm 1)", 24, SOFT).next_to(frame, UP, buff=0.15)
        self.say("One training step: generate a batch, which doubles as the negatives;\n"
                 "draw a batch of real data as positives; compute the drift; regress.", wait=0)
        self.play(FadeIn(frame), FadeIn(head), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in code], lag_ratio=0.25), run_time=2.0)
        self.wait(3.2)
        self.clear_all()

        # the toy run
        run = toy.run("spiral")
        S, steps, L = run["snaps"], run["steps"], run["loss"]
        panel = Panel((-3.3, -0.1), 0.88)
        data = cloud(panel, run["data"][:900], C_DATA_L, r=0.024)
        gen = cloud(panel, S[0], C_GEN, r=0.03)
        u = ValueTracker(0)
        follow(gen, panel, S, u, clip=(2.75, 2.75))
        grid = grid_points(2.3, 11)
        field = always_redraw(lambda: quiver(panel, grid, toy.field_on_grid(grid, interp(S, u.get_value()),
                                                                             run["data"][:600],
                                                                             taus=(0.05, 0.2, 0.6)),
                                             scale=3.5, max_len=0.34))
        sm = np.convolve(L, np.ones(25) / 25, mode="valid")
        xs = np.log10(np.arange(len(sm)) + 13)
        ax = Axes(x_range=[1.0, 3.5, 1], y_range=[-2.6, -1.0, 0.5], x_length=5.2, y_length=3.4, tips=False,
                  axis_config={"color": INK, "stroke_width": 2}).move_to([3.75, 0.2, 0])
        xt = VGroup(*[tex(f"10^{{{e}}}", 24, SOFT).next_to(ax.c2p(e, -2.6), DOWN, buff=0.15) for e in (1, 2, 3)])
        yt = VGroup(*[tex(f"10^{{{e}}}", 24, SOFT).next_to(ax.c2p(1.0, e), LEFT, buff=0.15) for e in (-1, -2)])
        x_lab = txt("training step", 22, SOFT).next_to(ax, DOWN, buff=0.55)
        y_lab = tex(r"\text{loss} = \|\mathbf{V}\|^2", 28).next_to(ax, UP, buff=0.2)

        def curve():
            s_now = steps[int(u.get_value())] if u.get_value() < len(steps) - 1 else steps[-1]
            n = int(np.clip(s_now - 12, 2, len(sm)))
            pts = [ax.c2p(a, np.clip(np.log10(b), -2.6, -1.0)) for a, b in zip(xs[:n:4], sm[:n:4])]
            if len(pts) < 2:
                return VMobject()
            return VMobject().set_points_as_corners(pts).set_stroke(C_DRIFT, 3)
        lc = always_redraw(curve)
        counter = always_redraw(lambda: txt(f"step {int(round(steps[int(u.get_value())]))}", 24, SOFT)
                                .move_to(panel.pt((0, 2.95))))
        note = tag("our toy reproduction: a small MLP generator, 2D data").move_to(panel.pt((0, -2.85)))
        title3 = txt("A toy run", 40).to_edge(UP, buff=0.4)
        self.say("Here is the whole loop on a 2D toy: a small network learns a spiral.\n"
                 "As the samples settle, the field fades and the loss falls.", wait=0, anims=[FadeIn(title3)])
        self.play(FadeIn(data), FadeIn(gen), FadeIn(note), Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(x_lab),
                  FadeIn(y_lab), run_time=1.0)
        self.add(field, lc, counter)
        self.play(u.animate.set_value(len(S) - 1), run_time=11.0, rate_func=linear)
        self.wait(1.0)
        fresh = cloud(panel, run["fresh"], C_DRIFT, r=0.03)
        one = tex(r"x = f_\theta(\epsilon)", 34, C_DRIFT).move_to(panel.pt((-1.4, 2.95)))
        one_l = txt("fresh noise, one pass", 22, C_DRIFT).next_to(one, RIGHT, buff=0.25)
        self.say("After training, sampling is one pass: fresh noise in, a new sample out.", wait=0,
                 anims=[FadeOut(gen), FadeOut(field), FadeOut(counter)])
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in fresh], lag_ratio=0.002), FadeIn(one), FadeIn(one_l),
                  run_time=1.6)
        self.wait(2.6)
        self.clear_all()


# --------------------------------------------------------------------------
# D06: why repulsion matters
# --------------------------------------------------------------------------
class D06_Repulsion(Explainer):
    TITLE = "Why repel? Mode collapse and the ablation"

    def construct(self):
        title = txt("Why repel?", 40).to_edge(UP, buff=0.4)
        ra, rf = toy.run("collapsed_attract"), toy.run("collapsed")
        pa, pf = Panel((-3.55, 0.45), 1.12), Panel((3.55, 0.45), 1.12)
        u = ValueTracker(0)
        parts = VGroup()
        for pnl, rr, name, col in ((pa, ra, "attraction only", C_DATA), (pf, rf, "attraction − repulsion", C_DRIFT)):
            parts.add(VGroup(frame_box(pnl, 2.75, 1.55), cloud(pnl, rr["data"][:700], C_DATA_L, r=0.026),
                             txt(name, 28, col).move_to(pnl.pt((0, 1.95)))))
        ga = follow(cloud(pa, ra["snaps"][0][:450], C_GEN, r=0.032), pa, ra["snaps"][:, :450], u, clip=(2.75, 1.55))
        gf = follow(cloud(pf, rf["snaps"][0][:450], C_GEN, r=0.032), pf, rf["snaps"][:, :450], u, clip=(2.75, 1.55))
        steps = rf["steps"]
        counter = always_redraw(lambda: txt(f"training step {int(round(steps[int(u.get_value())]))}", 24, SOFT)
                                .move_to([0, pa.pt((0, 1.95))[1], 0]))
        self.say("Start every generated sample on one of two data modes,\n"
                 "and train twice: with attraction only, and with the full drift.", wait=0, anims=[FadeIn(title)])
        self.play(FadeIn(parts), FadeIn(ga), FadeIn(gf), run_time=1.0)
        self.add(counter)
        self.wait(1.4)
        self.play(u.animate.set_value(len(steps) - 1), run_time=7.0, rate_func=linear)
        bad = txt("collapsed to a single point", 24, C_BAD).move_to(pa.pt((0, -1.9)))
        good = txt("both modes covered", 24, C_GOOD).move_to(pf.pt((0, -1.9)))
        self.say("Attraction alone pulls every sample to the nearest data, and the samples shrink to a point.\n"
                 "The other mode is never found. Repulsion spreads them until both modes are covered.", wait=0)
        self.play(FadeIn(bad), FadeIn(good), FadeOut(counter), run_time=0.8)
        self.wait(3.6)
        self.clear_all()

        # any start works
        names = (("between", "start between the modes"), ("far", "start far away"), ("collapsed", "start on one mode"))
        pans = [Panel((x, 0.55), 0.64) for x in (-4.6, 0.0, 4.6)]
        runs = [toy.run(n) for n, _ in names]
        v = ValueTracker(0)
        grp = VGroup()
        dots = VGroup()
        for pnl, rr, (_, lab) in zip(pans, runs, names):
            grp.add(VGroup(frame_box(pnl, 2.6, 2.5), cloud(pnl, rr["data"][:500], C_DATA_L, r=0.022),
                           txt(lab, 24, INK).move_to(pnl.pt((0, -2.95)))))
            dots.add(follow(cloud(pnl, rr["snaps"][0][:320], C_GEN, r=0.028), pnl, rr["snaps"][:, :320], v,
                            clip=(2.6, 2.5)))
        title2 = txt("Any start works", 40).to_edge(UP, buff=0.4)
        self.say("With both forces, the samples find both modes from any starting point,\n"
                 "as in the paper's two-dimensional examples.", wait=0, anims=[FadeIn(title2)])
        self.play(FadeIn(grp), FadeIn(dots), run_time=0.8)
        self.wait(0.6)
        self.play(v.animate.set_value(len(runs[0]["steps"]) - 1), run_time=6.0, rate_func=linear)
        self.wait(1.4)
        self.clear_all()

        # the ImageNet ablation (Table 1)
        title3 = txt("Balance matters on ImageNet too", 40).to_edge(UP, buff=0.4)
        rows = [("attraction − repulsion (default)", 8.46, C_GOOD), ("1.5 × attraction", 41.05, C_BAD),
                ("1.5 × repulsion", 46.28, C_BAD), ("2 × attraction", 86.16, C_BAD), ("2 × repulsion", 112.84, C_BAD),
                ("attraction only", 177.14, C_BAD)]
        bars, labels, values = hbars(rows, x0=-1.2, length_per_unit=6.0 / 177.14, bar_h=0.4, gap=0.22, size=24)
        chart = VGroup(bars, labels, values).move_to([0.2, 0.25, 0])
        head = txt("FID on ImageNet 256 (lower is better), ablation setting", 22, SOFT).next_to(chart, UP, buff=0.35)
        self.say("Scaling one side breaks the anti-symmetry. On ImageNet, FID goes from 8.5 to over 40,\n"
                 "and to 177 with attraction alone.", wait=0, anims=[FadeIn(title3)])
        self.play(FadeIn(head), FadeIn(labels), run_time=0.6)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15), run_time=1.8)
        self.play(FadeIn(values), run_time=0.6)
        self.add(tag("Table 1 of the paper: base model, 100 epochs").next_to(chart, DOWN, buff=0.3))
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# D07: drifting in feature space
# --------------------------------------------------------------------------
class D07_Features(Explainer):
    TITLE = "Drifting in feature space"

    @staticmethod
    def picture(width, shift=0.0, border=INK):
        """A schematic photo (sky, hill, sun, tree), centred at the origin; `shift` slides the content sideways."""
        h = width * 0.75
        bg = Rectangle(width=width, height=h, stroke_width=0).set_fill("#DCE8F2", 1)
        xs = np.linspace(-width / 2, width / 2, 40)
        cx, a, b = width * (0.15 + shift), width * 0.65, h * 0.42
        ys = np.maximum(-h * 0.5 + b * np.sqrt(np.clip(1 - ((xs - cx) / a) ** 2, 0, 1)), -h / 2)
        hill = Polygon(*[[x, y, 0] for x, y in zip(xs, ys)], [width / 2, -h / 2, 0], [-width / 2, -h / 2, 0],
                       stroke_width=0).set_fill("#9CC69B", 1)
        sun = Circle(radius=width * 0.09, stroke_width=0).set_fill("#F2C14E", 1).move_to(
            [width * (-0.25 + shift), h * 0.22, 0])
        trunk = Rectangle(width=width * 0.04, height=h * 0.2, stroke_width=0).set_fill("#7A5C3E", 1).move_to(
            [width * (0.2 + shift), h * 0.02, 0])
        crown = Circle(radius=width * 0.09, stroke_width=0).set_fill("#4E8F55", 1).move_to(
            [width * (0.2 + shift), h * 0.17, 0])
        frame = Rectangle(width=width, height=h, stroke_width=2.5, color=border)
        return VGroup(bg, hill, sun, trunk, crown, frame)

    def construct(self):
        title = txt("Drifting in feature space", 40).to_edge(UP, buff=0.4)
        a = self.picture(2.2, 0.0).move_to([-4.6, 1.0, 0])
        b = self.picture(2.2, 0.12).move_to([-1.9, 1.0, 0])
        pix = txt("pixel distance: large", 24, C_BAD).move_to([-3.25, -0.55, 0])
        enc = box("pretrained\nencoder  φ", INK, w=2.2, h=1.2, size=24).move_to([1.4, 1.0, 0])
        fs = Panel((4.9, 1.0), 1.0)
        fsb = frame_box(fs, 1.45, 1.1, color=SOFT)
        fa = Dot(fs.pt((-0.18, 0.1)), radius=0.09, color=C_DATA)
        fb = Dot(fs.pt((0.12, -0.05)), radius=0.09, color=C_DATA)
        feat = txt("feature distance: small", 24, C_GOOD).move_to([4.9, -0.55, 0])
        aa = arrow(b.get_right() + 0.1 * RIGHT, enc.get_left())
        ab = arrow(enc.get_right(), fsb.get_left())
        self.say("For images, distances between raw pixels say little about whether two images look alike.\n"
                 "Shift a picture a little, and the pixel distance jumps.", wait=0, anims=[FadeIn(title)])
        b0 = self.picture(2.2, 0.0).move_to(b)
        shift_l = txt("shifted a little", 22, SOFT).next_to(b, UP, buff=0.15)
        self.play(FadeIn(a), FadeIn(b0), run_time=0.8)
        self.wait(0.4)
        self.play(Transform(b0, b), FadeIn(shift_l), run_time=1.4)
        self.play(FadeIn(pix), run_time=0.6)
        self.wait(1.0)
        self.say("So the kernel and the drift are computed on features from a pretrained encoder,\n"
                 "where similar images land close together.", wait=0)
        self.play(GrowArrow(aa), FadeIn(enc), GrowArrow(ab), FadeIn(fsb), run_time=1.0)
        self.play(FadeIn(fa), FadeIn(fb), FadeIn(feat), run_time=0.8)
        self.wait(2.4)
        self.clear_all()

        # the pipeline
        gbox = box("generator  f", INK, w=1.9).move_to([-5.0, 1.6, 0])
        ebox = box("encoder  φ\n(frozen)", INK, w=2.0, h=1.1, size=22).move_to([0.5, 0.35, 0])
        gens = VGroup(*[self.picture(0.75, s, border=C_GEN) for s in (-0.05, 0.08, 0.02)]).arrange(RIGHT, buff=0.1)
        gens.move_to([-2.4, 1.6, 0])
        reals = VGroup(*[self.picture(0.75, s, border=C_DATA) for s in (0.0, -0.1, 0.1)]).arrange(RIGHT, buff=0.1)
        reals.move_to([-2.4, -0.9, 0])
        g_lab = txt("generated", 20, C_GEN).next_to(gens, UP, buff=0.1)
        r_lab = txt("real", 20, C_DATA).next_to(reals, DOWN, buff=0.1)
        fs = Panel((4.6, 0.35), 0.85)
        fsb = frame_box(fs, 2.6, 1.75, color=SOFT)
        fs_lab = txt("feature space", 22, SOFT).next_to(fsb, UP, buff=0.1)
        rng = np.random.default_rng(4)
        pos = rng.normal(0, 0.45, (60, 2)) + np.array([0.6, 0.35])
        neg = rng.normal(0, 0.45, (60, 2)) + np.array([-0.9, -0.55])
        inside = lambda P: P[(np.abs(P[:, 0]) < 2.3) & (np.abs(P[:, 1]) < 1.5)][:40]  # noqa: E731
        pos, neg = inside(pos), inside(neg)
        V = toy.drift(neg, pos, neg, taus=(0.2, 0.6))
        pd = cloud(fs, pos, C_DATA, r=0.05)
        nd = cloud(fs, neg, C_GEN, r=0.05)
        va = VGroup(*[vec(fs.pt(q), v * 0.45 * fs.s, C_DRIFT, sw=2.2, tip=0.09) for q, v in zip(neg, V)
                      if np.linalg.norm(v) > 0.01])
        a1 = arrow(gbox.get_right(), gens.get_left())
        a2 = arrow(gens.get_right(), ebox.get_left() + 0.25 * UP)
        a3 = arrow(reals.get_right(), ebox.get_left() + 0.25 * DOWN)
        a4 = arrow(ebox.get_right(), fsb.get_left())
        noise = tex(r"\epsilon", 34, SOFT).next_to(gbox, LEFT, buff=0.35)
        na = arrow(noise.get_right(), gbox.get_left(), buff=0.08)
        path_back = [(fsb.get_left(), ebox.get_right()), (ebox.get_left() + 0.25 * UP, gens.get_right()),
                     (gens.get_left(), gbox.get_right())]
        flashes = [ShowPassingFlash(Line(a, b).set_stroke(C_DRIFT, 7), time_width=0.6) for a, b in path_back]
        b_lab = txt("gradients flow back through φ into the generator", 22, C_DRIFT).move_to([-2.0, 2.62, 0])
        self.say("Generated and real images both go through the frozen encoder. The drift is computed\n"
                 "among their features, and the loss pulls each generated feature along its arrow.", wait=0)
        self.play(FadeIn(noise), GrowArrow(na), FadeIn(gbox), GrowArrow(a1), FadeIn(gens), FadeIn(g_lab), run_time=1.0)
        self.play(FadeIn(reals), FadeIn(r_lab), GrowArrow(a2), GrowArrow(a3), FadeIn(ebox), run_time=1.0)
        self.play(GrowArrow(a4), FadeIn(fsb), FadeIn(fs_lab), FadeIn(pd), FadeIn(nd), run_time=1.0)
        self.play(LaggedStart(*[GrowArrow(x) for x in va], lag_ratio=0.02), run_time=1.2)
        self.play(FadeIn(b_lab), Succession(*flashes), run_time=1.8)
        self.wait(1.0)
        fl = tex(r"\sum_j \mathbb{E}\Big[\big\|\phi_j(x) - \mathrm{stopgrad}\big(\phi_j(x) + "
                 r"\mathbf{V}(\phi_j(x))\big)\big\|^2\Big]", 34).move_to([0.4, -2.2, 0])
        fl_l = txt("one term per feature: every location, patch statistics, global mean and spread, at several depths",
                   20, SOFT).next_to(fl, UP, buff=0.12)
        self.say("Each image gives many features: every location, patch statistics, and global ones,\n"
                 "at several depths. Each gets its own drift loss, and they are summed.", wait=0,
                 anims=[FadeOut(reals), FadeOut(r_lab), FadeOut(a3)])
        self.play(Write(fl), FadeIn(fl_l), run_time=1.4)
        self.wait(2.6)
        self.say("The encoder is only used during training. Sampling is still one pass of the generator.",
                 wait=2.6)
        self.clear_all()

        # encoder ablation (Table 3)
        title2 = txt("Better features, better samples", 40).to_edge(UP, buff=0.4)
        rows = [("SimCLR", 11.05, C_NOISE), ("MoCo v2", 8.41, C_NOISE), ("latent-MAE (default)", 8.46, C_DATA),
                ("latent-MAE, wider", 6.30, C_DATA), ("+ longer pretraining", 4.28, C_DATA),
                ("+ classifier fine-tuning", 3.36, C_GOOD)]
        bars, labels, values = hbars(rows, x0=-0.4, length_per_unit=6.0 / 11.05, bar_h=0.4, gap=0.22, size=24)
        chart = VGroup(bars, labels, values).move_to([0.3, 0.3, 0])
        head = txt("FID on ImageNet 256 by feature encoder (lower is better)", 22, SOFT).next_to(chart, UP, buff=0.35)
        self.say("The choice of encoder matters a lot. Without any feature encoder,\n"
                 "the authors could not make the method work on ImageNet at all.", wait=0, anims=[FadeIn(title2)])
        self.play(FadeIn(head), FadeIn(labels), run_time=0.6)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15), run_time=1.8)
        self.play(FadeIn(values), run_time=0.6)
        self.add(tag("Table 3 of the paper: base model, 100 epochs").next_to(chart, DOWN, buff=0.3))
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# D08: guidance through the negatives
# --------------------------------------------------------------------------
class D08_Guidance(Explainer):
    TITLE = "Guidance, moved into training"

    def construct(self):
        title = txt("Guidance, moved into training", 40).to_edge(UP, buff=0.4)
        e1 = tex(r"\text{positives:}\quad y^+ \sim p_{\text{data}}(\cdot \mid c)", 38, C_DATA)
        e2 = tex(r"\text{negatives:}\quad \tilde q(\cdot\mid c) = (1-\gamma)\, q_\theta(\cdot\mid c)"
                 r" + \gamma\, p_{\text{data}}(\cdot\mid\varnothing)", 38, C_GEN)
        e3 = tex(r"\tilde q = p_{\text{data}}(\cdot\mid c) \;\Rightarrow\; q_\theta(\cdot\mid c) = "
                 r"\alpha\, p_{\text{data}}(\cdot\mid c) - (\alpha-1)\, p_{\text{data}}(\cdot\mid\varnothing),"
                 r"\quad \alpha = \tfrac{1}{1-\gamma}", 38, C_DRIFT)
        for e in (e1, e2, e3):
            if e.width > 12.8:
                e.scale_to_fit_width(12.8)
        eqs = VGroup(e1, e2, e3).arrange(DOWN, buff=0.42, aligned_edge=LEFT).move_to([0, 1.45, 0])
        self.say("For a class c, the positives are real images of that class. The negatives are the\n"
                 "generated samples, mixed with a fraction γ of real images from any class.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(e1), run_time=0.7)
        self.play(FadeIn(e2), run_time=0.9)
        self.wait(2.4)
        self.say("At equilibrium, the generator learns α times the class distribution, minus α − 1 times\n"
                 "the unconditional one. That is the form of classifier-free guidance.", wait=0)
        self.play(Write(e3), run_time=1.6)
        self.wait(2.8)

        ax = Axes(x_range=[-4, 4, 1], y_range=[0, 1.3, 0.5], x_length=9.0, y_length=2.5, tips=False,
                  axis_config={"color": INK, "stroke_width": 2, "include_ticks": False}).move_to([0, -1.2, 0])
        xs = np.linspace(-4, 4, 400)
        g = lambda m, s=0.6: np.exp(-0.5 * ((xs - m) / s) ** 2)  # noqa: E731
        p_u = (g(-2.1) + g(-0.7) + g(0.7) + g(2.1)) / 4
        p_c = g(0.7)

        def norm(y):
            return y / np.trapezoid(y, xs)

        p_u_n, p_c_n = norm(p_u), norm(p_c)
        scale = 1.0 / p_c_n.max()

        def line(y, col, sw=3, op=1.0):
            return VMobject().set_points_as_corners([ax.c2p(a, b * scale) for a, b in zip(xs, y)]).set_stroke(col, sw, op)

        alpha = ValueTracker(1.0)

        def guided():
            a = alpha.get_value()
            y = np.clip(a * p_c_n - (a - 1) * p_u_n, 0, None)
            return line(norm(y), C_DRIFT, 4)
        lu = line(p_u_n, C_NOISE, 3)
        lc = line(p_c_n, C_DATA, 3, 0.8)
        lg = always_redraw(guided)
        lab_u = tex(r"p(\cdot\mid\varnothing)", 30, C_NOISE).move_to(ax.c2p(-2.6, 0.55))
        lab_c = tex(r"p(\cdot\mid c)", 30, C_DATA).move_to(ax.c2p(2.15, 0.9))
        a_lab = always_redraw(lambda: tex(rf"\alpha = {alpha.get_value():.1f}", 32, C_DRIFT).move_to(ax.c2p(3.3, 1.15)))
        self.say("Raising α trades variety for fidelity, as guidance does in diffusion models.\n"
                 "Because α is an input to the generator, it is picked at sampling time: still one pass.", wait=0)
        self.play(Create(ax), Create(lu), Create(lc), FadeIn(lab_u), FadeIn(lab_c), run_time=1.0)
        self.add(lg, a_lab)
        self.play(alpha.animate.set_value(3.0), run_time=3.0, rate_func=there_and_back_with_pause)
        self.play(alpha.animate.set_value(2.0), run_time=1.2)
        self.add(tag("schematic: four 1D classes; negative parts clipped").next_to(ax, DOWN, buff=0.15))
        self.wait(2.2)
        self.clear_all()


# --------------------------------------------------------------------------
# D09: results
# --------------------------------------------------------------------------
class D09_Results(Explainer):
    TITLE = "Results"

    def construct(self):
        title = txt("ImageNet 256 × 256: quality against network passes", 38).to_edge(UP, buff=0.4)
        ax = Axes(x_range=[-0.3, 3.0, 1], y_range=[1.0, 3.6, 0.5], x_length=8.8, y_length=4.1, tips=False,
                  axis_config={"color": INK, "stroke_width": 2}).move_to([-0.6, 0.4, 0])
        xt = VGroup(*[txt(s, 22, SOFT).next_to(ax.c2p(e, 1.0), DOWN, buff=0.15)
                      for e, s in ((0, "1"), (1, "10"), (2, "100"), (3, "1000"))])
        yt = VGroup(*[txt(f"{v:.1f}", 22, SOFT).next_to(ax.c2p(-0.3, v), LEFT, buff=0.12)
                      for v in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)])
        x_lab = txt("network passes per image (log scale)", 22, SOFT).next_to(ax, DOWN, buff=0.5)
        y_lab = txt("FID (lower is better)", 22, SOFT).rotate(PI / 2).next_to(ax, LEFT, buff=0.75)
        multi = [("DiT-XL/2", 500, 2.27, RIGHT), ("SiT-XL/2", 500, 2.06, RIGHT),
                 ("SiT-XL/2 + REPA", 500, 1.42, RIGHT, 0.075), ("LightningDiT-XL/2", 500, 1.35, RIGHT, -0.075),
                 ("RAE + DiT-DH-XL/2", 100, 1.13, LEFT)]
        one = [("MeanFlow-XL/2", 1, 3.43, RIGHT), ("AdvFlow-XL/2", 1, 2.38, RIGHT), ("iMeanFlow-XL/2", 1, 1.72, RIGHT)]

        def point(name, n, f, d, nudge=0.0, col=INK, r=0.08, size=20):
            p = ax.c2p(np.log10(n), f)
            dot = Dot(p, radius=r, color=col)
            lab = txt(f"{name}  {f:.2f}", size, col).next_to(dot, d, buff=0.14)
            lab.shift((ax.c2p(0, f + nudge)[1] - p[1]) * UP)
            return VGroup(dot, lab)

        pm = VGroup(*[point(*m, col=C_NOISE) for m in multi])
        po = VGroup(*[point(*o, col=C_GEN) for o in one])
        pd = point("Drifting L/2", 1, 1.54, RIGHT, col=C_DRIFT, r=0.11, size=24)
        top = ax.c2p(0, 3.6)
        off = VGroup(Arrow(top + 0.05 * UP, top + 0.42 * UP, buff=0, color=C_GEN, stroke_width=3, tip_length=0.12,
                           max_tip_length_to_length_ratio=0.4),
                     txt("off the chart: iCT 34.2 · Shortcut 10.6", 20, C_GEN))
        off[1].next_to(off[0], RIGHT, buff=0.12)
        legend = VGroup(*[VGroup(Dot(radius=0.07, color=c), txt(s, 22, c)).arrange(RIGHT, buff=0.15) for c, s in
                          ((C_NOISE, "diffusion / flow, many passes"), (C_GEN, "other one-pass methods"),
                           (C_DRIFT, "drifting"))]).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        legend.move_to([6.75, 2.05, 0], aligned_edge=RIGHT)
        self.say("On ImageNet at 256 by 256 pixels, diffusion and flow models reach FIDs between 1.1 and 2.3\n"
                 "using a hundred to five hundred network passes per image.", wait=0, anims=[FadeIn(title)])
        self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(x_lab), FadeIn(y_lab), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(p) for p in pm], lag_ratio=0.2), FadeIn(legend[0]), run_time=1.4)
        self.wait(1.6)
        self.say("Earlier one-pass methods trail behind. A drifting model reaches 1.54 in a single pass,\n"
                 "the best one-step result in the paper's comparison, and within the many-step models' range.", wait=0)
        self.play(LaggedStart(*[FadeIn(p) for p in po], lag_ratio=0.2), FadeIn(off), FadeIn(legend[1]), run_time=1.2)
        self.play(FadeIn(pd), FadeIn(legend[2]), Flash(pd[0], color=C_DRIFT, flash_radius=0.25), run_time=1.0)
        self.add(tag("a selection from Table 5 of the paper\n(latent space, FID on 50K images)")
                 .next_to(legend, DOWN, buff=0.25).align_to(legend, RIGHT))
        self.wait(3.4)
        self.clear_all()

        # pixel space
        title2 = txt("Straight in pixels, without an autoencoder", 40).to_edge(UP, buff=0.4)
        hdr = ["", "FID", "passes", "compute per image"]
        data = [("Drifting L/16", "1.61", "1", "87 GFLOPs"), ("StyleGAN-XL", "2.30", "1", "1574 GFLOPs"),
                ("PixelDiT/16", "1.61", "400", "–")]
        cols = [-3.6, 0.0, 2.0, 4.4]
        tbl = VGroup()
        for j, h in enumerate(hdr):
            tbl.add(txt(h, 24, SOFT).move_to([cols[j], 1.4, 0]))
        for i, row in enumerate(data):
            col = C_DRIFT if i == 0 else INK
            for j, cell in enumerate(row):
                tbl.add(txt(cell, 28, col).move_to([cols[j], 0.6 - 0.75 * i, 0]))
        rule = Line([-5.4, 1.05, 0], [5.6, 1.05, 0], color=FAINT, stroke_width=2)
        self.say("It also works directly on pixels: FID 1.61 in one pass, matching a 400-pass pixel\n"
                 "diffusion model, and at a fraction of the compute of StyleGAN-XL.", wait=0, anims=[FadeIn(title2)])
        self.play(FadeIn(tbl), Create(rule), run_time=1.0)
        self.add(tag("Table 5 (right) and Section 5.2 of the paper; dash: not listed").move_to([0, -1.75, 0]))
        self.wait(3.6)
        self.clear_all()

        # robot control (Table 7)
        title3 = txt("Robot control: 1 pass against 100", 40).to_edge(UP, buff=0.4)
        tasks = [("Lift", 0.98, 1.00), ("Can", 0.96, 0.98), ("ToolHang", 0.30, 0.38), ("PushT", 0.91, 0.86),
                 ("BlockPush", 0.36, 0.56), ("Kitchen", 0.99, 0.96)]
        base_y, hmax, w = -1.55, 3.4, 0.55
        grp = VGroup()
        for i, (name, dp, dr) in enumerate(tasks):
            x = -5.0 + 2.0 * i
            b1 = Rectangle(width=w, height=hmax * dp, stroke_width=0).set_fill(C_NOISE, 0.85).move_to(
                [x - w / 2 - 0.03, base_y + hmax * dp / 2, 0])
            b2 = Rectangle(width=w, height=hmax * dr, stroke_width=0).set_fill(C_DRIFT, 0.85).move_to(
                [x + w / 2 + 0.03, base_y + hmax * dr / 2, 0])
            v1 = txt(f"{dp:.2f}", 18, SOFT).next_to(b1, UP, buff=0.06)
            v2 = txt(f"{dr:.2f}", 18, C_DRIFT).next_to(b2, UP, buff=0.06)
            lab = txt(name, 22).move_to([x, base_y - 0.3, 0])
            grp.add(VGroup(b1, b2, v1, v2, lab))
        axis = Line([-6.2, base_y, 0], [6.2, base_y, 0], color=INK, stroke_width=2)
        legend = VGroup(VGroup(Square(0.22, stroke_width=0).set_fill(C_NOISE, 0.85), txt("diffusion policy, 100 passes", 22)),
                        VGroup(Square(0.22, stroke_width=0).set_fill(C_DRIFT, 0.85), txt("drifting policy, 1 pass", 22,
                                                                                          C_DRIFT)))
        for item in legend:
            item.arrange(RIGHT, buff=0.15)
        legend.arrange(RIGHT, buff=0.8).move_to([0, 2.55, 0])
        self.say("As a robot policy, one drifting pass is roughly on par with a 100-pass diffusion policy:\n"
                 "ahead on some tasks, behind on others.", wait=0, anims=[FadeIn(title3)])
        self.play(Create(axis), FadeIn(legend), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(g, shift=0.1 * UP) for g in grp], lag_ratio=0.12), run_time=1.6)
        self.add(tag("success rate, state-based inputs (BlockPush phase 1, Kitchen phase 4); Table 6 of the paper")
                 .move_to([0, -2.3, 0]))
        self.wait(3.6)
        self.clear_all()


# --------------------------------------------------------------------------
# D10: context and open questions
# --------------------------------------------------------------------------
class D10_Context(Explainer):
    TITLE = "Where drifting fits"

    def card(self, center, head, body, col):
        r = RoundedRectangle(width=6.6, height=2.2, corner_radius=0.14, color=FAINT, stroke_width=2).move_to(center)
        r.set_fill("#F3F0E8", 1)
        h = txt(head, 30, col).move_to(r.get_top() + 0.45 * DOWN).align_to(r, LEFT).shift(0.35 * RIGHT)
        b = txt(body, 24, INK, line_spacing=0.9)
        if b.width > 6.0:
            b.scale_to_fit_width(6.0)
        b.next_to(h, DOWN, buff=0.22).align_to(h, LEFT)
        return VGroup(r, h, b)

    def construct(self):
        title = txt("Where drifting fits", 40).to_edge(UP, buff=0.4)
        cards = [self.card([-3.45, 1.4, 0], "Diffusion and flow", "Iterate when sampling, over many passes.\n"
                           "Drifting iterates during training instead.", C_NOISE),
                 self.card([3.45, 1.4, 0], "GANs", "Also one pass, but trained against a learned\n"
                           "discriminator. Drifting has no adversary.", C_GEN),
                 self.card([-3.45, -1.0, 0], "MMD", "With an unnormalized kernel, the field is an\n"
                           "MMD gradient. Plain MMD scores FID 215 in\n"
                           "the paper's test; drifting's design: 8.5.", C_DATA),
                 self.card([3.45, -1.0, 0], "Contrastive learning", "Positives and negatives, weighted by a softmax,\n"
                           "much like the InfoNCE loss.", C_DRIFT)]
        self.say("How does this relate to familiar ideas? Diffusion iterates at sampling time.\n"
                 "GANs sample in one pass, but need a learned adversary.", wait=0, anims=[FadeIn(title)])
        self.play(FadeIn(cards[0], shift=0.1 * UP), run_time=0.7)
        self.play(FadeIn(cards[1], shift=0.1 * UP), run_time=0.7)
        self.wait(2.4)
        self.say("The field also echoes kernel methods like MMD, and contrastive learning,\n"
                 "with its positives, negatives and softmax weights.", wait=0)
        self.play(FadeIn(cards[2], shift=0.1 * UP), run_time=0.7)
        self.play(FadeIn(cards[3], shift=0.1 * UP), run_time=0.7)
        self.wait(2.8)
        self.clear_all()

        title2 = txt("Open questions", 40).to_edge(UP, buff=0.4)
        items = [("Zero drift implies a match?", "Not proven in general: the converse of the equilibrium result."),
                 ("A feature encoder is required", "On ImageNet, the method did not work without one."),
                 ("Early design choices", "Field, kernel, encoder and architecture may remain sub-optimal,\n"
                                          "in the authors' words.")]
        rows = VGroup()
        for h, b in items:
            rows.add(VGroup(txt(h, 32, C_DRIFT), txt(b, 25, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to([0, 0.3, 0])
        self.say("And the paper is candid about what is open: whether zero drift implies a match,\n"
                 "the reliance on a pretrained encoder, and how far the design is from optimal.", wait=0,
                 anims=[FadeIn(title2)])
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in rows], lag_ratio=0.35), run_time=2.0)
        self.wait(3.6)
        self.clear_all()


# --------------------------------------------------------------------------
# D11: recap
# --------------------------------------------------------------------------
class D11_Recap(Explainer):
    TITLE = "Recap"

    def construct(self):
        self.play(FadeIn(txt("Recap", 40).to_edge(UP, buff=0.4)), run_time=0.6)
        points = [
            ("Iterate during training, not sampling: samples drift as the network learns.", C_DRIFT),
            ("The drift is attraction to data minus repulsion from generated samples.", C_DATA),
            ("It is anti-symmetric, so it vanishes when the two distributions match.", C_GEN),
            ("The loss regresses each sample onto its frozen, drifted copy.", C_DRIFT),
            ("For images, drift in a pretrained feature space: one pass, FID 1.54.", C_GOOD),
        ]
        rows = VGroup()
        for s, col in points:
            rows.add(VGroup(Dot(radius=0.09, color=col), txt(s, 30)).arrange(RIGHT, buff=0.35))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([0, 0.95, 0])
        if rows.width > 13.0:
            rows.scale_to_fit_width(13.0)
        for (text, _), r in zip(points, rows):
            self.narrate(text)
            self.play(FadeIn(r, shift=0.15 * RIGHT), run_time=0.8)
            self.wait(2.2)
        t_tag = "Many steps in training. One step to sample."
        self.narrate(t_tag)
        tagline = txt(t_tag, 42, C_DRIFT).move_to([0, -1.75, 0])
        self.play(Write(tagline), run_time=1.8)
        self.wait(2.0)
        credits = txt(
            "M. Deng, H. Li, T. Li, Y. Du and K. He, “Generative Modeling via Drifting”, arXiv:2602.04770 (2026).\n"
            "Numbers are from the paper. The 2D toys are our own small reproductions with the paper's loss and field;\n"
            "the pictures and 1D curves are schematic.",
            17, SOFT).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(credits))
        self.wait(4.5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.2)
