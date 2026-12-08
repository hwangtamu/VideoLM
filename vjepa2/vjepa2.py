"""A 3Blue1Brown-style introduction to V-JEPA 2 (Assran et al., Meta FAIR, 2025).

  V01 Hook: predicting what happens next is a test of understanding.
  V02 What to predict: pixels hedge into a blur; representations can drop the unpredictable.
  V03 The recipe: mask big tubes, encode the rest, predict hidden representations, compare with a moving-average target.
  V04 Scale: data, model size, training length, resolution (with a cool-down).
  V05 Understand: a frozen encoder and a small attentive probe.
  V06 Predict and answer: action anticipation; alignment with a language model.
  V07 World model: V-JEPA 2-AC, an action-conditioned predictor trained on under 62 hours of robot video.
  V08 Plan: search action sequences in representation space (cross-entropy method, receding horizon).
  V09 Limits: camera sensitivity, long horizons, image goals.
  V10 Recap.

The diver is the synthetic one from ../explainer/diver.py; the robot arm is a schematic, and its planner
is a real cross-entropy-method search over a toy model. Numbers on screen are from the V-JEPA 2 paper
(arXiv:2506.09985) and Meta's announcement (the 65-80% pick-and-place range). Render with ./render.sh,
or one scene with `manim -ql vjepa2.py V03_Recipe`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "explainer"))
import diver as D  # noqa: E402
from style import (C_ACC, C_ACT, C_BAD, C_DIM, C_ENC, C_FAINT, C_TGT, C_TOK, C_WARN, Explainer,  # noqa: E402
                   tag, txt)


# --------------------------------------------------------------------------
# Small drawing helpers
# --------------------------------------------------------------------------
def box(label: str, color, w: float = 2.3, h: float = 0.9, size: float = 22) -> VGroup:
    r = RoundedRectangle(width=w, height=h, corner_radius=0.12, color=color, stroke_width=2.5)
    r.set_fill(color, 0.08)
    t = txt(label, size).move_to(r)
    if t.width > w - 0.2:
        t.scale_to_fit_width(w - 0.2)
    return VGroup(r, t)


def tokens(cols: int, rows: int, color, size: float = 0.2, gap: float = 0.05, opacity: float = 0.9) -> VGroup:
    g = VGroup(*[Square(size).set_fill(color, opacity).set_stroke(width=0) for _ in range(cols * rows)])
    return g.arrange_in_grid(rows=rows, cols=cols, buff=gap)


def arrow(a, b, color=GREY_B, sw: float = 3, buff: float = 0.1) -> Arrow:
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw, max_tip_length_to_length_ratio=0.15)


# --------------------------------------------------------------------------
# A schematic robot arm on a table, used in V07-V09
# --------------------------------------------------------------------------
TABLE_Y = -1.3
BASE = np.array([-2.2, TABLE_Y + 0.35])
L1, L2 = 2.0, 1.8
CUP_H = 0.55
CUP0 = np.array([1.1, TABLE_Y])                  # cup bottom-centre
GRASP = np.array([CUP0[0], TABLE_Y + CUP_H + 0.12])
START = np.array([-0.9, 1.6])


def ik(p) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(p, dtype=float) - BASE
    r = float(np.clip(np.linalg.norm(d), 1e-6, L1 + L2 - 1e-3))
    d = d / max(np.linalg.norm(d), 1e-9) * r
    c2 = (r ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    q2 = -np.arccos(np.clip(c2, -1.0, 1.0))      # elbow up
    q1 = np.arctan2(d[1], d[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    elbow = BASE + L1 * np.array([np.cos(q1), np.sin(q1)])
    tip = elbow + L2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
    return elbow, tip


def cup_mob(bottom, color=C_WARN) -> Polygon:
    x, y = bottom
    pts = [[x - 0.2, y, 0], [x + 0.2, y, 0], [x + 0.26, y + CUP_H, 0], [x - 0.26, y + CUP_H, 0]]
    return Polygon(*pts, stroke_width=0).set_fill(color, 1)


def arm_mob(p, closed: bool = False, color=GREY_A, sw: float = 9.0, opacity: float = 1.0) -> VGroup:
    elbow, tip = ik(p)
    links = VMobject(joint_type=LineJointType.ROUND)
    links.set_points_as_corners([np.array([*q, 0.0]) for q in (BASE, elbow, tip)])
    links.set_stroke(color, width=sw, opacity=opacity)
    links.set_cap_style(CapStyleType.ROUND)
    half = 0.14 if closed else 0.28
    palm = Line([tip[0] - 0.3, tip[1], 0], [tip[0] + 0.3, tip[1], 0]).set_stroke(color, sw * 0.7, opacity)
    fingers = VGroup(*[Line([tip[0] + s * half, tip[1], 0], [tip[0] + s * half, tip[1] - 0.42, 0])
                       .set_stroke(color, sw * 0.6, opacity) for s in (-1, 1)])
    joints = VGroup(*[Dot([*q, 0], radius=0.07 * sw / 9, color=GREY_B).set_opacity(opacity) for q in (BASE, elbow)])
    return VGroup(links, palm, fingers, joints)


def table_mob(sw: float = 4.0) -> VGroup:
    top = Line([-2.9, TABLE_Y, 0], [2.9, TABLE_Y, 0], color=GREY_C, stroke_width=sw)
    ped = Rectangle(width=0.5, height=0.35, stroke_width=0).set_fill(GREY_D, 1)
    ped.move_to([BASE[0], TABLE_Y + 0.175, 0])
    return VGroup(top, ped)


def robot_world(p, cup_bottom=CUP0, closed: bool = False, sw: float = 9.0) -> VGroup:
    return VGroup(table_mob(sw * 0.45), cup_mob(cup_bottom), arm_mob(p, closed, sw=sw))


def robot_frame(p, cup_bottom=CUP0, closed: bool = False, width: float = 2.0, border=WHITE) -> VGroup:
    """A camera's-eye thumbnail of the robot scene, centred at the origin."""
    k = width / 6.2
    world = robot_world(p, cup_bottom, closed, sw=9.0 * k * 1.6)
    world.shift(-np.array([0.0, 0.55, 0.0])).scale(k, about_point=ORIGIN)
    bg = Rectangle(width=width, height=width * 0.72, stroke_width=0).set_fill(D.SKY, 1)
    frame = Rectangle(width=width, height=width * 0.72, stroke_width=2, color=border)
    return VGroup(bg, world, frame)


# --------------------------------------------------------------------------
# V01: the hook
# --------------------------------------------------------------------------
class V01_Hook(Explainer):
    TITLE = "What happens next?"

    def construct(self):
        title = txt("V-JEPA 2", 76)
        sub = txt("learning to understand, predict and plan by watching video", 30, C_DIM)
        VGroup(title, sub).arrange(DOWN, buff=0.4)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(sub, shift=0.15 * UP))
        self.wait(2.0)
        self.play(FadeOut(title), FadeOut(sub))

        clock = ValueTracker(1.5)
        back, front = D.world_back(), D.world_front()
        diver = always_redraw(lambda: D.diver_at(clock.get_value()))
        splash = always_redraw(lambda: D.splash_at(clock.get_value()))
        self.play(FadeIn(back), FadeIn(front))
        self.add(back, diver, front, splash)
        self.say("Watch the dive, and stop just before the end.", wait=0)
        self.play(clock.animate.set_value(3.45), run_time=4.4, rate_func=linear)
        q = txt("What happens next?", 42, C_ACC).move_to([-3.6, 1.2, 0])
        self.play(Write(q), run_time=1.0)
        self.say("You know what comes next without seeing it: a head-first entry, and a splash.", wait=1.2)
        self.play(clock.animate.set_value(4.4), run_time=2.0, rate_func=linear)
        self.say("Predicting what you can't see is a test of understanding.\n"
                 "Can a model learn it just by watching video?", wait=2.6)
        self.clear_all()

        head = txt("V-JEPA 2", 50).move_to([0, 2.5, 0])
        cite = txt("Assran et al., Meta FAIR, 2025", 24, C_DIM).next_to(head, DOWN, buff=0.18)
        words = VGroup(*[txt(w, 42, c) for w, c in (("understand", C_ENC), ("predict", C_ACC), ("plan", C_TGT))])
        words.arrange(RIGHT, buff=1.5).move_to([0, 0.35, 0])
        arrows = VGroup(*[arrow(words[i].get_right(), words[i + 1].get_left(), buff=0.25) for i in range(2)])
        fact = txt("trained on over a million hours of video, with no labels", 28, C_DIM).move_to([0, -1.25, 0])
        self.say("V-JEPA 2, from Meta, learns from over a million hours of video, with no labels at all.", wait=0,
                 anims=[FadeIn(head), FadeIn(cite)])
        self.play(FadeIn(fact))
        self.wait(1.8)
        self.say("The same model goes on to understand video, to predict it,\n"
                 "and, with a little robot data, to plan actions.", wait=0)
        self.play(LaggedStart(FadeIn(words[0]), GrowArrow(arrows[0]), FadeIn(words[1]), GrowArrow(arrows[1]),
                              FadeIn(words[2]), lag_ratio=0.4), run_time=2.4)
        self.wait(2.4)
        self.say("Let's build it up from one idea: what, exactly, should a model predict?", wait=2.2)
        self.clear_all()


# --------------------------------------------------------------------------
# V02: pixels or representations
# --------------------------------------------------------------------------
class V02_WhatToPredict(Explainer):
    TITLE = "Predict pixels, or predict meaning?"
    COLS, ROWS = 24, 15

    def splash_variant(self, base: np.ndarray, seed: int) -> np.ndarray:
        """The same entry with a differently shaped splash: random droplets above the water."""
        t = 3.86
        rng = np.random.default_rng(seed)
        cx, cy = D.camera_center(t)
        col = int((D.ENTRY_X - (cx - D.WIN_W / 2)) / D.WIN_W * self.COLS)
        row_w = int((D.WATER_Y - (cy - D.WIN_H / 2)) / D.WIN_H * self.ROWS)
        out = base.copy()
        for _ in range(16):
            r = row_w + 1 + int(rng.exponential(2.2))
            c = col + int(rng.normal(0, 2.6))
            if 0 <= r < self.ROWS and 0 <= c < self.COLS:
                out[r, c] = 0.15 * out[r, c] + 0.85 * D.SPLASH_COLOR.to_rgb()
        return out

    def grid(self, rgb: np.ndarray, width: float, border=WHITE) -> VGroup:
        rows, cols, _ = rgb.shape
        height = width * 10 / 16
        pw, ph = width / cols, height / rows
        g = VGroup()
        for r in range(rows):
            for c in range(cols):
                colr = ManimColor.from_rgb(np.clip(rgb[r, c], 0, 1))
                sq = Rectangle(width=pw, height=ph).set_fill(colr, 1).set_stroke(colr, width=0.6)
                g.add(sq.move_to([-width / 2 + (c + 0.5) * pw, -height / 2 + (r + 0.5) * ph, 0]))
        g.add(Rectangle(width=width, height=height, stroke_width=2, color=border))
        return g

    def construct(self):
        title = txt("What should a model predict?", 40).to_edge(UP, buff=0.4)
        base = D.pixel_colors(3.86, self.COLS, self.ROWS)
        variants = [self.splash_variant(base, s) for s in (1, 2, 3)]
        w = 2.5
        futures = VGroup(*[self.grid(v, w) for v in variants]).arrange(RIGHT, buff=0.3).move_to([-2.75, 1.25, 0])
        labels = VGroup(*[txt(f"possible future {k}", 20, C_DIM).next_to(f, DOWN, buff=0.12)
                          for k, f in enumerate(futures, 1)])
        avg = self.grid(np.mean(variants, axis=0), w, border=C_BAD).move_to([4.35, 1.25, 0])
        avg_lab = txt("pixel prediction:\nthe average, a blur", 22, C_BAD).next_to(avg, DOWN, buff=0.12)
        mse = MathTex(r"\arg\min_{\hat y}\ \mathbb{E}\,\|\hat y - y\|^2 \;=\; \mathbb{E}[\,y\,]", font_size=40)
        mse.move_to([0, -1.25, 0])
        self.say("Here are three possible futures: the same entry,\nwith splashes that differ in every detail.", wait=0,
                 anims=[FadeIn(title)])
        self.play(LaggedStart(*[FadeIn(f) for f in futures], lag_ratio=0.3), FadeIn(labels), run_time=1.6)
        self.wait(2.0)
        self.say("Train a model to predict pixels with squared error, and it hedges:\n"
                 "its best guess is the average of the futures. A blur.", wait=0)
        self.play(FadeIn(avg), FadeIn(avg_lab), Write(mse), run_time=1.6)
        self.wait(3.0)
        self.say("Those details can't be predicted from the past,\nand they don't matter for understanding the dive.",
                 wait=2.8)
        self.play(FadeOut(avg), FadeOut(avg_lab), FadeOut(mse), run_time=0.6)

        panel = RoundedRectangle(width=4.6, height=3.6, corner_radius=0.15, color=C_ENC, stroke_width=2)
        panel.move_to([4.45, 0.75, 0])
        plab = txt("representation space", 22, C_ENC).next_to(panel, UP, buff=0.1)
        cluster = VGroup(*[Dot(panel.get_center() + np.array([0.6 + dx, 0.55 + dy, 0]), radius=0.09, color=C_TGT)
                           for dx, dy in ((-0.15, 0.05), (0.1, -0.1), (0.05, 0.15))])
        clab = txt("“the diver is in the water”", 20, C_TGT).next_to(cluster, DOWN, buff=0.15)
        far = Dot(panel.get_center() + np.array([-1.2, -0.9, 0]), radius=0.09, color=C_DIM)
        flab = txt("“still in the air”", 20, C_DIM).next_to(far, UP, buff=0.12)
        links = VGroup(*[ArcBetweenPoints(f.get_top(), d.get_center(), angle=-0.5).set_stroke(C_TGT, 1.5, 0.55)
                         for f, d in zip(futures, cluster)])
        self.say("So predict an abstract representation instead. An encoder maps all three futures\n"
                 "close together: the diver is in the water.", wait=0)
        self.play(Create(panel), FadeIn(plab), *[f[-1].animate.set_color(C_TGT) for f in futures], run_time=1.0)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in cluster], lag_ratio=0.2), Create(links), run_time=1.4)
        self.play(FadeIn(clab), FadeIn(far), FadeIn(flab), run_time=0.8)
        self.wait(2.4)
        name = txt("Joint-Embedding Predictive Architecture: JEPA", 32, C_ACC).move_to([0, -1.55, 0])
        self.say("The encoder can drop what is unpredictable and keep what matters.\n"
                 "That is the idea behind a joint-embedding predictive architecture, or JEPA.", wait=0)
        self.play(Write(name), run_time=1.6)
        self.wait(3.0)
        self.clear_all()


# --------------------------------------------------------------------------
# V03: the recipe
# --------------------------------------------------------------------------
class V03_Recipe(Explainer):
    TITLE = "The recipe: mask, encode, predict, compare"
    COLS, ROWS = 4, 3
    MASKED = {(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 2)}

    def cells(self, frame, cols, rows, which=None, color=C_TOK, fill=0.0, sw=1.0):
        w, h = frame.width, frame.height
        c0 = frame.get_center()
        g = VGroup()
        for c in range(cols):
            for r in range(rows):
                if which is not None and (c, r) not in which:
                    continue
                sq = Rectangle(width=w / cols, height=h / rows, stroke_color=color, stroke_width=sw)
                sq.set_fill(BLACK, fill)
                sq.move_to(c0 + np.array([-w / 2 + (c + 0.5) * w / cols, h / 2 - (r + 0.5) * h / rows, 0]))
                g.add(sq)
        return g

    def construct(self):
        title = txt("The recipe", 40).to_edge(UP, buff=0.4)
        ts = np.linspace(1.9, 3.55, 8)
        frames = VGroup(*[D.snapshot(t, 1.38) for t in ts]).arrange(RIGHT, buff=0.08).move_to([0, 2.2, 0])
        grids = VGroup(*[self.cells(f, self.COLS, self.ROWS) for f in frames])
        masks = VGroup(*[self.cells(f, self.COLS, self.ROWS, self.MASKED, color=C_ACC, fill=0.88, sw=1.5)
                         for f in frames])
        time_lab = txt("time →", 20, C_DIM).next_to(frames, DOWN, buff=0.1).align_to(frames, RIGHT)
        tube_lab = tag("one token: a 16 × 16 patch, two frames deep").next_to(frames, DOWN, buff=0.1).align_to(frames, LEFT)
        self.say("V-JEPA 2 cuts a clip into tokens: small patches, two frames deep.", wait=0, anims=[FadeIn(title)])
        self.play(LaggedStart(*[FadeIn(f) for f in frames], lag_ratio=0.08), run_time=1.2)
        self.play(Create(grids), FadeIn(time_lab), FadeIn(tube_lab), run_time=1.2)
        self.wait(1.2)
        self.say("Then it hides most of them, in large tubes that run through every frame.", wait=0)
        self.play(LaggedStart(*[FadeIn(m) for m in masks], lag_ratio=0.08), run_time=1.6)
        self.wait(1.6)
        self.say("Small random holes would be too easy: the same patch in the next frame\n"
                 "would give the answer away.", wait=3.0)

        y1, y2 = 0.15, -1.45
        vis = tokens(2, 2, C_TOK).move_to([-6.2, y1, 0])
        vis_l = txt("visible", 20, C_DIM).next_to(vis, DOWN, buff=0.12)
        enc = box("context encoder", C_ENC).move_to([-4.0, y1, 0])
        pred = box("predictor", C_ACC, w=1.9).move_to([-1.1, y1, 0])
        guess = tokens(4, 2, C_ACC).move_to([1.25, y1, 0])
        guess_l = txt("guesses for the\nhidden tokens", 20, C_ACC).next_to(guess, UP, buff=0.12)
        full = tokens(3, 2, C_DIM).move_to([-6.2, y2, 0])
        full_l = txt("whole clip", 20, C_DIM).next_to(full, DOWN, buff=0.12)
        tgt = box("target encoder", C_TGT).move_to([-4.0, y2, 0])
        tgt_note = tag("moving average of the encoder · no gradients").next_to(tgt, DOWN, buff=0.1)
        ans = tokens(4, 2, C_TGT).move_to([1.25, y2, 0])
        ans_l = txt("answers", 20, C_TGT).next_to(ans, DOWN, buff=0.12)
        a1 = VGroup(arrow(vis.get_right(), enc.get_left()), arrow(enc.get_right(), pred.get_left()),
                    arrow(pred.get_right(), guess.get_left()))
        a2 = VGroup(arrow(full.get_right(), tgt.get_left()), arrow(tgt.get_right(), ans.get_left(), buff=0.15))
        cmp = DoubleArrow(guess.get_bottom(), ans.get_top(), buff=0.08, color=GREY_B, stroke_width=3,
                          max_tip_length_to_length_ratio=0.12)
        cmp_l = MathTex(r"\|\cdot\|_1", font_size=34).next_to(cmp, RIGHT, buff=0.1)
        loss = MathTex(r"\mathcal{L} = \sum_{i\,\in\,\text{hidden}} \big\| \hat z_i - z_i \big\|_1", font_size=40)
        loss.move_to([4.75, (y1 + y2) / 2, 0])
        self.say("An encoder reads the visible tokens. A predictor then guesses\n"
                 "the representation of every hidden one.", wait=0)
        self.play(FadeIn(vis), FadeIn(vis_l), GrowArrow(a1[0]), FadeIn(enc), run_time=1.0)
        self.play(GrowArrow(a1[1]), FadeIn(pred), GrowArrow(a1[2]), FadeIn(guess), FadeIn(guess_l), run_time=1.2)
        self.wait(1.6)
        self.say("The answers come from a target encoder that sees the whole clip. Its weights\n"
                 "are a slowly moving average of the encoder's, and no gradients flow into it.", wait=0)
        self.play(FadeIn(full), FadeIn(full_l), GrowArrow(a2[0]), FadeIn(tgt), FadeIn(tgt_note), run_time=1.0)
        self.play(GrowArrow(a2[1]), FadeIn(ans), FadeIn(ans_l), run_time=1.0)
        self.wait(2.2)
        self.say("The loss is how far the guesses land from the answers, measured in representation\n"
                 "space with an L1 distance, and only on the hidden tokens.", wait=0)
        self.play(GrowFromCenter(cmp), FadeIn(cmp_l), Write(loss), run_time=1.4)
        self.wait(3.0)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title and m is not self.caption], run_time=0.7)
        self.collapse()
        self.clear_all()

    def collapse(self):
        rng = np.random.default_rng(4)
        left = Circle(radius=1.5, color=C_ENC, stroke_width=2).move_to([-3.3, 0.6, 0])
        right = Circle(radius=1.5, color=C_BAD, stroke_width=2).move_to([3.3, 0.6, 0])
        pts = rng.uniform(-1, 1, (14, 2)) * 1.05
        spread = VGroup(*[Dot(left.get_center() + np.array([x, y, 0]), radius=0.07, color=C_ENC) for x, y in pts])
        clump = VGroup(*[Dot(right.get_center(), radius=0.07, color=C_BAD) for _ in pts])
        start = VGroup(*[Dot(right.get_center() + np.array([x, y, 0]), radius=0.07, color=C_BAD) for x, y in pts])
        l_lab = txt("useful: different clips,\ndifferent representations", 22, C_ENC).next_to(left, DOWN, buff=0.2)
        r_lab = txt("collapsed: everything maps to one point,\nevery guess is perfect, nothing is learned", 22,
                    C_BAD).next_to(right, DOWN, buff=0.2)
        self.say("There is a trap. If both encoders output the same constant,\n"
                 "every guess is perfect and nothing is learned.", wait=0)
        self.play(Create(left), Create(right), FadeIn(spread), FadeIn(start), run_time=1.0)
        self.play(Transform(start, clump), run_time=1.6)
        self.play(FadeIn(l_lab), FadeIn(r_lab), run_time=0.8)
        self.wait(2.4)
        self.say("The slowly moving target and the predictor in between keep this collapse away\n"
                 "in practice: the model has to learn features that make the hidden parts predictable.", wait=3.6)


# --------------------------------------------------------------------------
# V04: scaling
# --------------------------------------------------------------------------
class V04_Scale(Explainer):
    TITLE = "Scaling up: four ingredients"

    def construct(self):
        title = txt("Four ingredients", 40).to_edge(UP, buff=0.4)
        spec = [("V-JEPA\n(2024)", "starting point", 1.2), ("more data", "about 2M → 22M\nvideos and images", 1.55),
                ("bigger model", "300M → 1B\nparameters", 1.9), ("longer\ntraining", "up to 252K\niterations", 2.2),
                ("higher\nresolution", "longer clips,\nmore pixels", 2.5)]
        base_y = -1.45
        bars = VGroup()
        for i, (name, note, h) in enumerate(spec):
            x = -5.0 + 2.5 * i
            col = C_DIM if i == 0 else C_ENC
            bar = Rectangle(width=1.2, height=h, stroke_width=0).set_fill(col, 0.85).move_to([x, base_y + h / 2, 0])
            nm = txt(name, 22).next_to(bar, DOWN, buff=0.12)
            nt = txt(note, 18, C_DIM).next_to(bar, UP, buff=0.12)
            bars.add(VGroup(bar, nm, nt))
        sch = tag("schematic heights").move_to([-5.0, base_y + 2.55, 0])
        self.say("V-JEPA 2 starts from the original V-JEPA recipe and scales it in four ways.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(bars[0]), FadeIn(sch))
        for b in bars[1:]:
            self.play(GrowFromEdge(b[0], DOWN), FadeIn(b[1]), FadeIn(b[2]), run_time=0.8)
            self.wait(0.6)
        total = txt("together: about +4 points on a six-benchmark average", 26, C_ACC).move_to([0, 2.55, 0])
        self.say("Each one helps. Together they add about four points\non an average over six video and image benchmarks.",
                 wait=0)
        self.play(FadeIn(total))
        self.wait(2.8)
        self.play(FadeOut(bars), FadeOut(total), FadeOut(sch), run_time=0.6)

        y = 0.6
        x0, x1, xc = -5.6, 4.0, 5.6
        long = Rectangle(width=x1 - x0, height=0.6, stroke_width=0).set_fill(C_ENC, 0.6)
        long.move_to([(x0 + x1) / 2, y, 0])
        cool = Rectangle(width=xc - x1, height=0.6, stroke_width=0).set_fill(C_ACC, 0.8)
        cool.move_to([(x1 + xc) / 2, y, 0])
        l_lab = txt("most of training: 16 frames at 256 px", 24).move_to(long)
        c_lab = txt("cool-down:\n64 frames, 384 px", 22, C_ACC).next_to(cool, DOWN, buff=0.2)
        t_lab = txt("training time →", 20, C_DIM).next_to(long, UP, buff=0.15).align_to(long, LEFT)
        self.say("One trick keeps the last ingredient affordable: train on short, low-resolution clips\n"
                 "most of the time, and switch to long, sharp clips only for a short cool-down at the end.", wait=0)
        self.play(GrowFromEdge(long, LEFT), FadeIn(l_lab), FadeIn(t_lab), run_time=1.2)
        self.play(GrowFromEdge(cool, LEFT), FadeIn(c_lab), run_time=0.8)
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# V05: understanding with a frozen encoder
# --------------------------------------------------------------------------
class V05_Understand(Explainer):
    TITLE = "Understanding: a frozen encoder and a small probe"

    def construct(self):
        title = txt("Understanding", 40).to_edge(UP, buff=0.4)
        clip = VGroup(*[D.snapshot(t, 1.1) for t in (2.3, 2.7, 3.1)]).arrange(DOWN, buff=0.06).move_to([-5.7, 0.4, 0])
        enc = box("V-JEPA 2\nencoder", C_ENC, w=2.0, h=1.4, size=24).move_to([-3.4, 0.4, 0])
        frozen = txt("frozen", 22, BLUE_B).next_to(enc, UP, buff=0.12)
        toks = tokens(6, 3, C_ENC, size=0.24).move_to([-0.6, 0.4, 0])
        query = Square(0.3).set_fill(C_ACC, 1).set_stroke(width=0).move_to([1.6, 1.7, 0])
        q_lab = txt("learned query", 20, C_ACC).next_to(query, RIGHT, buff=0.15)
        rays = VGroup(*[Line(query.get_center(), t.get_center(), stroke_width=1, color=C_ACC, stroke_opacity=0.45)
                        for t in toks])
        out = box("dive class", C_TGT, w=2.0).move_to([3.9, 0.4, 0])
        a = VGroup(arrow(clip.get_right(), enc.get_left()), arrow(enc.get_right(), toks.get_left()),
                   arrow(query.get_bottom() + 0.05 * DOWN, out.get_left() + 0.2 * UP, color=C_ACC))
        self.say("To test what the encoder has learned, freeze it, and train only a small probe on top.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(clip), GrowArrow(a[0]), FadeIn(enc), FadeIn(frozen), run_time=1.2)
        self.play(GrowArrow(a[1]), FadeIn(toks), run_time=0.8)
        self.wait(1.0)
        self.say("The probe is attentive: a learned query looks across all the tokens\nand pools what the task needs.",
                 wait=0)
        self.play(FadeIn(query), FadeIn(q_lab), LaggedStart(*[Create(r) for r in rays], lag_ratio=0.02), run_time=1.6)
        self.play(GrowArrow(a[2]), FadeIn(out), run_time=0.8)
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in (clip, enc, frozen, toks, query, q_lab, rays, out, a)], run_time=0.6)

        def push(direction):
            table = Line([-1.3, -0.5, 0], [1.3, -0.5, 0], color=GREY_C, stroke_width=3)
            ball = Circle(radius=0.28, color=C_WARN, fill_opacity=1, stroke_width=0).move_to([0, -0.22, 0])
            hand = RoundedRectangle(width=0.35, height=0.55, corner_radius=0.1, color=GREY_A, fill_opacity=1,
                                    stroke_width=0).move_to([-0.7 * direction, -0.22, 0])
            arr = Arrow([-0.4 * direction, 0.45, 0], [0.6 * direction, 0.45, 0], buff=0, color=C_ACC, stroke_width=4,
                        max_tip_length_to_length_ratio=0.25)
            return VGroup(table, ball, hand, arr)

        lp = push(-1).move_to([-3.0, 0.7, 0])
        rp = push(1).move_to([3.0, 0.7, 0])
        ll = txt("“pushing something\nfrom right to left”", 22).next_to(lp, DOWN, buff=0.3)
        rl = txt("“pushing something\nfrom left to right”", 22).next_to(rp, DOWN, buff=0.3)
        res = txt("Something-Something v2: 77.3% top-1 with a frozen encoder", 28, C_ACC).move_to([0, 2.45, 0])
        self.say("On Something-Something v2, single frames look alike and the motion decides the label.\n"
                 "There, V-JEPA 2 reaches 77.3% top-1 accuracy.", wait=0)
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(ll), FadeIn(rl), run_time=1.0)
        self.play(FadeIn(res), run_time=0.8)
        self.wait(3.0)
        self.say("The six benchmarks used to track its progress even include Diving-48:\n"
                 "dives like ours, told apart by their motion.", wait=3.0)
        self.clear_all()


# --------------------------------------------------------------------------
# V06: anticipation and question answering
# --------------------------------------------------------------------------
class V06_PredictAnswer(Explainer):
    TITLE = "Predicting and answering"

    def construct(self):
        title = txt("Predicting what comes next", 40).to_edge(UP, buff=0.4)
        line = NumberLine(x_range=[0, 6, 1], length=11.0, include_numbers=True, font_size=22, color=GREY_B)
        line.move_to([0, 0.2, 0])
        seen_end, act = 2.7, D.T_ENTRY
        seen = Rectangle(width=line.n2p(seen_end)[0] - line.n2p(0)[0], height=0.45, stroke_width=0)
        seen.set_fill(C_ENC, 0.35).move_to([(line.n2p(0)[0] + line.n2p(seen_end)[0]) / 2, 0.2, 0])
        seen_l = txt("what the model sees", 22, C_ENC).next_to(seen, UP, buff=0.12)
        brace = BraceBetweenPoints(line.n2p(seen_end) + 0.3 * DOWN, line.n2p(act) + 0.3 * DOWN, direction=DOWN,
                                   color=C_ACC)
        b_lab = txt("one second", 22, C_ACC).next_to(brace, DOWN, buff=0.08)
        mark = Triangle(color=C_TGT, fill_opacity=1, stroke_width=0).scale(0.12).rotate(PI).next_to(
            line.n2p(act), UP, buff=0.08)
        m_lab = txt("next action:\nentry", 22, C_TGT).next_to(mark, UP, buff=0.1)
        thumbs = VGroup(*[D.snapshot(t, 1.25) for t in (0.6, 1.6, 2.4)]).arrange(RIGHT, buff=0.1).move_to([-3.2, 2.2, 0])
        self.say("Prediction can be tested directly: watch a clip, and name the action\n"
                 "that will start one second after it ends.", wait=0, anims=[FadeIn(title)])
        self.play(Create(line), FadeIn(seen), FadeIn(seen_l), run_time=1.0)
        self.play(GrowFromCenter(brace), FadeIn(b_lab), FadeIn(mark), FadeIn(m_lab), run_time=1.0)
        self.wait(1.6)
        res = txt("Epic-Kitchens-100 anticipation: 39.7 recall@5, ahead of task-specific models", 26, C_ACC)
        res.move_to([0, -1.75, 0])
        self.say("On Epic-Kitchens-100, everyday kitchen activity, the true next action is among\n"
                 "V-JEPA 2's top five guesses 39.7% of the time: better than task-specific models.", wait=0)
        self.play(FadeIn(res))
        self.wait(3.4)
        self.play(*[FadeOut(m) for m in (line, seen, seen_l, brace, b_lab, mark, m_lab, res)], run_time=0.6)

        title2 = txt("Answering questions about video", 40).to_edge(UP, buff=0.4)
        vid = D.snapshot(3.0, 1.7).move_to([-5.6, 0.5, 0])
        enc = box("V-JEPA 2\nencoder", C_ENC, w=1.9, h=1.2, size=22).move_to([-3.3, 0.5, 0])
        ad = box("adapter", C_TOK, w=1.4, h=0.8).move_to([-1.3, 0.5, 0])
        llm = box("language model\n(8B)", C_ACC, w=2.4, h=1.2, size=22).move_to([1.2, 0.5, 0])
        q = txt("Q: How many somersaults?", 24, C_DIM).move_to([1.2, 2.0, 0])
        ans = txt("A: Three and a half.", 26, C_TGT).move_to([4.95, 0.5, 0])
        arrs = VGroup(arrow(vid.get_right(), enc.get_left()), arrow(enc.get_right(), ad.get_left()),
                      arrow(ad.get_right(), llm.get_left()), arrow(q.get_bottom(), llm.get_top()),
                      arrow(llm.get_right(), ans.get_left()))
        res2 = txt("PerceptionTest 84.0  ·  TempCompass 76.9  (8B scale)", 28, C_ACC).move_to([0, -1.55, 0])
        self.say("Connect the encoder to a language model through a small adapter,\n"
                 "train on video questions and answers, and the system can talk about what it saw.", wait=0,
                 anims=[ReplacementTransform(title, title2)])
        self.play(FadeIn(vid), GrowArrow(arrs[0]), FadeIn(enc), GrowArrow(arrs[1]), FadeIn(ad), run_time=1.2)
        self.play(GrowArrow(arrs[2]), FadeIn(llm), FadeIn(q), GrowArrow(arrs[3]), run_time=1.0)
        self.play(GrowArrow(arrs[4]), FadeIn(ans), run_time=0.8)
        self.wait(1.4)
        self.say("At the 8-billion-parameter scale it set the state of the art on video question answering,\n"
                 "although its encoder never saw a word of text during pretraining.", wait=0)
        self.play(FadeIn(res2))
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# V07: an action-conditioned world model
# --------------------------------------------------------------------------
class V07_WorldModel(Explainer):
    TITLE = "Adding actions: a world model"

    def construct(self):
        title = txt("Adding actions: V-JEPA 2-AC", 40).to_edge(UP, buff=0.4)
        poses = [START + (GRASP - START) * u for u in (0.0, 0.3, 0.6, 0.85, 1.0)]
        strip = VGroup(*[robot_frame(p, closed=(i == 4), width=2.1) for i, p in enumerate(poses)])
        strip.arrange(RIGHT, buff=0.42).move_to([0, 1.7, 0])
        acts = VGroup(*[MathTex(f"a_{i + 1}", font_size=30, color=C_ACT).move_to(
            (strip[i].get_right() + strip[i + 1].get_left()) / 2 + 0.05 * UP) for i in range(4)])
        note = txt("robot videos (DROID): under 62 hours, no rewards, no task labels;\n"
                   "only the arm's own movements, as actions", 24, C_DIM).next_to(strip, DOWN, buff=0.35)
        self.say("To plan, a model must know what its actions will do. V-JEPA 2 learns this from\n"
                 "under 62 hours of robot video: no rewards, no task labels, just the arm's own movements.",
                 wait=0, anims=[FadeIn(title)])
        self.play(LaggedStart(*[FadeIn(f) for f in strip], lag_ratio=0.2), run_time=1.6)
        self.play(FadeIn(acts), FadeIn(note), run_time=0.8)
        self.wait(3.0)
        self.play(FadeOut(strip), FadeOut(acts), FadeOut(note), run_time=0.6)

        y = 0.75
        xs = [-5.6, -2.0, 1.6, 5.2]
        zs = VGroup(*[tokens(2, 2, C_ENC if i == 0 else C_ACC, size=0.22).move_to([x, y, 0]) for i, x in enumerate(xs)])
        z_l = VGroup(*[MathTex(s, font_size=30).next_to(z, DOWN, buff=0.15)
                       for s, z in zip((r"z_t", r"\hat z_{t+1}", r"\hat z_{t+2}", r"\hat z_{t+3}"), zs)])
        preds = VGroup(*[box("predictor", C_ACC, w=1.5, h=0.7, size=20).move_to([(xs[i] + xs[i + 1]) / 2, y, 0])
                         for i in range(3)])
        a_in = VGroup(*[MathTex(f"a_{{t+{i}}}" if i else "a_t", font_size=30, color=C_ACT).next_to(p, UP, buff=0.45)
                        for i, p in enumerate(preds)])
        a_arr = VGroup(*[arrow(a.get_bottom(), p.get_top(), color=C_ACT, buff=0.06) for a, p in zip(a_in, preds)])
        chain = VGroup(*[VGroup(arrow(zs[i].get_right(), preds[i].get_left(), buff=0.08),
                                arrow(preds[i].get_right(), zs[i + 1].get_left(), buff=0.08)) for i in range(3)])
        frozen = txt("encoder frozen · new predictor: 300M parameters, block-causal", 22, C_DIM).move_to([0, -0.75, 0])
        self.say("Keep the encoder frozen. Train a new predictor that takes the current representation\n"
                 "and an action, and predicts the representation of the next moment.", wait=0)
        self.play(FadeIn(zs[0]), FadeIn(z_l[0]), run_time=0.6)
        for i in range(3):
            self.play(FadeIn(a_in[i]), GrowArrow(a_arr[i]), GrowArrow(chain[i][0]), FadeIn(preds[i]),
                      GrowArrow(chain[i][1]), FadeIn(zs[i + 1]), FadeIn(z_l[i + 1]), run_time=0.9)
        self.play(FadeIn(frozen))
        self.wait(1.4)
        self.say("Chain the steps, and the model imagines how the scene will unfold under a sequence\n"
                 "of actions, without ever drawing a pixel.", wait=3.0)
        true_z = VGroup(*[tokens(2, 2, C_TGT, size=0.22).move_to([x, -1.75, 0]) for x in xs[1:]])
        t_lab = txt("true next states", 20, C_TGT).next_to(true_z, LEFT, buff=0.3)
        cmp = VGroup(*[DashedLine(z.get_bottom() + 0.4 * DOWN, t.get_top() + 0.05 * UP, color=GREY_B, stroke_width=2)
                       for z, t in zip(zs[1:], true_z)])
        self.say("It is trained to predict each next step from the real current one,\n"
                 "and several steps ahead from its own predictions, so small errors don't snowball.", wait=0)
        self.play(FadeOut(frozen), FadeIn(true_z), FadeIn(t_lab), Create(cmp), run_time=1.2)
        self.wait(3.2)
        self.clear_all()


# --------------------------------------------------------------------------
# V08: planning by search in representation space
# --------------------------------------------------------------------------
class V08_Plan(Explainer):
    TITLE = "Planning by imagination"
    SHIFT = np.array([-3.75, 0.0, 0.0])
    STAR = np.array([4.55, 0.3])
    M = 0.85 * np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]]) @ np.diag([1.0, 0.85])

    def latent(self, p):
        p = np.atleast_2d(p)
        return self.STAR + (p - GRASP) @ self.M.T

    def w(self, p):
        return np.array([*p, 0.0]) + self.SHIFT

    def construct(self):
        title = txt("Planning by imagination", 40).to_edge(UP, buff=0.4)
        rng = np.random.default_rng(11)
        p = START.copy()
        arm = arm_mob(p).shift(self.SHIFT)
        table, cup = table_mob().shift(self.SHIFT), cup_mob(CUP0).shift(self.SHIFT)
        panel = RoundedRectangle(width=5.9, height=4.1, corner_radius=0.15, color=C_ENC, stroke_width=2)
        panel.move_to([3.85, 0.45, 0])
        plab = txt("representation space", 22, C_ENC).next_to(panel, UP, buff=0.1)
        star = Star(n=5, outer_radius=0.17, color=C_TGT, fill_opacity=1).move_to([*self.STAR, 0])
        diamonds = VGroup(*[Square(r * np.sqrt(2), color=C_TGT, stroke_width=1.2, stroke_opacity=0.35).rotate(PI / 4)
                            .move_to(star) for r in (0.5, 1.0, 1.5)])
        goal_img = robot_frame(GRASP, closed=False, width=1.7, border=C_TGT).move_to([-1.55, 2.25, 0])
        g_lab = txt("goal image", 20, C_TGT).next_to(goal_img, DOWN, buff=0.08)
        now = Dot([*self.latent(p)[0], 0], radius=0.09, color=C_ENC)
        now_l = txt("now", 20, C_ENC).next_to(now, LEFT, buff=0.1)
        self.say("To plan, the robot is shown a picture of the goal: its gripper around the cup.\n"
                 "The encoder turns that picture into a point in representation space.", wait=0,
                 anims=[FadeIn(title)])
        self.play(FadeIn(table), FadeIn(cup), FadeIn(arm), Create(panel), FadeIn(plab), run_time=1.0)
        self.play(FadeIn(goal_img), FadeIn(g_lab), GrowFromCenter(star), FadeIn(now), FadeIn(now_l), run_time=1.0)
        self.wait(2.0)
        energy = MathTex(r"E(a_{1:T}) = \big\|\, \hat z_T(a_{1:T}) - z_{\text{goal}} \,\big\|_1", font_size=36)
        energy.move_to([3.85, -2.2, 0])

        H, N, K = 3, 32, 6
        mu, sigma = np.zeros((H, 2)), np.full((H, 2), 0.55)
        state = {"p": p, "arm": arm, "now": now}
        lo, hi = panel.get_corner(DL)[:2] + 0.12, panel.get_corner(UR)[:2] - 0.12

        def feasible(P):
            """Keep imagined gripper positions above the table and within the arm's reach."""
            P = P.copy()
            P[..., 1] = np.maximum(P[..., 1], TABLE_Y + 0.45)
            d = P - BASE
            r = np.linalg.norm(d, axis=-1, keepdims=True)
            return BASE + d * np.minimum(1.0, 3.6 / np.maximum(r, 1e-9))

        def cem_round(mu, sigma, show: bool, run: float):
            A = mu + sigma * rng.standard_normal((N, H, 2))
            paths = feasible(state["p"] + np.cumsum(A, axis=1))
            ends = paths[:, -1]
            Z = self.latent(ends)
            E = np.abs(Z - self.STAR).sum(axis=1)
            idx = np.argsort(E)[:K]
            if show:
                lines = VGroup()
                dots = VGroup()
                for n in range(N):
                    pts = [self.w(state["p"])] + [self.w(q) for q in paths[n]]
                    ln = VMobject().set_points_as_corners(pts)
                    ln.set_stroke(C_ACT, width=1.6, opacity=0.35)
                    lines.add(ln)
                    dots.add(Dot([*np.clip(Z[n], lo, hi), 0], radius=0.05, color=C_DIM))
                self.play(Create(lines), FadeIn(dots), run_time=run)
                self.play(*[lines[i].animate.set_stroke(C_ACC, width=3.2, opacity=1.0) for i in idx],
                          *[dots[i].animate.set_color(C_ACC).scale(1.6) for i in idx], run_time=run * 0.6)
                self.wait(run * 0.4)
                self.play(FadeOut(lines), FadeOut(dots), run_time=run * 0.4)
            elite = A[idx]
            return elite.mean(axis=0), elite.std(axis=0) + 0.05

        self.say("It imagines many candidate action sequences, and rolls each one forward\n"
                 "with the predictor, entirely in representation space.", wait=0)
        mu, sigma = cem_round(mu, sigma, True, 1.4)
        self.say("Each candidate is scored by how far its imagined end state lands from the goal:\n"
                 "an L1 distance in representation space.", wait=0, anims=[Write(energy), Create(diamonds)])
        self.wait(2.0)
        self.say("Keep the best few, sample new candidates around them, and repeat.\n"
                 "This search is the cross-entropy method.", wait=0)
        for _ in range(2):
            mu, sigma = cem_round(mu, sigma, True, 1.0)

        def execute(step):
            new_p = state["p"] + step
            self.play(Transform(state["arm"], arm_mob(new_p).shift(self.SHIFT)),
                      state["now"].animate.move_to([*self.latent(new_p)[0], 0]), now_l.animate.set_opacity(0),
                      run_time=0.9)
            state["p"] = new_p

        self.say("Then it executes only the first action, looks again, and replans from where it is.", wait=0)
        execute(mu[0])
        for cycle in range(4):
            mu = np.vstack([mu[1:], mu[-1:] * 0.5])
            sigma = np.full((H, 2), 0.35)
            for r in range(3):
                mu, sigma = cem_round(mu, sigma, cycle == 0 and r < 2, 0.7)
            remaining = GRASP - state["p"]
            step = mu[0] if np.linalg.norm(remaining) > np.linalg.norm(mu[0]) else remaining
            execute(step)
            if np.linalg.norm(GRASP - state["p"]) < 0.08:
                break
        if np.linalg.norm(GRASP - state["p"]) > 1e-3:
            execute(GRASP - state["p"])
        self.play(Transform(state["arm"], arm_mob(GRASP, closed=True).shift(self.SHIFT)), run_time=0.6)
        self.say("No reward and no training for this task: just a goal image, a world model, and search.", wait=2.6)

        targets = [(GRASP + np.array([0, 1.1]), CUP0 + np.array([0, 1.1])),          # lift
                   (np.array([-0.6, GRASP[1] + 1.1]), np.array([-0.6, CUP0[1] + 1.1])),  # carry
                   (np.array([-0.6, GRASP[1]]), np.array([-0.6, CUP0[1]]))]              # put down
        subs = VGroup(*[robot_frame(q, cup_bottom=c, closed=True, width=1.25, border=C_TGT) for q, c in targets])
        subs.arrange(RIGHT, buff=0.15).move_to([-3.75, 2.25, 0])
        s_lab = txt("sub-goal images", 20, C_TGT).next_to(subs, DOWN, buff=0.08)
        self.say("For longer tasks like pick-and-place, it is given a short sequence\n"
                 "of sub-goal images, and plans toward each in turn.", wait=0)
        self.play(FadeOut(goal_img), FadeOut(g_lab), FadeOut(diamonds), FadeIn(subs), FadeIn(s_lab), run_time=0.8)
        for i, (q, c) in enumerate(targets):
            zq = np.array([*self.latent(q)[0], 0])
            marks = [subs[i][-1].animate.set_stroke(C_ACC, width=4)]
            if i:
                marks.append(subs[i - 1][-1].animate.set_stroke(C_TGT, width=2))
            self.play(*marks, star.animate.move_to(zq), run_time=0.6)
            self.play(Transform(state["arm"], arm_mob(q, closed=True).shift(self.SHIFT)),
                      Transform(cup, cup_mob(c).shift(self.SHIFT)),
                      state["now"].animate.move_to(zq), run_time=1.0)
        self.play(Transform(state["arm"], arm_mob(np.array([-0.6, GRASP[1] + 0.5]), closed=False).shift(self.SHIFT)),
                  subs[-1][-1].animate.set_stroke(C_TGT, width=2), run_time=0.6)
        res = txt("pick-and-place, new objects, two labs: 65–80% success", 26, C_ACC).move_to([0, -1.95, 0])
        res2 = txt("a behavior-cloning baseline scored far lower", 20, C_DIM).next_to(res, DOWN, buff=0.12)
        self.say("In Meta's tests, on robot arms in two different labs, pick-and-place with new objects\n"
                 "succeeded 65 to 80 percent of the time, far more often than a behavior-cloning baseline.",
                 wait=0, anims=[FadeOut(energy)])
        self.play(FadeIn(res), FadeIn(res2))
        self.wait(3.6)
        self.clear_all()


# --------------------------------------------------------------------------
# V09: limits
# --------------------------------------------------------------------------
class V09_Limits(Explainer):
    TITLE = "What it can't do yet"

    def card(self, center, heading, body, icon):
        r = RoundedRectangle(width=4.35, height=4.0, corner_radius=0.15, color=GREY_C, stroke_width=2).move_to(center)
        h = txt(heading, 28, C_WARN).move_to(r.get_top() + 0.4 * DOWN)
        b = txt(body, 20, C_DIM)
        if b.width > r.width - 0.3:
            b.scale_to_fit_width(r.width - 0.3)
        b.move_to(r.get_bottom() + 0.75 * UP)
        icon.move_to(r.get_center() + 0.25 * UP)
        return VGroup(r, h, icon, b)

    def construct(self):
        title = txt("What it can't do yet", 40).to_edge(UP, buff=0.4)
        cam = VGroup(Rectangle(width=0.9, height=0.6, color=GREY_A, stroke_width=2.5),
                     Polygon([0.45, 0.2, 0], [0.85, 0.35, 0], [0.85, -0.35, 0], [0.45, -0.2, 0], color=GREY_A,
                             stroke_width=2.5))
        axes_a = VGroup(Arrow(ORIGIN, RIGHT * 0.8, buff=0, color=C_ACT, stroke_width=3),
                        Arrow(ORIGIN, UP * 0.8, buff=0, color=C_ACT, stroke_width=3)).shift(1.2 * RIGHT + 0.4 * DOWN)
        axes_b = axes_a.copy().rotate(0.6, about_point=axes_a[0].get_start()).set_color(C_BAD)
        icon1 = VGroup(cam, axes_a, axes_b)
        rng = np.random.default_rng(5)
        fan = VGroup()
        for _ in range(9):
            pts = [np.array([-1.2, 0, 0])]
            y = 0.0
            for k in range(1, 6):
                y += rng.normal(0, 0.12 * k)
                pts.append(np.array([-1.2 + 0.5 * k, y, 0]))
            fan.add(VMobject().set_points_smoothly(pts).set_stroke(C_ACC, 2, 0.7))
        icon2 = fan
        img = VGroup(Rectangle(width=1.0, height=0.75, color=C_TGT, stroke_width=2.5),
                     Triangle(color=C_TGT, fill_opacity=0.6, stroke_width=0).scale(0.22).shift(0.1 * DOWN))
        bubble = VGroup(RoundedRectangle(width=2.35, height=0.7, corner_radius=0.2, color=C_DIM, stroke_width=2),
                        txt("“put the cup away”", 20, C_DIM)).shift(1.35 * RIGHT)
        cross = txt("✗", 30, C_BAD).next_to(bubble, DOWN, buff=0.05)
        icon3 = VGroup(img.shift(1.1 * LEFT), bubble, cross).scale(0.9)
        cards = [self.card([-4.55, 0.35, 0], "Camera position",
                           "It infers which way is “left” from\none camera. Move the camera, and\nits sense of the action axes shifts.", icon1),
                 self.card([0, 0.35, 0], "Long horizons",
                           "Errors compound over imagined steps,\nand the search space explodes.\nLong tasks need sub-goals.", icon2),
                 self.card([4.55, 0.35, 0], "Goals as images",
                           "Goals are pictures of the outcome,\nnot instructions in words.", icon3)]
        self.say("V-JEPA 2 is a first step, and its authors are clear about the gaps.", wait=0, anims=[FadeIn(title)])
        self.wait(0.8)
        caps = ["It must infer the robot's action directions from a single camera view,\n"
                "so it is sensitive to where that camera is placed.",
                "Imagined rollouts drift as errors compound, and the number of action sequences\n"
                "grows exponentially with the horizon. Long tasks still need sub-goals.",
                "And goals are specified as images of the outcome, not as instructions in language."]
        for c, cap in zip(cards, caps):
            self.say(cap, wait=0)
            self.play(FadeIn(c, shift=0.1 * UP), run_time=0.9)
            self.wait(2.8)
        self.clear_all()


# --------------------------------------------------------------------------
# V10: recap
# --------------------------------------------------------------------------
class V10_Recap(Explainer):
    TITLE = "Recap"

    def construct(self):
        self.play(FadeIn(txt("Recap", 40).to_edge(UP, buff=0.4)), run_time=0.6)
        points = [
            ("Predict in representation space, not pixels: drop what is unpredictable.", C_ENC),
            ("Hide large tubes of the clip, so filling them in takes understanding.", C_TOK),
            ("Scale data, model, training and resolution; keep high resolution for the cool-down.", C_ACC),
            ("Freeze the encoder: probe it, connect it to language, or give it actions.", C_TGT),
            ("Plan by imagining in representation space and searching for actions that reach the goal.", C_WARN),
        ]
        rows = VGroup()
        for s, col in points:
            dot = Dot(radius=0.09, color=col)
            t = txt(s, 28)
            rows.add(VGroup(dot, t).arrange(RIGHT, buff=0.35))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([0, 1.2, 0])
        if rows.width > 13.0:
            rows.scale_to_fit_width(13.0)
        for (text, _), r in zip(points, rows):
            self.narrate(text)
            self.play(FadeIn(r, shift=0.15 * RIGHT), run_time=0.8)
            self.wait(2.0)
        t_tag = "Learn the world by predicting what you can't see."
        self.narrate(t_tag)
        tagline = txt(t_tag, 42, C_ACC).move_to([0, -1.65, 0])
        self.play(Write(tagline), run_time=1.8)
        self.wait(2.0)
        credits = txt(
            "V-JEPA 2: Assran et al., “V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning”,\n"
            "arXiv:2506.09985 (2025).  V-JEPA: Bardes et al., 2024.  JEPA: LeCun, “A Path Towards Autonomous Machine\n"
            "Intelligence”, 2022.  Numbers are from the V-JEPA 2 paper and Meta's announcement; the diver and robot arm\n"
            "are schematic, and the planner on screen is a toy cross-entropy search.",
            17, C_DIM).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(credits))
        self.wait(4.5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.2)
