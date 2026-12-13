"""A 3Blue1Brown-style explainer of "ThinkJEPA: Empowering Latent World Models with Large Vision-Language
Reasoning Models" (Zhang, Li, He, Nagarajan, Chen, Lu, Li & Fu, 2026), on a light theme.

  T01 Hook: forecasting a hand needs dynamics and meaning.
  T02 Latent world models: V-JEPA-style latent prediction, and the two limits the paper names.
  T03 Why not a VLM: three reasons a VLM is a poor dense predictor; the prompt-only and VLM-only numbers.
  T04 Two clocks: dual-temporal sampling (Eqs. 1-2); the VLM sees observed frames only.
  T05 Architecture: Fig. 1 redrawn; Eq. 5; cached thinker features.
  T06 Pyramid: multi-depth extraction, encoding and AR tokens; the token-source and layer ablations (Tables 5-6).
  T07 FiLM: layer-wise modulation (Eq. 6); FiLM vs cross-attention vs AdaLN (Table 10).
  T08 Results: EgoDex and EgoExo4D (Table 1), EgoDex trajectory baselines (Table 2), BAIR (Table 3), Physion (Table 4).
  T09 Rollout: recursive rollout (Eqs. 3-4), Table 7, and a schematic of Fig. 2.
  T10 Fine print: every EgoDex variant on one axis; latent metrics across tables; no error bars.
  T11 Recap.

Numbers on screen are from the paper (arXiv:2603.22281v2). Schematic visuals are marked as such.
Render with ./render.sh, or one scene with `manim -ql thinkjepa.py T04_TwoClocks`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import (BG, C_BAD, C_BASE, C_GOLD, C_GT, C_JEPA, C_JEPA_L, C_TJ, C_TJ_L, C_VLM, C_VLM_L, FAINT,  # noqa: E402
                   INK, MUG, SKIN, SOFT, Explainer, tag, txt)

T_EARLY = "#2B6CB0"  # time colours for trajectories, as in the paper's Fig. 2 (blue = early, red = late)
T_LATE = "#E0413A"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def rbox(w, h, color=INK, fill=None, fill_op=0.08, r=0.14, sw=2.5) -> RoundedRectangle:
    b = RoundedRectangle(width=w, height=h, corner_radius=r, color=color, stroke_width=sw)
    b.set_fill(fill or color, fill_op)
    return b


def model_box(label, color=C_JEPA, w=2.2, h=0.85, size=24, sub=None, sub_size=None) -> VGroup:
    """A model or module: a rounded box with a bold name and an optional small second line."""
    b = rbox(w, h, color, fill_op=0.1)
    t = txt(label, size, color, weight=BOLD)
    if t.width > w - 0.2:
        t.scale_to_fit_width(w - 0.2)
    if sub:
        s = txt(sub, sub_size or size * 0.66, SOFT)
        if s.width > w - 0.15:
            s.scale_to_fit_width(w - 0.15)
        VGroup(t, s).arrange(DOWN, buff=0.07).move_to(b)
        return VGroup(b, t, s)
    t.move_to(b)
    return VGroup(b, t)


def arrow(a, b, color=SOFT, sw=3, buff=0.1, tip=0.18) -> Arrow:
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw, tip_length=tip, max_tip_length_to_length_ratio=0.35)


def dashed_arrow(a, b, color=SOFT, sw=4, dash=0.12, tip=0.22) -> VGroup:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = (b - a) / np.linalg.norm(b - a)
    line = DashedLine(a, b - d * tip * 0.7, color=color, stroke_width=sw, dash_length=dash)
    head = Triangle().set_fill(color, 1).set_stroke(width=0).scale(tip * 0.62)
    head.rotate(np.arctan2(d[1], d[0]) - PI / 2).move_to(b - d * tip * 0.4)
    return VGroup(line, head)


def cell(w=0.3, h=0.36, color=INK, fill_op=0.0, sw=1.5, fill=None) -> RoundedRectangle:
    """One video frame, drawn as a small rounded card."""
    r = RoundedRectangle(width=w, height=h, corner_radius=min(w, h) * 0.16, color=color, stroke_width=sw)
    r.set_fill(fill or color, fill_op)
    return r


def grid(rows, cols, size=0.15, gap=0.04, color=C_JEPA, op=0.8, seed=0) -> VGroup:
    """A block of latent tokens: small squares with slightly varied shades."""
    rng = np.random.default_rng(seed)
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            sq = Square(size, stroke_width=0).set_fill(color, op * (0.45 + 0.55 * rng.random()))
            g.add(sq.move_to([c * (size + gap), -r * (size + gap), 0]))
    return g.center()


def dashed_grid(rows, cols, size=0.15, gap=0.04, color=C_JEPA, sw=1.6) -> VGroup:
    """Predicted (not yet observed) latent tokens: dashed outlines."""
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            sq = DashedVMobject(Square(size, color=color, stroke_width=sw), num_dashes=6, dashed_ratio=0.6)
            g.add(sq.move_to([c * (size + gap), -r * (size + gap), 0]))
    return g.center()


def hand_icon(s=1.0, stroke=INK, fill=SKIN, sw=2.0, op=1.0) -> VGroup:
    """A mitten-style hand pointing right. The palm (last submobject) is centred on the origin."""
    fingers = VGroup()
    for dy, L in ((0.165, 0.34), (0.06, 0.40), (-0.045, 0.38), (-0.15, 0.30)):
        f = RoundedRectangle(width=L, height=0.1, corner_radius=0.05)
        fingers.add(f.move_to([0.19 + L / 2, dy, 0]))
    thumb = RoundedRectangle(width=0.32, height=0.115, corner_radius=0.057).rotate(0.9).move_to([0.16, 0.3, 0])
    palm = RoundedRectangle(width=0.52, height=0.5, corner_radius=0.17)
    g = VGroup(thumb, *fingers, palm)
    for m in g:
        m.set_stroke(stroke, sw, opacity=op)
        m.set_fill(fill, op)
    return g.scale(s, about_point=ORIGIN)


def mug_icon(s=1.0, stroke=INK, fill=MUG, sw=2.5) -> VGroup:
    """A mug with its handle on the left. The body is centred on the origin."""
    body = RoundedRectangle(width=0.62, height=0.74, corner_radius=0.08).set_stroke(stroke, sw).set_fill(fill, 1)
    handle = Arc(radius=0.19, start_angle=PI / 2, angle=PI, arc_center=body.get_left(), color=stroke,
                 stroke_width=sw * 2.6)
    return VGroup(handle, body).scale(s, about_point=ORIGIN)


def bez(P, t):
    P0, P1, P2, P3 = P
    u = 1 - t
    return u ** 3 * P0 + 3 * u ** 2 * t * P1 + 3 * u * t ** 2 * P2 + t ** 3 * P3


def bez_d(P, t):
    P0, P1, P2, P3 = P
    u = 1 - t
    return 3 * (u ** 2 * (P1 - P0) + 2 * u * t * (P2 - P1) + t ** 2 * (P3 - P2))


def bez_path(P, t0, t1, color, sw=3.5, dashed=False, n=48) -> VMobject:
    pts = [bez(P, t) for t in np.linspace(t0, t1, n)]
    m = VMobject(color=color, stroke_width=sw).set_points_smoothly(pts)
    if dashed:
        length = sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(n - 1))
        m = DashedVMobject(m, num_dashes=max(6, int(length / 0.24)), dashed_ratio=0.55)
    return m


def pts(*xy):
    return [np.array([x, y, 0.0]) for x, y in xy]


def marker(kind, color, s=0.16) -> VMobject:
    if kind == "o":
        m = Circle(radius=s * 0.55)
    elif kind == "^":
        m = Triangle().scale(s * 0.75)
    else:
        m = Square(s * 0.95)
    return m.set_fill(color, 1).set_stroke(INK, 1.2)


def cross(p, color=C_BAD, s=0.22, sw=6) -> VGroup:
    p = np.asarray(p, dtype=float)
    return VGroup(Line(p + s * UL, p + s * DR, color=color, stroke_width=sw),
                  Line(p + s * UR, p + s * DL, color=color, stroke_width=sw))


def check(p, color=C_GT, s=0.22, sw=6) -> VMobject:
    p = np.asarray(p, dtype=float)
    return VMobject(color=color, stroke_width=sw).set_points_as_corners(
        [p + s * np.array([-1, 0, 0]), p + s * np.array([-0.35, -0.65, 0]), p + s * np.array([1, 0.8, 0])])


def lock_icon(s=1.0, color=SOFT) -> VGroup:
    body = RoundedRectangle(width=0.34, height=0.26, corner_radius=0.05, color=color, stroke_width=2)
    body.set_fill(color, 0.85)
    shackle = Arc(radius=0.11, start_angle=0, angle=PI, color=color, stroke_width=3.5)
    shackle.move_to(body.get_top() + UP * 0.07)
    return VGroup(shackle, body).scale(s)


def tcol(u):
    """Time colour along a trajectory, u in [0, 1]."""
    return interpolate_color(ManimColor(T_EARLY), ManimColor(T_LATE), float(np.clip(u, 0, 1)))


def tab_label(box, text, color, size=24):
    """A fieldset-style label sitting on the top edge of a box."""
    t = txt(text, size, color, weight=BOLD)
    bg = Rectangle(width=t.width + 0.3, height=t.height + 0.12, stroke_width=0).set_fill(BG, 1)
    return VGroup(bg, t).move_to(box.get_top())


def hbar_rows(rows, x_lab, x0, scale, y_top, pitch, size=20, bh=0.28, fmt="{:.3f}", val_size=19):
    """Horizontal bars. rows: (label, value, colour). Returns (labels, bars, values) as VGroups."""
    labs, bars, vals = VGroup(), VGroup(), VGroup()
    for i, (name, v, col) in enumerate(rows):
        y = y_top - i * pitch
        lab = txt(name, size, col if col != C_BASE else SOFT)
        lab.move_to([x_lab, y, 0], aligned_edge=RIGHT)
        b = Rectangle(width=max(v * scale, 0.02), height=bh, stroke_width=0).set_fill(col, 0.85)
        b.move_to([x0, y, 0], aligned_edge=LEFT)
        val = txt(fmt.format(v), val_size, col if col != C_BASE else SOFT).next_to(b, RIGHT, buff=0.12)
        labs.add(lab)
        bars.add(b)
        vals.add(val)
    return labs, bars, vals


# --------------------------------------------------------------------------
# T01: the hook
# --------------------------------------------------------------------------
class T01_Hook(Explainer):
    TITLE = "Two kinds of foresight"

    def construct(self):
        title = Text("ThinkJEPA", font="CMU Serif", font_size=76, weight=BOLD, t2c={"Think": C_VLM, "JEPA": C_JEPA})
        s1 = txt("Empowering Latent World Models with", 32)
        s2 = txt("Large Vision–Language Reasoning Models", 32)
        a1 = txt("Haichao Zhang, Yijiang Li, Shwai He, Tushar Nagarajan,", 24, SOFT)
        a2 = txt("Mingfei Chen, Jianglin Lu, Ang Li, Yun Fu", 24, SOFT)
        af = txt("Northeastern · UC San Diego · U. Maryland · UT Austin · U. Washington", 21, SOFT)
        ref = txt("arXiv:2603.22281", 22, SOFT)
        head = VGroup(title, VGroup(s1, s2).arrange(DOWN, buff=0.12), VGroup(a1, a2).arrange(DOWN, buff=0.1),
                      af, ref).arrange(DOWN, buff=0.32).move_to(UP * 0.35)
        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(head[1:], shift=0.1 * UP))
        self.wait(2.4)
        self.play(FadeOut(head))

        # A hand reaching for a mug.
        table = Line([-6.8, -2.35, 0], [6.8, -2.35, 0], color=FAINT, stroke_width=3)
        mug = mug_icon(1.25).shift([3.55, -2.35 + 0.4625, 0])
        P = pts((-6.0, 0.75), (-3.0, 1.5), (0.6, 1.0), (2.45, -1.89))
        T_NOW = 0.45
        tt = ValueTracker(0.0)
        hand = hand_icon(1.0).shift(P[0]).set_z_index(3)
        hand.add_updater(lambda m: m.shift(bez(P, tt.get_value()) - m[-1].get_center()))
        trail = VGroup(*[Dot(bez(P, t), radius=0.045, color=SOFT).set_opacity(0.25 + 0.6 * t / T_NOW)
                         for t in np.linspace(0.02, T_NOW - 0.05, 11)])
        self.say("Watch a hand reach toward a mug. Where will each finger be a second from now?", wait=0,
                 anims=[FadeIn(table), FadeIn(mug), FadeIn(hand)])
        self.play(tt.animate.set_value(T_NOW), LaggedStart(*[FadeIn(d) for d in trail], lag_ratio=1.0),
                  run_time=2.8, rate_func=linear)
        hand.clear_updaters()
        now_lab = txt("now", 20, SOFT).next_to(hand, DOWN, buff=0.12)
        q = txt("?", 72, SOFT).move_to([1.2, -0.75, 0])
        self.play(FadeIn(now_lab), FadeIn(q, scale=0.8))

        # Dynamics: keep the current motion going.
        p_now = bez(P, T_NOW)
        d = bez_d(P, T_NOW)
        d = d / np.linalg.norm(d)
        ext = dashed_arrow(p_now + d * 0.8, p_now + d * 5.6, C_JEPA, sw=4)
        dyn = VGroup(txt("dynamics", 26, C_JEPA, weight=BOLD), txt("keep the current motion going", 20, C_JEPA))
        dyn.arrange(DOWN, buff=0.08).move_to(p_now + d * 4.4 + UP * 1.0)
        self.say("Part of the answer is dynamics: the hand moves at this speed, in this direction, and motion is "
                 "smooth.", wait=0, anims=[FadeIn(dyn)])
        self.play(Create(ext), run_time=1.4)

        # Meaning: it is a mug, and this is a grasp.
        fut = bez_path(P, T_NOW + 0.04, 0.96, C_VLM, sw=4, dashed=True)
        ghost = hand_icon(1.0, C_VLM, C_VLM_L, op=0.9).shift(P[3])
        mug_lab = txt("mug", 24, C_VLM, weight=BOLD).next_to(mug, RIGHT, buff=0.25)
        mean = VGroup(txt("meaning", 26, C_VLM, weight=BOLD), txt("that's a mug, this is a reach,", 20, C_VLM),
                      txt("and a grasp ends at the handle", 20, C_VLM)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        mean.move_to([-3.7, -1.05, 0])
        self.say("The other part is meaning: that is a mug, this is a reach to grasp it, and grasps end with fingers "
                 "around the handle.", wait=0, anims=[FadeOut(q), FadeIn(mean), FadeIn(mug_lab)])
        self.play(Create(fut), run_time=1.6)
        self.play(FadeIn(ghost), run_time=0.8)

        # What each part needs.
        dense = VGroup(*[cell(0.19, 0.3, C_JEPA, 0.75, 1.2) for _ in range(12)]).arrange(RIGHT, buff=0.035)
        dense.move_to([-4.3, 3.2, 0])
        sparse = VGroup(*[cell(0.19, 0.3, C_VLM, 0.75, 1.2).move_to([-0.3 + k * 1.3, 3.2, 0]) for k in range(6)])
        span = Line(sparse[0].get_center(), sparse[-1].get_center(), color=C_VLM, stroke_width=1.5)
        span.set_stroke(opacity=0.5)
        dl = txt("dynamics: many closely spaced frames", 20, C_JEPA).next_to(dense, DOWN, buff=0.16)
        ml = txt("meaning: a long view, plus world knowledge", 20, C_VLM).next_to(sparse, DOWN, buff=0.16)
        self.say("Dynamics needs many closely spaced frames. Meaning needs a long view of the event and knowledge "
                 "about the world.", wait=0,
                 anims=[LaggedStart(*[FadeIn(c) for c in dense], lag_ratio=0.05), FadeIn(dl)])
        self.play(Create(span), LaggedStart(*[FadeIn(c) for c in sparse], lag_ratio=0.2), FadeIn(ml), run_time=1.4)

        dl2 = txt("latent world models, like V-JEPA 2", 20, C_JEPA, weight=BOLD).move_to(dl)
        ml2 = txt("vision–language models (VLMs)", 20, C_VLM, weight=BOLD).move_to(ml)
        box = SurroundingRectangle(VGroup(dense, sparse, dl, ml), color=C_TJ, buff=0.22, corner_radius=0.15,
                                   stroke_width=3)
        self.say("Today's video models are each good at one of these. ThinkJEPA is a way to make them work together.",
                 wait=0, anims=[ReplacementTransform(dl, dl2), ReplacementTransform(ml, ml2)])
        self.play(Create(box), FadeIn(tab_label(box, "ThinkJEPA", C_TJ, 26)), run_time=1.2)
        self.clear_all()


# --------------------------------------------------------------------------
# T02: latent world models and their two limits
# --------------------------------------------------------------------------
class T02_LatentWM(Explainer):
    TITLE = "Latent world models and their blind spots"

    def construct(self):
        y0 = 2.3
        frames = VGroup()
        for k in range(6):
            f = cell(0.5, 0.38, INK, 0.0, 1.6)
            sq = Square(0.09, stroke_width=0).set_fill(SOFT, 0.8).move_to(f.get_center() + [0.15, -0.09, 0])
            hd = Circle(0.05).set_fill(SKIN, 1).set_stroke(INK, 1).move_to(
                f.get_center() + [-0.17 + 0.045 * k, 0.08 - 0.025 * k, 0])
            frames.add(VGroup(f, sq, hd))
        frames.arrange(RIGHT, buff=0.07).move_to([-5.0, y0, 0])
        fl = txt("past frames", 20, SOFT).next_to(frames, DOWN, buff=0.15)
        enc = model_box("encoder", C_JEPA, w=1.4, h=0.75, size=22).move_to([-2.0, y0, 0])
        lat = grid(3, 6, 0.15, 0.04, C_JEPA, 0.85).move_to([-0.15, y0, 0])
        ll = txt("latents", 20, C_JEPA).next_to(lat, DOWN, buff=0.15)
        pred = model_box("predictor", C_JEPA, w=1.55, h=0.75, size=22).move_to([1.8, y0, 0])
        fut = dashed_grid(3, 4, 0.15, 0.04, C_JEPA).move_to([3.65, y0, 0])
        ful = txt("future latents", 20, C_JEPA).next_to(fut, DOWN, buff=0.15)
        pf = cell(0.8, 0.6, SOFT, 0.0, 1.6)
        mtn = Polygon([-0.3, -0.2, 0], [-0.1, 0.1, 0], [0.04, -0.04, 0], [0.18, 0.14, 0], [0.32, -0.2, 0],
                      stroke_width=0).set_fill(SOFT, 0.45)
        sun = Circle(0.06, stroke_width=0).set_fill(SOFT, 0.45).move_to([-0.22, 0.14, 0])
        pix = VGroup(pf, mtn, sun).move_to([5.85, y0, 0])
        pl = txt("no pixels", 20, C_BAD).next_to(pix, DOWN, buff=0.15)
        xm = cross(pix.get_center(), C_BAD, 0.32, 5)
        a1 = arrow(frames.get_right(), enc.get_left())
        a2 = arrow(enc.get_right(), lat.get_left())
        a3 = arrow(lat.get_right(), pred.get_left())
        a4 = arrow(pred.get_right(), fut.get_left())
        a5 = dashed_arrow(fut.get_right() + RIGHT * 0.1, pix.get_left() + LEFT * 0.1, FAINT, sw=3, tip=0.18)
        hdr = tag("a latent world model in the style of V-JEPA 2 (see the V-JEPA 2 video in this series)")
        hdr.to_corner(UL, buff=0.3)

        self.say("A latent world model like V-JEPA 2 encodes frames into feature vectors, or latents, and predicts the "
                 "latents of future frames.", wait=0, anims=[FadeIn(frames), FadeIn(fl), FadeIn(hdr)])
        self.play(GrowArrow(a1), FadeIn(enc), run_time=0.7)
        self.play(GrowArrow(a2), LaggedStart(*[FadeIn(c) for c in lat], lag_ratio=0.02), FadeIn(ll), run_time=0.9)
        self.play(GrowArrow(a3), FadeIn(pred), run_time=0.7)
        self.play(GrowArrow(a4), LaggedStart(*[Create(c) for c in fut], lag_ratio=0.03), FadeIn(ful), run_time=0.9)

        self.say("It never draws pixels. That saves compute and steers the model toward structure, like dynamics and "
                 "physical constraints, rather than appearance.", wait=0, anims=[Create(a5), FadeIn(pix)])
        self.play(Create(xm), FadeIn(pl), run_time=0.8)

        # The short, dense window biases the predictor toward local extrapolation.
        tbl = Line([-6.7, -2.45, 0], [1.75, -2.45, 0], color=FAINT, stroke_width=3)
        mug = mug_icon(0.95).shift([0.95, -2.45 + 0.3515, 0])
        P = pts((-6.2, 0.45), (-4.2, 0.95), (-1.3, 0.55), (0.08, -2.1))
        T_NOW = 0.55
        hand = hand_icon(0.8).shift(bez(P, T_NOW)).set_z_index(3)
        ts = np.linspace(0.03, T_NOW - 0.03, 14)
        trail = VGroup(*[Dot(bez(P, t), radius=0.045, color=SOFT).set_opacity(0.3 + 0.5 * t / T_NOW) for t in ts])
        win = VGroup(*trail[-5:])
        p_now = bez(P, T_NOW)
        d = bez_d(P, T_NOW)
        d = d / np.linalg.norm(d)
        ext = dashed_arrow(p_now + d * 0.6, p_now + d * 3.7, C_JEPA, sw=4)
        ext_l = txt("local extrapolation", 20, C_JEPA).move_to([0.55, -0.35, 0])
        truth = bez_path(P, T_NOW + 0.05, 0.97, C_GT, sw=3.5, dashed=True)
        ghost = hand_icon(0.8, C_GT, "#CFE8D6", op=0.9).shift(P[3])
        tl = txt("actual path", 20, C_GT).move_to([-2.35, -1.45, 0])
        self.say("But its predictor sees only a short, dense window, which biases it toward local extrapolation: keep "
                 "doing what you're doing.", wait=0, anims=[FadeIn(tbl), FadeIn(mug), FadeIn(trail), FadeIn(hand)])
        hl = SurroundingRectangle(win, color=C_JEPA, buff=0.1, corner_radius=0.12, stroke_width=2)
        hl.set_fill(C_JEPA, 0.12)
        wl = txt("short, dense window", 20, C_JEPA).next_to(hl, UP, buff=0.12)
        self.play(*[dd.animate.set_color(C_JEPA).set_opacity(1) for dd in win], FadeIn(hl), FadeIn(wl), run_time=0.8)
        self.play(Create(ext), FadeIn(ext_l), run_time=1.2)
        self.play(Create(truth), FadeIn(ghost), FadeIn(tl), run_time=1.4)

        # Weak semantics: the features don't say what anything is.
        qs = VGroup(*[txt("?", 16, INK, weight=BOLD).move_to(lat[i]) for i in (1, 8, 15)])
        qm = txt("?", 44, C_BAD, weight=BOLD).move_to([1.6, -1.85, 0])
        self.say("And its features come from self-supervised video alone, so it may model how things move without "
                 "knowing what they are.", wait=0, anims=[FadeIn(qs, scale=0.6), FadeIn(qm, scale=0.6)])

        c1 = rbox(4.7, 1.2, C_JEPA, fill_op=0.06).move_to([4.5, 0.15, 0])
        c1t = VGroup(txt("Limited temporal perspective", 21, C_JEPA, weight=BOLD),
                     txt("short window → local extrapolation", 18, SOFT)).arrange(DOWN, buff=0.12)
        c1t.move_to(c1)
        c2 = rbox(4.7, 1.2, C_JEPA, fill_op=0.06).move_to([4.5, -1.35, 0])
        c2t = VGroup(txt("Weak semantic grounding", 21, C_JEPA, weight=BOLD),
                     txt("how things move, not what they are", 18, SOFT)).arrange(DOWN, buff=0.12)
        c2t.move_to(c2)
        self.say("The paper calls these limits a limited temporal perspective and weak semantic grounding.", wait=0,
                 anims=[FadeIn(VGroup(c1, c1t), shift=0.1 * LEFT)])
        self.play(FadeIn(VGroup(c2, c2t), shift=0.1 * LEFT), run_time=0.8)
        self.clear_all()


# --------------------------------------------------------------------------
# T03: why not use the VLM as the predictor?
# --------------------------------------------------------------------------
class T03_WhyNotVLM(Explainer):
    TITLE = "Why not just ask a VLM?"

    def construct(self):
        n = 24
        strip = VGroup(*[cell(0.44, 0.34, INK, 0.0, 1.4) for _ in range(n)]).arrange(RIGHT, buff=0.08)
        strip.move_to([0, 3.05, 0])
        picks = [0, 4, 9, 13, 18, 23]  # Eq. 1 with N = 24, N_u = 6
        vlm = model_box("VLM", C_VLM, w=2.7, h=1.0, size=30, sub="e.g. Qwen3-VL Thinking", sub_size=19)
        vlm.move_to([0, 1.35, 0])
        feeds = VGroup(*[Line(strip[i].get_bottom(), vlm.get_top() + RIGHT * (i - 11.5) * 0.06, color=C_VLM,
                              stroke_width=1.8).set_stroke(opacity=0.6) for i in picks])
        out = rbox(7.8, 0.85, C_VLM, fill_op=0.05).move_to([0, -0.3, 0])
        out_t = Text("“A person reaches for the mug to pick it up.”", font="CMU Serif", font_size=26, color=INK,
                     slant=ITALIC).move_to(out)
        a_out = arrow(vlm.get_bottom(), out.get_top(), C_VLM)
        left_l = VGroup(txt("a few frames,", 20, C_VLM), txt("spread over the whole clip", 20, C_VLM))
        left_l.arrange(DOWN, buff=0.06).move_to([-4.15, 1.35, 0])
        right_l = VGroup(txt("broad knowledge", 20, C_VLM), txt("from pretraining", 20, C_VLM))
        right_l.arrange(DOWN, buff=0.06).move_to([4.15, 1.35, 0])
        self.say("Vision-language models have the opposite profile: a few frames spread across the whole clip, read "
                 "with broad world knowledge.", wait=0, anims=[FadeIn(strip)])
        self.play(*[strip[i].animate.set_fill(C_VLM, 0.85).set_stroke(C_VLM) for i in picks], run_time=0.7)
        self.play(Create(feeds), FadeIn(vlm), FadeIn(left_l), FadeIn(right_l), run_time=1.0)
        self.play(GrowArrow(a_out), FadeIn(out), Write(out_t), run_time=1.4)

        fq = DashedVMobject(RoundedRectangle(width=4.0, height=0.75, corner_radius=0.12, color=SOFT,
                                             stroke_width=2), num_dashes=40).move_to([0, -1.75, 0])
        fq_t = txt("future 3D hand trajectory?", 22, SOFT).move_to(fq)
        a_fq = arrow(out.get_bottom(), fq.get_top(), SOFT)
        self.say("So why not let the VLM predict the future itself? The paper gives three reasons.", wait=0,
                 anims=[GrowArrow(a_fq), FadeIn(fq), FadeIn(fq_t)])
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Three reasons, one card each.
        hdr = txt("Why a VLM makes a poor dense predictor (Sec. 1)", 26, INK).move_to([0, 3.4, 0])
        xs = [-4.45, 0.0, 4.45]
        titles = ["Compute-driven sparsity", "Language-output bottleneck", "Data-regime mismatch"]
        cards, heads = VGroup(), VGroup()
        for k, (x, t) in enumerate(zip(xs, titles)):
            c = rbox(4.25, 4.85, C_VLM, fill_op=0.04, sw=2).move_to([x, 0.37, 0])
            h = txt(f"{k + 1}. {t}", 21, C_VLM, weight=BOLD)
            if h.width > 3.95:
                h.scale_to_fit_width(3.95)
            h.move_to([x, 2.42, 0])
            cards.add(c)
            heads.add(h)

        def summary(x, lines):
            g = VGroup(*[txt(s, 19, INK) for s in lines]).arrange(DOWN, buff=0.07)
            return g.move_to([x, -1.42, 0])

        # 1: attention cost grows with the square of the frame count; fast motion slips between frames.
        x = xs[0]
        gA = grid(4, 4, 0.13, 0.03, C_VLM, 0.8, seed=1).move_to([x - 1.05, 1.4, 0])
        gB = grid(8, 8, 0.13, 0.03, C_VLM, 0.8, seed=2).move_to([x + 0.75, 1.15, 0])
        lA = txt("n frames", 17, SOFT).next_to(gA, DOWN, buff=0.12)
        lB = txt("2n frames: 4× attention", 17, SOFT).next_to(gB, DOWN, buff=0.1)
        sp = VGroup(*[cell(0.26, 0.32, C_VLM, 0.8, 1.2).move_to([x - 1.6 + k * 0.8, -0.35, 0]) for k in range(5)])
        zz = VMobject(color=C_BAD, stroke_width=3).set_points_as_corners(
            [[x + 0.15, -0.35, 0], [x + 0.25, -0.12, 0], [x + 0.35, -0.55, 0], [x + 0.45, -0.12, 0],
             [x + 0.55, -0.55, 0], [x + 0.65, -0.35, 0]])
        zl = txt("missed", 17, C_BAD).next_to(zz, DOWN, buff=0.1)
        s1 = summary(x, ["Only a handful of frames fit,", "so fast motion falls between them."])
        v1 = VGroup(gA, gB, lA, lB, sp, zz, zl)

        # 2: continuous states squeezed into words.
        x = xs[1]
        tr = VGroup(*[Dot([x - 1.35 + 2.7 * u, 1.55 + 0.35 * np.sin(3.2 * u) - 0.2 * u, 0], radius=0.05,
                          color=tcol(u)) for u in np.linspace(0, 1, 16)])
        tl = txt("contact, precise motion", 17, SOFT).next_to(tr, UP, buff=0.12)
        fun = Polygon([x - 1.3, 1.05, 0], [x + 1.3, 1.05, 0], [x + 0.28, 0.2, 0], [x - 0.28, 0.2, 0],
                      color=C_VLM, stroke_width=2).set_fill(C_VLM_L, 0.9)
        chipb = rbox(2.9, 0.5, C_VLM, fill_op=0.08, r=0.1, sw=2).move_to([x, -0.35, 0])
        chipt = Text("“move hand to the mug”", font="CMU Serif", font_size=18, color=INK, slant=ITALIC)
        chipt.move_to(chipb)
        s2 = summary(x, ["Squeezed into words: plans can be", "coherent in text, yet physically", "inconsistent."])
        v2 = VGroup(tr, tl, fun, chipb, chipt)

        # 3: fine-tuning on a small dataset can erase general knowledge.
        x = xs[2]
        know = Circle(radius=0.78, color=C_VLM, stroke_width=2.5).set_fill(C_VLM_L, 0.9).move_to([x - 0.7, 0.75, 0])
        kt = VGroup(txt("general", 18, INK), txt("knowledge", 18, INK)).arrange(DOWN, buff=0.04).move_to(know)
        ds = Square(0.5, color=SOFT, stroke_width=2).set_fill(FAINT, 0.6).move_to([x + 1.3, 0.75, 0])
        dt = VGroup(txt("small action", 16, SOFT), txt("dataset", 16, SOFT)).arrange(DOWN, buff=0.03)
        dt.next_to(ds, DOWN, buff=0.1)
        ft = arrow(ds.get_left(), know.get_right(), SOFT, sw=2.5)
        ftl = txt("fine-tune", 16, SOFT).next_to(ft, UP, buff=0.08)
        s3 = summary(x, ["Naive fine-tuning on little data", "can erase general knowledge", "(catastrophic forgetting)."])
        v3 = VGroup(know, kt, ds, dt, ft, ftl)

        self.say("Compute: attention cost grows quadratically with tokens, so video VLMs see few frames, and fast "
                 "motion slips between them.", wait=0,
                 anims=[FadeIn(hdr), FadeIn(cards[0]), FadeIn(heads[0])])
        self.play(LaggedStart(FadeIn(gA), FadeIn(lA), FadeIn(gB), FadeIn(lB), lag_ratio=0.3), run_time=1.4)
        self.play(FadeIn(sp), run_time=0.5)
        self.play(Create(zz), FadeIn(zl), FadeIn(s1), run_time=1.0)

        self.say("The language bottleneck: contact points and precise trajectories get squeezed into "
                 "language-shaped representations.", wait=0, anims=[FadeIn(cards[1]), FadeIn(heads[1])])
        self.play(LaggedStart(*[FadeIn(dd) for dd in tr], lag_ratio=0.08), FadeIn(tl), run_time=1.2)
        self.play(FadeIn(fun), run_time=0.5)
        self.play(tr.animate.scale(0.35).move_to(fun.get_center() + DOWN * 0.15).set_opacity(0), FadeIn(chipb),
                  FadeIn(chipt), run_time=1.2)
        self.play(FadeIn(s2), run_time=0.6)

        self.say("Data: adapting a big VLM to a small, specialized dataset risks catastrophic forgetting of the very "
                 "knowledge you wanted.", wait=0, anims=[FadeIn(cards[2]), FadeIn(heads[2]), FadeIn(know), FadeIn(kt)])
        self.play(FadeIn(ds), FadeIn(dt), GrowArrow(ft), FadeIn(ftl), run_time=0.8)
        self.play(know.animate.scale(0.55).set_stroke(C_BAD), kt.animate.scale(0.7).set_opacity(0.5), run_time=1.2)
        fg = txt("forgotten", 17, C_BAD).next_to(know, DOWN, buff=0.1)
        self.play(FadeIn(fg), FadeIn(s3), run_time=0.6)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # The numbers: a log axis of average joint error on EgoDex.
        lo, hi, xl, xr = -1.4, 1.35, -6.0, 6.0

        def X(v):
            return xl + (np.log10(v) - lo) / (hi - lo) * (xr - xl)

        ay = 0.25
        axis = Line([xl, ay, 0], [xr, ay, 0], color=INK, stroke_width=2)
        ticks = VGroup()
        for v, s in ((0.05, "5 cm"), (0.1, "10 cm"), (0.2, "20 cm"), (0.5, "50 cm"), (1, "1 m"), (2, "2 m"),
                     (5, "5 m"), (10, "10 m")):
            ticks.add(Line([X(v), ay - 0.08, 0], [X(v), ay + 0.08, 0], color=INK, stroke_width=2))
            ticks.add(txt(s, 18, SOFT).move_to([X(v), ay - 0.35, 0]))
        ttl = txt("average joint error on EgoDex (ADE, log scale): lower is better", 24, INK).move_to([0, 2.9, 0])
        m_j = marker("o", C_JEPA, 0.3).move_to([X(0.071), ay, 0])
        l_j = VGroup(txt("V-JEPA predictor", 20, C_JEPA, weight=BOLD), txt("7.1 cm", 20, C_JEPA))
        l_j.arrange(DOWN, buff=0.06).next_to(m_j, UP, buff=0.3)
        m_v = marker("^", C_VLM, 0.32).move_to([X(0.142), ay, 0])
        l_v = VGroup(txt("VLM features + trained head", 20, C_VLM, weight=BOLD), txt("14.2 cm", 20, C_VLM))
        l_v.arrange(DOWN, buff=0.06).next_to(m_v, DOWN, buff=0.75)
        m_p = marker("^", BG, 0.32).set_stroke(C_VLM, 3).move_to([X(10.855), ay, 0])
        l_p = VGroup(txt("VLM prompted directly", 20, C_VLM, weight=BOLD), txt("10.9 m, often unparseable", 20, C_VLM))
        l_p.arrange(DOWN, buff=0.06).next_to(m_p, UP, buff=0.3)
        src = tag("Tables 1 and 12; ADE is in metres (accuracy uses a 0.05 m threshold)").move_to([0, -1.95, 0])
        self.say("Prompted to output hand trajectories directly, Qwen3-VL is off by 10.9 meters on average, and its "
                 "outputs often fail to parse.", wait=0,
                 anims=[FadeIn(ttl), Create(axis), FadeIn(ticks), FadeIn(src)])
        self.play(FadeIn(m_j, scale=0.5), FadeIn(l_j), run_time=0.6)
        self.play(FadeIn(m_p, scale=0.5), FadeIn(l_p), run_time=0.8)
        self.say("Even with a trained head on its features, the VLM alone errs by 14.2 centimeters, twice the 7.1 of a "
                 "plain V-JEPA predictor.", wait=0, anims=[FadeIn(m_v, scale=0.5), FadeIn(l_v)])
        self.play(Indicate(m_j, color=C_JEPA, scale_factor=1.4), run_time=1.0)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # The conclusion: a thinker, not a predictor.
        th = model_box("VLM", C_VLM, w=2.6, h=1.0, size=30, sub="thinker", sub_size=22).move_to([-3.6, 0.6, 0])
        pr = model_box("JEPA", C_JEPA, w=2.6, h=1.0, size=30, sub="predictor", sub_size=22).move_to([1.6, 0.6, 0])
        g = arrow(th.get_right(), pr.get_left(), C_TJ, sw=5, tip=0.25)
        gl = txt("guidance", 22, C_TJ, weight=BOLD).next_to(g, UP, buff=0.12)
        o = arrow(pr.get_right(), pr.get_right() + RIGHT * 1.5, SOFT)
        ol = txt("future", 22, SOFT).next_to(o, RIGHT, buff=0.12)
        self.say("So the VLM should be a thinker that guides the predictor, not the predictor itself.", wait=0,
                 anims=[FadeIn(th), FadeIn(pr)])
        self.play(GrowArrow(g), FadeIn(gl), GrowArrow(o), FadeIn(ol), run_time=1.0)
        self.clear_all()


# --------------------------------------------------------------------------
# T04: two clocks
# --------------------------------------------------------------------------
class T04_TwoClocks(Explainer):
    TITLE = "Two clocks: dual-temporal sampling"

    def construct(self):
        N, NU, ND = 29, 8, 8
        w, h, gap = 0.3, 0.36, 0.045
        pitch = w + gap
        y = 2.2
        x0 = -6.29 + w / 2
        obs = VGroup(*[cell(w, h, INK, 0.0, 1.4).move_to([x0 + i * pitch, y, 0]) for i in range(N)])
        fx0 = obs[-1].get_center()[0] + pitch + 0.3
        fut = VGroup(*[DashedVMobject(cell(w, h, SOFT, 0.0, 1.4), num_dashes=12).move_to([fx0 + i * pitch, y, 0])
                       for i in range(7)])
        sep_x = (obs[-1].get_right()[0] + fut[0].get_left()[0]) / 2
        sep = DashedLine([sep_x, y + 0.42, 0], [sep_x, y - 0.42, 0], color=SOFT, stroke_width=2)
        fut_l = txt("future", 20, SOFT).next_to(fut, UP, buff=0.18)
        note = tag("schematic (Sec. 3.2): frame counts are illustrative").to_corner(UR, buff=0.25)
        self.say("The first design choice: which frames does each branch see? ThinkJEPA gives the two branches "
                 "different clocks.", wait=0, anims=[LaggedStart(*[FadeIn(c) for c in obs], lag_ratio=0.03),
                                                     FadeIn(fut), Create(sep), FadeIn(fut_l), FadeIn(note)])

        # Dense window for the JEPA branch (Eq. 2).
        win = VGroup(*obs[N - ND:])
        br = Brace(win, DOWN, buff=0.08, color=C_JEPA)
        brl = Tex(r"JEPA branch: $N_d$ consecutive frames, every one kept", font_size=30, color=C_JEPA)
        brl.next_to(br, DOWN, buff=0.1).align_to(br, RIGHT)
        self.say("The JEPA branch gets a short window of consecutive frames, every one kept, to catch fast motion and "
                 "contact.", wait=0, anims=[*[c.animate.set_fill(C_JEPA, 0.8).set_stroke(C_JEPA) for c in win]])
        self.play(GrowFromCenter(br), FadeIn(brl), run_time=0.8)

        # Uniform samples for the thinker (Eq. 1).
        s_idx = [int(np.floor(1 + (i - 1) * (N - 1) / (NU - 1))) for i in range(1, NU + 1)]  # 1, 5, ..., 29
        mk = VGroup(*[Triangle().scale(0.09).rotate(PI).set_fill(C_VLM, 1).set_stroke(width=0)
                      .next_to(obs[s - 1], UP, buff=0.08) for s in s_idx])
        nums = VGroup(*[txt(str(s), 16, C_VLM).next_to(mk[k], UP, buff=0.06) for k, s in enumerate(s_idx)])
        span = Line([obs[0].get_center()[0], y + 0.95, 0], [obs[-1].get_center()[0], y + 0.95, 0], color=C_VLM,
                    stroke_width=2)
        ends = VGroup(*[Line(p + UP * 0.08, p + DOWN * 0.08, color=C_VLM, stroke_width=2)
                        for p in (span.get_start(), span.get_end())])
        spl = Tex(r"thinker: $N_u$ frames spread evenly over the whole observation", font_size=30, color=C_VLM)
        spl.next_to(span, UP, buff=0.12).align_to(span, LEFT)
        self.say("The thinker gets a few frames spaced evenly across the whole observation, so it sees how the event "
                 "unfolds.", wait=0, anims=[LaggedStart(*[FadeIn(m, shift=0.1 * DOWN) for m in mk], lag_ratio=0.15)])
        self.play(*[obs[s - 1].animate.set_stroke(C_VLM, 3.5) for s in s_idx], FadeIn(nums), Create(span),
                  FadeIn(ends), FadeIn(spl), run_time=1.0)

        # The equations.
        e1 = MathTex(r"v_u = \{ I_{s_i} \}_{i=1}^{N_u},\quad s_i = \left\lfloor 1 + (i-1)\,\frac{N-1}{N_u-1} "
                     r"\right\rfloor", font_size=38, color=C_VLM)
        e2 = MathTex(r"v_d = \{ I_t \}_{t=t_0}^{\,t_0+N_d-1}", font_size=38, color=C_JEPA)
        n1 = MathTex(r"(1)", font_size=30, color=SOFT)
        n2 = MathTex(r"(2)", font_size=30, color=SOFT)
        e1.move_to([-2.4, 0.15, 0])
        e2.move_to([-2.4, -1.15, 0]).align_to(e1, LEFT)
        n1.next_to(e1, LEFT, buff=0.35)
        n2.next_to(e2, LEFT, buff=0.35).align_to(n1, LEFT)
        x1 = Tex(r"$N=29,\ N_u=8$:\ \ $s = 1, 5, 9, \dots, 29$", font_size=30, color=C_VLM)
        x1.next_to(e1, RIGHT, buff=0.6)
        x2 = Tex(r"$t_0=22,\ N_d=8$:\ \ $t = 22, \dots, 29$", font_size=30, color=C_JEPA)
        x2.next_to(e2, RIGHT, buff=0.6).align_to(x1, LEFT)
        self.say("Equation 1 picks those evenly spaced indices; Equation 2 is just the contiguous dense window.",
                 wait=0, anims=[FadeIn(n1), Write(e1)])
        self.play(FadeIn(x1), run_time=0.6)
        self.play(FadeIn(n2), Write(e2), run_time=1.0)
        self.play(FadeIn(x2), run_time=0.6)
        self.hold()
        self.play(FadeOut(VGroup(e1, e2, n1, n2, x1, x2)), run_time=0.5)

        # The trade-off, illustrated: one frame budget, two ends of the curve.
        ox, oy, W, H = -5.6, -2.3, 5.0, 2.9
        ax = VGroup(Arrow([ox, oy, 0], [ox + W + 0.2, oy, 0], buff=0, color=INK, stroke_width=2.5, tip_length=0.16),
                    Arrow([ox, oy, 0], [ox, oy + H + 0.2, 0], buff=0, color=INK, stroke_width=2.5, tip_length=0.16))
        xl_ = txt("time span covered", 19, SOFT).next_to(ax[0], DOWN, buff=0.08).align_to(ax[0], RIGHT)
        yl_ = txt("frames per second", 19, SOFT).rotate(PI / 2).next_to(ax[1], LEFT, buff=0.08).align_to(ax[1], UP)

        def C(s):  # one budget: rate = k / span, both normalised to the plot box
            return np.array([ox + s * W, oy + min(0.16 / s, 1.0) * H, 0])

        curve = VMobject(color=SOFT, stroke_width=3).set_points_smoothly([C(s) for s in np.linspace(0.17, 1.0, 40)])
        cl = Text("one frame budget", font="CMU Serif", font_size=18, color=SOFT, slant=ITALIC)
        cl.move_to([-2.0, -2.06, 0])
        pj = Dot(C(0.2), radius=0.11, color=C_JEPA)
        pv = Dot(C(0.95), radius=0.11, color=C_VLM)
        pm = Dot(C(0.4), radius=0.09, color=C_BASE)
        lj = txt("JEPA: short, dense", 19, C_JEPA, weight=BOLD).next_to(pj, RIGHT, buff=0.15)
        lv = txt("thinker: long, sparse", 19, C_VLM, weight=BOLD).move_to(pv.get_center() + UP * 0.5 + LEFT * 0.3)
        lm = txt("one rate: a compromise", 17, SOFT).next_to(pm, RIGHT, buff=0.12).shift(UP * 0.25)
        right = VGroup(txt("Any single sampling rate is one point", 22, INK),
                       txt("on this curve: dense or long, not both.", 22, INK),
                       txt("ThinkJEPA runs two samplers,", 22, C_TJ),
                       txt("one at each end.", 22, C_TJ)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        right.move_to([3.4, -0.75, 0])
        il = tag("illustrative").next_to(ax[1], UP, buff=0.05).align_to(ax[1], LEFT)
        self.say("With a fixed frame budget, you can cover a long span or sample densely, but not both. Here, each "
                 "branch takes one end.", wait=0, anims=[FadeIn(ax), FadeIn(xl_), FadeIn(yl_), FadeIn(il)])
        self.play(Create(curve), FadeIn(cl), run_time=1.0)
        self.play(FadeIn(pm, scale=0.5), FadeIn(lm), FadeIn(right[:2]), run_time=0.8)
        self.play(FadeIn(pj, scale=0.5), FadeIn(lj), FadeIn(pv, scale=0.5), FadeIn(lv), FadeIn(right[2:]),
                  run_time=0.9)
        fps = tag("(see the frame-rate video in this series)", 18)
        fps.next_to(right, DOWN, buff=0.25).align_to(right, LEFT)
        self.say("It's the frame-rate trade-off from the earlier video in this series, resolved by using two rates "
                 "instead of choosing one.", wait=0, anims=[FadeIn(fps)])
        self.play(Indicate(pj, color=C_JEPA, scale_factor=1.6), Indicate(pv, color=C_VLM, scale_factor=1.6),
                  run_time=1.2)

        # Observation only.
        shade = Rectangle(width=fut.width + 0.2, height=h + 0.3, stroke_width=0).set_fill(SOFT, 0.18).move_to(fut)
        lk = lock_icon(1.1).move_to(fut.get_center())
        hid = txt("never shown to either branch", 18, SOFT).next_to(fut, DOWN, buff=0.2)
        self.say("Both branches see only observed frames. The thinker never peeks at the future it is helping to "
                 "predict.", wait=0, anims=[FadeIn(shade), FadeIn(lk, scale=0.6)])
        self.play(FadeIn(hid), run_time=0.6)
        self.clear_all()


def skeleton(s=1.0, color=INK, sw=2.0) -> VGroup:
    """A small hand skeleton: a wrist and five fingers of three joints each."""
    g = VGroup()
    wrist = np.array([0.0, -0.35, 0.0])
    for tx, ty in ((-0.32, 0.05), (-0.16, 0.32), (0.0, 0.38), (0.15, 0.33), (0.28, 0.18)):
        tip = np.array([tx, ty, 0.0])
        js = [wrist + (tip - wrist) * f for f in (0.45, 0.72, 1.0)]
        g.add(VMobject(color=color, stroke_width=sw).set_points_as_corners([wrist, *js]))
        for j in js:
            g.add(Dot(j, radius=0.03, color=color))
    g.add(Dot(wrist, radius=0.045, color=color))
    return g.scale(s)


def layer_box(sym, color, w=0.7, h=0.85) -> VGroup:
    b = rbox(w, h, color, fill_op=0.12, r=0.1, sw=2.2)
    t = MathTex(sym, font_size=34, color=color).move_to(b)
    return VGroup(b, t)


# --------------------------------------------------------------------------
# T05: the architecture (Fig. 1)
# --------------------------------------------------------------------------
class T05_Architecture(Explainer):
    TITLE = "The architecture"

    def construct(self):
        yv, yj = 2.45, -0.95
        vid = VGroup()
        for k in (2, 1, 0):
            vid.add(cell(0.9, 0.68, INK, 1.0, 1.6, fill=BG).move_to([-6.35 + 0.09 * k, 0.75 + 0.09 * k, 0]))
        front = vid[-1]
        vid.add(Circle(0.07).set_fill(SKIN, 1).set_stroke(INK, 1).move_to(front.get_center() + [-0.18, 0.08, 0]))
        vid.add(Square(0.13, stroke_width=0).set_fill(SOFT, 0.8).move_to(front.get_center() + [0.22, -0.12, 0]))
        vl = txt("video", 17, SOFT).next_to(front, DOWN, buff=0.12)

        vs = VGroup(*[cell(0.17, 0.27, C_VLM, 0.85, 1.2).move_to([-5.05 + k * 0.33, yv, 0]) for k in range(4)])
        js = VGroup(*[cell(0.13, 0.27, C_JEPA, 0.85, 1.0) for _ in range(7)]).arrange(RIGHT, buff=0.03)
        js.move_to([-4.55, yj, 0])
        vsl = txt("uniform", 18, C_VLM).next_to(vs, UP, buff=0.12)
        jsl = txt("dense", 18, C_JEPA).next_to(js, DOWN, buff=0.12)
        av = arrow(vid.get_corner(UR) + DOWN * 0.15, vs.get_left() + LEFT * 0.02, C_VLM, sw=2.5)
        aj = arrow(front.get_right() + DOWN * 0.1, js.get_left() + LEFT * 0.02, C_JEPA, sw=2.5)

        vit = model_box("ViT", C_VLM, w=1.35, h=0.85, size=24, sub="tokenizer", sub_size=16).move_to([-2.95, yv, 0])
        jenc = model_box("V-JEPA", C_JEPA, w=1.35, h=0.85, size=21, sub="encoder", sub_size=16).move_to([-2.95, yj, 0])
        LX = [-1.45, -0.55, 0.35, 2.15]
        Ls = VGroup(*[layer_box(s, C_VLM).move_to([x, yv, 0]) for s, x in zip(("L_0", "L_1", "L_2", "L_N"), LX)])
        Ts = VGroup(*[layer_box(s, C_JEPA).move_to([x, yj, 0]) for s, x in zip(("T_0", "T_1", "T_2", "T_K"), LX)])
        ldots = MathTex(r"\cdots", font_size=40, color=C_VLM).move_to([1.25, yv, 0])
        tdots = MathTex(r"\cdots", font_size=40, color=C_JEPA).move_to([1.25, yj, 0])
        Ll = txt("LLM layers", 20, C_VLM).next_to(VGroup(Ls), UP, buff=0.15)
        Tl = txt("V-JEPA predictor blocks", 20, C_JEPA).next_to(VGroup(Ts), DOWN, buff=0.15)

        def chain(boxes, dots, color):
            a = VGroup()
            seq = [boxes[0], boxes[1], boxes[2], dots, boxes[3]]
            for p, q in zip(seq[:-1], seq[1:]):
                a.add(arrow(p.get_right(), q.get_left(), color, sw=2.2, buff=0.06, tip=0.13))
            return a

        lch = chain(Ls, ldots, C_VLM)
        tch = chain(Ts, tdots, C_JEPA)
        a_vit = arrow(vs.get_right(), vit.get_left(), C_VLM, sw=2.5)
        a_l0 = arrow(vit.get_right(), Ls[0].get_left(), C_VLM, sw=2.5, buff=0.06, tip=0.13)
        a_enc = arrow(js.get_right(), jenc.get_left(), C_JEPA, sw=2.5)
        a_t0 = arrow(jenc.get_right(), Ts[0].get_left(), C_JEPA, sw=2.5, buff=0.06, tip=0.13)
        pct = Tex(r"prompt $p$: a general summarization request", font_size=24, color=C_VLM)
        pch = rbox(pct.width + 0.35, 0.42, C_VLM, fill_op=0.06, r=0.1, sw=1.5)
        pch.move_to([-6.85 + pch.width / 2, 3.55, 0])
        pct.move_to(pch)
        a_p = arrow(pch.get_right(), Ls[0].get_top() + LEFT * 0.12, C_VLM, sw=2, buff=0.05, tip=0.13)
        name = VGroup(txt("Qwen3-VL", 20, C_VLM, weight=BOLD), txt("(Thinking)", 18, C_VLM))
        name.arrange(DOWN, buff=0.05).move_to([3.9, yv + 0.15, 0])

        self.say("Here is the whole model. Along the bottom runs a standard V-JEPA pipeline: encode the dense frames, "
                 "then predict future latents.", wait=0, anims=[FadeIn(vid), FadeIn(vl)])
        self.play(GrowArrow(aj), FadeIn(js), FadeIn(jsl), run_time=0.7)
        self.play(GrowArrow(a_enc), FadeIn(jenc), run_time=0.6)
        self.play(GrowArrow(a_t0), LaggedStart(*[FadeIn(t) for t in Ts], lag_ratio=0.2), FadeIn(tdots),
                  FadeIn(tch), FadeIn(Tl), run_time=1.2)

        self.say("Along the top, the thinker, Qwen3-VL in its Thinking variant, reads the sparse frames and a general "
                 "summarize-the-video prompt.", wait=0, anims=[GrowArrow(av), FadeIn(vs), FadeIn(vsl)])
        self.play(GrowArrow(a_vit), FadeIn(vit), run_time=0.6)
        self.play(GrowArrow(a_l0), LaggedStart(*[FadeIn(l) for l in Ls], lag_ratio=0.2), FadeIn(ldots), FadeIn(lch),
                  FadeIn(Ll), FadeIn(name), run_time=1.2)
        self.play(FadeIn(pch), FadeIn(pct), GrowArrow(a_p), run_time=0.8)

        band = rbox(6.2, 0.44, C_TJ, fill_op=0.08, r=0.12, sw=2).move_to([-0.4, 1.42, 0])
        bandl = txt("pyramid representation extraction", 19, C_TJ).move_to(band)
        taps = VGroup(*[Line([x, yv - 0.425, 0], [x, band.get_top()[1], 0], color=C_TJ, stroke_width=2.2)
                        for x in [-2.95] + LX])
        film = VGroup(*[arrow([x, band.get_bottom()[1], 0], [x, yj + 0.425, 0], C_TJ, sw=3, buff=0.04) for x in LX])
        fl = VGroup(txt("FiLM", 22, C_TJ, weight=BOLD), txt("into every block", 17, C_TJ)).arrange(DOWN, buff=0.05)
        fl.move_to([3.25, 0.3, 0])
        self.say("Its internal states are distilled into guidance and fed into every block of the predictor.", wait=0,
                 anims=[Create(taps), FadeIn(band), FadeIn(bandl)])
        self.play(LaggedStart(*[GrowArrow(a) for a in film], lag_ratio=0.15), FadeIn(fl), run_time=1.2)

        cat = VGroup(grid(2, 3, 0.11, 0.03, C_JEPA, 0.85), dashed_grid(2, 3, 0.11, 0.03, C_JEPA, sw=1.4))
        cat.arrange(RIGHT, buff=0.07).move_to([3.4, yj, 0])
        catl = txt("past + predicted", 16, C_JEPA).next_to(cat, DOWN, buff=0.12)
        head = model_box("task head", INK, w=1.2, h=0.72, size=18).move_to([4.85, yj, 0])
        out = skeleton(0.95, INK).move_to([6.3, yj + 0.1, 0])
        outl = VGroup(txt("3D joints", 17, INK), txt("32 steps × 52", 15, SOFT)).arrange(DOWN, buff=0.03)
        outl.next_to(out, DOWN, buff=0.1)
        a_c = arrow(Ts[3].get_right(), cat.get_left(), C_JEPA, sw=2.2, buff=0.06, tip=0.13)
        a_h = arrow(cat.get_right(), head.get_left(), SOFT, sw=2.2, buff=0.06, tip=0.13)
        a_o = arrow(head.get_right(), out.get_left(), SOFT, sw=2.2, buff=0.06, tip=0.13)
        self.say("Predicted future latents are appended to the past ones, and a small head turns the sequence into 3D "
                 "positions for 52 hand joints.", wait=0, anims=[GrowArrow(a_c), FadeIn(cat), FadeIn(catl)])
        self.play(GrowArrow(a_h), FadeIn(head), run_time=0.6)
        self.play(GrowArrow(a_o), FadeIn(out), FadeIn(outl), run_time=0.8)

        e5 = MathTex(r"\hat F^{\,\mathrm{fut}}", "=", r"g\big(", r"F^{\,\mathrm{past}}(v_d)", r";\;", r"\phi(v_u)",
                     ",", "p", r"\big)", font_size=46, color=INK)
        for i, c in ((0, C_JEPA), (3, C_JEPA), (5, C_VLM), (7, C_VLM)):
            e5[i].set_color(c)
        e5.move_to([-0.6, -2.2, 0])
        n5 = MathTex("(5)", font_size=30, color=SOFT).next_to(e5, RIGHT, buff=0.5)
        self.say("In one line: future latents are a function of the past latents, guided by the thinker's features and "
                 "the prompt.", wait=0, anims=[Write(e5), FadeIn(n5)])
        self.play(Indicate(e5[3], color=C_JEPA), run_time=0.8)
        self.play(Indicate(e5[5], color=C_VLM), Indicate(e5[7], color=C_VLM), run_time=0.8)

        fz = DashedVMobject(SurroundingRectangle(VGroup(vit, Ls, ldots), buff=0.12, corner_radius=0.12,
                                                 color=C_VLM, stroke_width=2.5), num_dashes=80)
        fzl = VGroup(txt("frozen; features", 17, C_VLM), txt("cached once", 17, C_VLM)).arrange(DOWN, buff=0.04)
        fzl.next_to(name, DOWN, buff=0.12)
        self.say("The thinker stays frozen. Its features are computed once and cached, so the big model runs once per "
                 "clip, not once per training step.", wait=0, anims=[Create(fz), FadeIn(fzl)])
        self.clear_all()


# --------------------------------------------------------------------------
# T06: the pyramid
# --------------------------------------------------------------------------
C_VIT = "#A4461A"  # the vision encoder's own tokens


class T06_Pyramid(Explainer):
    TITLE = "Reading the thinker: the pyramid"

    def construct(self):
        P, S = 0.13, 0.1
        ne, na, nl = 12, 4, 28
        xe0 = -5.55
        xa0 = xe0 + ne * P + 0.22
        yr0 = -1.5
        rng = np.random.default_rng(3)

        def colx(c):
            return xe0 + c * P if c < ne else xa0 + (c - ne) * P

        rows = VGroup()
        for r in range(nl):
            row = VGroup(*[Square(S, stroke_width=0).set_fill(C_VLM, 0.22 + 0.5 * rng.random())
                           .move_to([colx(c), yr0 + r * P, 0]) for c in range(ne + na)])
            rows.add(row)
        vit = VGroup(*[Square(S, stroke_width=0).set_fill(C_VIT, 0.55 + 0.4 * rng.random())
                       .move_to([colx(c), yr0 - 0.33, 0]) for c in range(ne)])
        ec = (colx(0) + colx(ne - 1)) / 2
        ac = (colx(ne) + colx(ne + na - 1)) / 2
        el = VGroup(txt("encoding", 20, C_VLM, weight=BOLD), txt("480 tokens", 16, SOFT)).arrange(DOWN, buff=0.05)
        el.move_to([ec, 2.55, 0])
        al = VGroup(txt("AR", 20, C_VLM, weight=BOLD), txt("15", 16, SOFT)).arrange(DOWN, buff=0.05)
        al.move_to([ac, 2.55, 0])
        lx = xe0 - 0.2
        l27 = txt("layer 27", 16, SOFT).move_to([lx, yr0 + 27 * P, 0], aligned_edge=RIGHT)
        l0 = txt("layer 0", 16, SOFT).move_to([lx, yr0, 0], aligned_edge=RIGHT)
        lv = txt("ViT", 16, C_VIT, weight=BOLD).move_to([lx, yr0 - 0.33, 0], aligned_edge=RIGHT)
        right = colx(ne + na - 1) + 0.12
        last = SurroundingRectangle(rows[27], color=C_VLM, buff=0.03, stroke_width=2)
        lastl = txt("final layer?", 19, C_VLM).next_to(last, RIGHT, buff=0.2)
        self.say("Which of the thinker's internal states should guide the predictor? The obvious choice, its final "
                 "layer, is not the best one.", wait=0,
                 anims=[LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.06, run_time=1.6), FadeIn(vit),
                        FadeIn(el), FadeIn(al), FadeIn(l27), FadeIn(l0), FadeIn(lv)])
        self.play(Create(last), FadeIn(lastl), run_time=0.7)

        dx = right + 0.5
        dep = DoubleArrow([dx, yr0, 0], [dx, yr0 + 27 * P, 0], color=SOFT, stroke_width=2.5, tip_length=0.16, buff=0)
        top_l = VGroup(txt("shaped for the next word", 18, SOFT), txt("(language generation)", 16, SOFT))
        top_l.arrange(DOWN, buff=0.04, aligned_edge=LEFT).next_to(dep.get_top(), RIGHT, buff=0.2).shift(DOWN * 0.3)
        bot_l = VGroup(txt("more visual detail,", 18, SOFT), txt("better spatial sensitivity", 18, SOFT))
        bot_l.arrange(DOWN, buff=0.04, aligned_edge=LEFT).next_to(dep.get_bottom(), RIGHT, buff=0.2).shift(UP * 0.3)
        self.say("Deep layers are shaped toward predicting the next word. Intermediate layers keep more visual detail "
                 "and spatial sensitivity.", wait=0, anims=[FadeOut(lastl), GrowFromCenter(dep)])
        self.play(FadeIn(top_l), FadeIn(bot_l), run_time=0.8)

        tapped = [0, 4, 8, 12, 16, 20, 24, 27]
        outl = VGroup(*[SurroundingRectangle(rows[r], color=C_TJ, buff=0.025, stroke_width=1.8) for r in tapped])
        outv = SurroundingRectangle(vit, color=C_TJ, buff=0.025, stroke_width=1.8)
        nums = VGroup(*[txt(str(r), 15, C_TJ).move_to([lx, yr0 + r * P, 0], aligned_edge=RIGHT) for r in tapped])
        pool = model_box("pool + project", C_TJ, w=1.8, h=0.8, size=19).move_to([-1.25, 0.25, 0])
        fan = VGroup(*[Line([right + 0.05, yr0 + r * P, 0], pool.get_left() + UP * (0.3 - 0.6 * k / 8), color=C_TJ,
                            stroke_width=1.6).set_stroke(opacity=0.8) for k, r in enumerate(tapped)])
        fan.add(Line([colx(ne - 1) + 0.1, yr0 - 0.33, 0], pool.get_left() + DOWN * 0.3, color=C_TJ,
                     stroke_width=1.6).set_stroke(opacity=0.8))
        self.say("So ThinkJEPA taps eight depths, layers 0, 4, 8 and so on up to 27, plus the vision encoder's own "
                 "tokens: a pyramid over depth.", wait=0,
                 anims=[FadeOut(VGroup(dep, top_l, bot_l, last, l27, l0)), Create(outl), Create(outv), FadeIn(nums)])
        self.play(Create(fan), FadeIn(pool), run_time=1.2)

        ein = txt("input side", 16, SOFT).move_to([ec, yr0 - 0.68, 0])
        aout = txt("generated", 16, SOFT).move_to([ac + 0.1, yr0 - 0.68, 0])
        self.say("It reads two kinds of positions: 480 encoding tokens on the input side, and 15 autoregressive tokens "
                 "the thinker generates.", wait=0, anims=[Indicate(el, color=C_VLM), FadeIn(ein)])
        self.play(Indicate(al, color=C_VLM), FadeIn(aout), run_time=1.0)

        phi = MathTex(r"\phi(v_u)", font_size=38, color=C_TJ).move_to([0.6, 0.25, 0])
        adp = model_box("MLP adapters", C_TJ, w=1.8, h=0.8, size=19).move_to([2.35, 0.25, 0])
        ys = [-1.25 + k * 0.27 for k in range(12)]
        blocks = VGroup(*[Rectangle(width=1.1, height=0.2, stroke_width=1.5, color=C_JEPA).set_fill(C_JEPA, 0.2)
                          .move_to([5.45, y, 0]) for y in ys])
        rays = VGroup(*[Line(adp.get_right(), [4.88, y, 0], color=C_TJ, stroke_width=1.5).set_stroke(opacity=0.8)
                        for y in ys])
        gb = Tex(r"$(\gamma_\ell, \beta_\ell)$ for each block $\ell$", font_size=28, color=C_TJ)
        gb.move_to([4.15, 2.15, 0])
        bl = txt("V-JEPA predictor, 12 blocks", 17, C_JEPA).next_to(blocks, DOWN, buff=0.15)
        a1 = arrow(pool.get_right(), phi.get_left(), C_TJ, sw=2.5, buff=0.08, tip=0.14)
        a2 = arrow(phi.get_right(), adp.get_left(), C_TJ, sw=2.5, buff=0.08, tip=0.14)
        self.say("Everything is pooled, projected to the predictor's width, and turned into per-block modulation "
                 "parameters by small MLPs.", wait=0, anims=[GrowArrow(a1), FadeIn(phi)])
        self.play(GrowArrow(a2), FadeIn(adp), run_time=0.7)
        self.play(FadeIn(blocks), FadeIn(bl), Create(rays), FadeIn(gb), run_time=1.2)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Ablations (Tables 5 and 6).
        ttl = txt("EgoDex ablations (Tables 5 and 6): average joint error, ADE ↓", 24).move_to([0, 3.35, 0])
        x_lab, x0, scale = -0.85, -0.7, 5.6 / 0.143
        rows_ = [("no thinker: plain V-JEPA predictor", 0.071, C_JEPA),
                 ("last layer only", 0.128, C_VLM),
                 ("middle layer only", 0.128, C_VLM),
                 ("encoding tokens only, + predictor", 0.128, C_VLM),
                 ("AR tokens only, + predictor", 0.128, C_VLM),
                 ("no dual-temporal sampling", 0.128, C_VLM),
                 ("AR tokens alone, no JEPA", 0.142, C_BASE),
                 ("encoding tokens alone, no JEPA", 0.143, C_BASE)]
        labs, bars, vals = hbar_rows(rows_, x_lab, x0, scale, 1.95, 0.44)
        fl_, fb, fv = hbar_rows([("full pyramid: both token types, all depths", 0.061, C_TJ)], x_lab, x0, scale, 2.55,
                                0.44)
        xr = x0 + 0.071 * scale
        ref = DashedLine([xr, 2.25, 0], [xr, -1.35, 0], color=C_JEPA, stroke_width=2)
        refl = txt("no thinker", 17, C_JEPA).next_to(ref, DOWN, buff=0.08)
        self.say("The ablations are stark. Every partial version, one token type, one depth or no dual sampling, lands "
                 "near 0.128: worse than no thinker.", wait=0,
                 anims=[FadeIn(ttl), FadeIn(labs[0]), GrowFromEdge(bars[0], LEFT), FadeIn(vals[0])])
        self.play(Create(ref), FadeIn(refl), run_time=0.6)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(labs[i]), GrowFromEdge(bars[i], LEFT), FadeIn(vals[i]))
                                for i in range(1, 8)], lag_ratio=0.25), run_time=2.4)
        self.say("Only the full pyramid, both token types at every tapped depth, beats the plain predictor: 0.061 "
                 "against 0.071.", wait=0, anims=[FadeIn(fl_), GrowFromEdge(fb[0], LEFT), FadeIn(fv)])
        self.play(Circumscribe(VGroup(fl_, fb, fv), color=C_TJ, buff=0.08), run_time=1.2)
        self.clear_all()


# --------------------------------------------------------------------------
# T07: FiLM
# --------------------------------------------------------------------------
class T07_FiLM(Explainer):
    TITLE = "FiLM: how the guidance gets in"

    def construct(self):
        cx = -3.24
        eq = MathTex(r"\mathrm{FiLM}(z;\,\gamma_\ell,\beta_\ell)", "=", r"\gamma_\ell", r"\odot", "z", "+",
                     r"\beta_\ell", font_size=44, color=INK).move_to([cx, 3.15, 0])
        for i, c in ((2, C_TJ), (6, C_TJ), (4, C_JEPA)):
            eq[i].set_color(c)
        n6 = MathTex("(6)", font_size=30, color=SOFT).next_to(eq, RIGHT, buff=0.4)
        zs = [0.9, -0.6, 1.2, 0.4, -1.0, 0.7, -0.3, 1.0]
        gs = [1.5, 0.5, 1.0, 2.0, 0.4, 1.3, 2.2, 0.6]
        bs = [0.2, 0.5, -0.4, 0.3, 0.6, -0.2, 0.3, 0.1]
        y0, sc = 0.45, 0.85
        xs = [-5.2 + k * 0.56 for k in range(8)]

        def bars(vals, col):
            g = VGroup()
            for x, v in zip(xs, vals):
                hgt = max(abs(v) * sc, 0.02)
                g.add(Rectangle(width=0.34, height=hgt, stroke_width=0).set_fill(col, 0.85)
                      .move_to([x, y0 + np.sign(v) * hgt / 2, 0]))
            return g

        base = Line([xs[0] - 0.4, y0, 0], [xs[-1] + 0.4, y0, 0], color=INK, stroke_width=2)
        b = bars(zs, C_JEPA)
        stage = MathTex("z", font_size=40, color=C_JEPA).move_to([cx, 2.4, 0])
        zl = txt("one token's features: 8 of the predictor's 384 channels", 17, SOFT).move_to([cx, 1.98, 0])
        gl = VGroup(*[txt(f"×{g:g}", 17, C_TJ).move_to([x, -1.1, 0]) for x, g in zip(xs, gs)])
        bl = VGroup(*[txt(f"{v:+g}".replace("-", "−"), 17, C_TJ).move_to([x, -1.55, 0]) for x, v in zip(xs, bs)])
        gsym = MathTex(r"\gamma_\ell", font_size=34, color=C_TJ).next_to(gl, LEFT, buff=0.3)
        bsym = MathTex(r"\beta_\ell", font_size=34, color=C_TJ).next_to(bl, LEFT, buff=0.3).align_to(gsym, LEFT)
        self.say("How does the guidance enter the predictor? Through FiLM, feature-wise linear modulation.", wait=0,
                 anims=[Write(eq), FadeIn(n6)])
        self.play(Create(base), LaggedStart(*[GrowFromEdge(r, DOWN if v > 0 else UP) for r, v in zip(b, zs)],
                                             lag_ratio=0.1), FadeIn(stage), FadeIn(zl), run_time=1.2)

        gz = [g * z for g, z in zip(gs, zs)]
        gzb = [v + c for v, c in zip(gz, bs)]
        st2 = MathTex(r"\gamma_\ell \odot z", font_size=40, color=C_TJ).move_to(stage)
        st3 = MathTex(r"\gamma_\ell \odot z + \beta_\ell", font_size=40, color=C_TJ).move_to(stage)
        self.say("For each predictor block, the guidance produces a scale gamma and a shift beta. Every feature channel "
                 "is multiplied, then shifted.", wait=0, anims=[FadeIn(gl), FadeIn(gsym)])
        self.play(Transform(b, bars(gz, C_TJ)), Transform(stage, st2), run_time=1.2)
        self.play(FadeIn(bl), FadeIn(bsym), run_time=0.6)
        self.play(Transform(b, bars(gzb, C_TJ)), Transform(stage, st3), run_time=1.2)

        ys = [-1.45 + k * 0.3 for k in range(12)]
        blocks = VGroup(*[Rectangle(width=1.7, height=0.22, stroke_width=1.5, color=C_JEPA).set_fill(C_JEPA, 0.18)
                          .move_to([2.6, y, 0]) for y in ys])
        t0 = MathTex("T_0", font_size=26, color=C_JEPA).next_to(blocks[0], LEFT, buff=0.15)
        t11 = MathTex("T_{11}", font_size=26, color=C_JEPA).next_to(blocks[-1], LEFT, buff=0.15)
        adps = VGroup(*[Square(0.18, stroke_width=1.5, color=C_TJ).set_fill(C_TJ, 0.35).move_to([4.35, y, 0])
                        for y in ys])
        arr = VGroup(*[arrow([4.22, y, 0], [3.48, y, 0], C_TJ, sw=1.8, buff=0.02, tip=0.1) for y in ys])
        phi_b = rbox(1.3, 0.8, C_TJ, fill_op=0.1, r=0.12).move_to([6.1, 0.2, 0])
        phi = MathTex(r"\phi(v_u)", font_size=34, color=C_TJ).move_to(phi_b)
        fan = VGroup(*[Line(phi_b.get_left(), [4.46, y, 0], color=C_TJ, stroke_width=1.2).set_stroke(opacity=0.7)
                       for y in ys])
        pl = txt("V-JEPA predictor, 12 blocks", 18, C_JEPA).next_to(blocks, DOWN, buff=0.15)
        al = Tex(r"$(\gamma_\ell, \beta_\ell)$ per block", font_size=26, color=C_TJ).move_to([4.75, 2.3, 0])
        self.say("Each of the 12 predictor blocks gets its own gamma and beta, computed for this particular video.",
                 wait=0, anims=[LaggedStart(*[FadeIn(r) for r in blocks], lag_ratio=0.05), FadeIn(t0), FadeIn(t11),
                                FadeIn(pl)])
        self.play(FadeIn(phi_b), FadeIn(phi), Create(fan), FadeIn(adps), run_time=1.0)
        self.play(LaggedStart(*[GrowArrow(a) for a in arr], lag_ratio=0.08), FadeIn(al), run_time=1.2)

        up = arrow(blocks[-1].get_top(), blocks[-1].get_top() + UP * 0.6, C_JEPA, sw=3, buff=0.04)
        upl = txt("out: ordinary V-JEPA latents", 18, C_JEPA, weight=BOLD).next_to(up, UP, buff=0.08)
        self.say("The thinker adds no tokens to the predictor's sequence. It only turns knobs, so the output is still "
                 "an ordinary V-JEPA latent.", wait=0, anims=[GrowArrow(up), FadeIn(upl)])
        self.play(Indicate(adps, color=C_TJ, scale_factor=1.15), run_time=1.0)
        self.hold()

        # Table 10: three conditioning operators.
        left = VGroup(base, b, stage, zl, gl, bl, gsym, bsym)
        tbl_t = txt("other ways to inject guidance (Table 10)", 22, INK)
        hdr = VGroup(txt("operator", 19, SOFT), txt("EgoDex ADE ↓", 19, SOFT))
        rws = [("FiLM", "0.0706", C_TJ), ("cross-attention", "0.0707", SOFT), ("AdaLN", "0.0708", SOFT)]
        tb = VGroup()
        for i, (nm, v, c) in enumerate(rws):
            tb.add(VGroup(txt(nm, 22, c, weight=BOLD if c == C_TJ else NORMAL), txt(v, 22, c)))
        col1, col2 = -5.4, -1.9
        tbl_t.move_to([cx, 1.6, 0])
        hdr[0].move_to([col1, 0.95, 0], aligned_edge=LEFT)
        hdr[1].move_to([col2, 0.95, 0], aligned_edge=RIGHT)
        for i, r in enumerate(tb):
            r[0].move_to([col1, 0.35 - i * 0.55, 0], aligned_edge=LEFT)
            r[1].move_to([col2, 0.35 - i * 0.55, 0], aligned_edge=RIGHT)
        rule = Line([col1, 0.68, 0], [col2, 0.68, 0], color=FAINT, stroke_width=2)
        nt = tag("all within 0.0002 of each other").move_to([cx, -1.45, 0])
        self.say("The appendix compares FiLM with cross-attention and adaptive layer norm. They score within 0.0002 of "
                 "each other; FiLM is the lighter, more direct choice.", wait=0,
                 anims=[FadeOut(left), FadeIn(tbl_t), FadeIn(hdr), Create(rule)])
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * UP) for r in tb], lag_ratio=0.3), run_time=1.2)
        self.play(FadeIn(nt), run_time=0.5)
        self.clear_all()


# --------------------------------------------------------------------------
# T08: results
# --------------------------------------------------------------------------
def vchart(x0, y0, vals, colors, vmax, ticks, tick_fmt, val_fmt, H=3.3, bw=1.0, gap=0.42, size=19):
    width = len(vals) * (bw + gap) + gap
    axis = VGroup(Line([x0, y0, 0], [x0 + width, y0, 0], color=INK, stroke_width=2),
                  Line([x0, y0, 0], [x0, y0 + H + 0.1, 0], color=INK, stroke_width=2))
    tk = VGroup()
    for t in ticks:
        y = y0 + t / vmax * H
        tk.add(VGroup(Line([x0 - 0.07, y, 0], [x0, y, 0], color=INK, stroke_width=2),
                      txt(tick_fmt(t), 16, SOFT).next_to([x0 - 0.07, y, 0], LEFT, buff=0.08)))
    bars, vl = VGroup(), VGroup()
    for i, (v, c) in enumerate(zip(vals, colors)):
        x = x0 + gap + bw / 2 + i * (bw + gap)
        hgt = max(v / vmax * H, 0.02)
        bar = Rectangle(width=bw, height=hgt, stroke_width=0).set_fill(c, 0.85).move_to([x, y0 + hgt / 2, 0])
        bars.add(bar)
        vl.add(txt(val_fmt(v), size, c).next_to(bar, UP, buff=0.08))
    return axis, tk, bars, vl


class T08_Results(Explainer):
    TITLE = "Results"

    def construct(self):
        cols = [C_VLM, C_JEPA, C_TJ]
        names = ["VLM only", "V-JEPA", "ThinkJEPA"]
        y0 = -1.45
        ade_fmt = lambda v: f"{v:.3f}"  # noqa: E731
        acc_fmt = lambda v: f"{v * 100:.1f}%"  # noqa: E731
        A = dict(x0=-5.6, y0=y0)
        B = dict(x0=1.3, y0=y0)
        ax1, tk1, b1, v1 = vchart(A["x0"], y0, [0.142, 0.071, 0.061], cols, 0.15, [0, 0.05, 0.10, 0.15],
                                  lambda t: f"{t:.2f}", ade_fmt)
        ax2, tk2, b2, v2 = vchart(B["x0"], y0, [0.084, 0.471, 0.596], cols, 0.7, [0, 0.2, 0.4, 0.6],
                                  lambda t: f"{t * 100:.0f}%", acc_fmt)
        xl1 = VGroup(*[txt(n, 19, c).next_to(b, DOWN, buff=0.12).set_y(y0 - 0.3) for n, c, b in zip(names, cols, b1)])
        xl2 = VGroup(*[txt(n, 19, c).next_to(b, DOWN, buff=0.12).set_y(y0 - 0.3) for n, c, b in zip(names, cols, b2)])
        t1 = txt("average joint error, metres (ADE) ↓", 22).move_to([ax1[0].get_center()[0], 2.35, 0])
        t2 = txt("joints within 5 cm of the truth (Acc) ↑", 22).move_to([ax2[0].get_center()[0], 2.35, 0])
        ds = txt("EgoDex (Table 1)", 30, INK, weight=BOLD).move_to([0, 3.3, 0])
        self.say("On EgoDex, egocentric hand manipulation, ThinkJEPA's joints are off by 6.1 centimeters on average: "
                 "7.1 for V-JEPA, 14.2 for the VLM.", wait=0,
                 anims=[FadeIn(ds), Create(ax1), FadeIn(tk1), FadeIn(t1), FadeIn(xl1)])
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in b1], lag_ratio=0.3), run_time=1.4)
        self.play(LaggedStart(*[FadeIn(v) for v in v1], lag_ratio=0.3), run_time=0.8)
        self.say("The share of joints within 5 centimeters of the truth rises from 47 percent to 60.", wait=0,
                 anims=[Create(ax2), FadeIn(tk2), FadeIn(t2), FadeIn(xl2)])
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in b2], lag_ratio=0.3), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(v) for v in v2], lag_ratio=0.3), run_time=0.6)

        ax1n, tk1n, b1n, v1n = vchart(A["x0"], y0, [0.661, 0.659, 0.622], cols, 0.75, [0, 0.25, 0.5, 0.75],
                                      lambda t: f"{t:.2f}", ade_fmt)
        ax2n, tk2n, b2n, v2n = vchart(B["x0"], y0, [0.038, 0.074, 0.171], cols, 0.7, [0, 0.2, 0.4, 0.6],
                                      lambda t: f"{t * 100:.0f}%", acc_fmt)
        ds2 = txt("EgoExo4D (Table 1)", 30, INK, weight=BOLD).move_to(ds)
        resc = tag("axis rescaled ×5").next_to(t1, DOWN, buff=0.12)
        self.say("EgoExo4D is much harder, with errors near 60 centimeters for every model, yet the share within 5 "
                 "centimeters rises from 7 to 17 percent.", wait=0,
                 anims=[Transform(ds, ds2), Transform(tk1, tk1n), FadeIn(resc)])
        self.play(FadeOut(v1), FadeOut(v2), run_time=0.3)
        self.play(Transform(b1, b1n), Transform(b2, b2n), run_time=1.3)
        self.play(FadeIn(v1n), FadeIn(v2n), run_time=0.4)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Table 2: against the EgoDex benchmark's own trajectory predictors.
        ttl = txt("EgoDex, against the benchmark's trajectory predictors (Table 2): ADE ↓", 24).move_to([0, 3.35, 0])
        rows = [("ThinkJEPA", 0.0610, C_TJ), ("V-JEPA predictor", 0.0710, C_JEPA),
                ("decoder-only + BC", 0.0767, C_BASE), ("encoder-decoder + BC", 0.0774, C_BASE),
                ("decoder-only + DDPM", 0.1148, C_BASE), ("encoder-decoder + DDPM", 0.1272, C_BASE),
                ("Qwen3-VL Thinking (VLM only)", 0.1420, C_VLM), ("decoder-only + FM", 0.1527, C_BASE),
                ("encoder-decoder + FM", 0.1736, C_BASE)]
        labs, bars, vals = hbar_rows(rows, -0.95, -0.8, 6.0 / 0.1736, 2.55, 0.44, fmt="{:.4f}")
        foot = tag("BC: behavior cloning · DDPM: diffusion · FM: flow matching").move_to([0, -1.55, 0])
        self.say("ThinkJEPA also beats the six trajectory predictors from the EgoDex benchmark. The best of them, "
                 "behavior cloning, scores 0.077.", wait=0, anims=[FadeIn(ttl), FadeIn(foot)])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(labs[i]), GrowFromEdge(bars[i], LEFT), FadeIn(vals[i]))
                                for i in range(len(rows) - 1, -1, -1)], lag_ratio=0.2), run_time=2.6)
        self.play(Circumscribe(VGroup(labs[2], bars[2], vals[2]), color=SOFT, buff=0.06), run_time=1.0)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # BAIR and Physion: smaller gains.
        bt = VGroup(txt("BAIR robot pushing (Table 3)", 24, INK, weight=BOLD),
                    txt("latent distance after a 3-block rollout ↓", 19, SOFT)).arrange(DOWN, buff=0.1)
        bt.move_to([-3.45, 2.75, 0])
        brows = [("persistence", 86.385, C_BASE), ("DINO-WM", 71.720, C_BASE),
                 ("V-JEPA predictor", 68.711, C_JEPA), ("ThinkJEPA", 67.049, C_TJ)]
        blab, bbar, bval = hbar_rows(brows, -4.25, -4.1, 3.0 / 90, 1.55, 0.62, size=19, fmt="{:.1f}")
        pt_ = VGroup(txt("Physion (Table 4)", 24, INK, weight=BOLD),
                     txt("will the objects touch? accuracy ↑", 19, SOFT)).arrange(DOWN, buff=0.1)
        pt_.move_to([3.6, 2.75, 0])
        prows = [("DINO-WM", 0.648, C_BASE), ("V-JEPA, observed only", 0.738, C_BASE),
                 ("V-JEPA predictor", 0.741, C_JEPA), ("ThinkJEPA", 0.754, C_TJ)]
        plab, pbar, pval = hbar_rows(prows, 2.75, 2.9, 3.0, 1.55, 0.62, size=19, fmt="{:.1%}")
        note = tag("bars start at zero; no error bars are reported").move_to([0, -1.45, 0])
        self.say("On BAIR robot pushing, rolled out in frozen V-JEPA space, feature distance falls from 68.7 to 67.0, "
                 "and DINO-WM does worse.", wait=0, anims=[FadeIn(bt), FadeIn(note)])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(blab[i]), GrowFromEdge(bbar[i], LEFT), FadeIn(bval[i]))
                                for i in range(4)], lag_ratio=0.25), run_time=1.8)
        self.say("On Physion, predicting whether objects will touch, accuracy rises from 74.1 to 75.4 percent. "
                 "Consistent gains, but small ones.", wait=0, anims=[FadeIn(pt_)])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(plab[i]), GrowFromEdge(pbar[i], LEFT), FadeIn(pval[i]))
                                for i in range(4)], lag_ratio=0.25), run_time=1.8)
        self.clear_all()


# --------------------------------------------------------------------------
# T09: rollout
# --------------------------------------------------------------------------
class T09_Rollout(Explainer):
    TITLE = "Rolling out further"

    def construct(self):
        y = 1.75
        bx = [-5.4, -1.8, 1.8, 5.4]
        blocks = VGroup(grid(2, 3, 0.17, 0.04, C_JEPA, 0.85).move_to([bx[0], y, 0]),
                        *[dashed_grid(2, 3, 0.17, 0.04, C_JEPA).move_to([x, y, 0]) for x in bx[1:]])
        gs = VGroup(*[VGroup(Circle(0.32, color=C_JEPA, stroke_width=2.5).set_fill(C_JEPA, 0.1),
                             MathTex("g", font_size=34, color=C_JEPA)).move_to([(bx[i] + bx[i + 1]) / 2, y, 0])
                      for i in range(3)])
        for g in gs:
            g[1].move_to(g[0]).shift(UP * 0.04)
        ars = VGroup()
        for i in range(3):
            ars.add(arrow(blocks[i].get_right(), gs[i].get_left(), C_JEPA, sw=2.5, buff=0.1, tip=0.14))
            ars.add(arrow(gs[i].get_right(), blocks[i + 1].get_left(), C_JEPA, sw=2.5, buff=0.1, tip=0.14))
        labs = VGroup(MathTex(r"F^{\,\mathrm{past}}_0", font_size=30, color=C_JEPA),
                      MathTex(r"\hat F_0 \to F^{\,\mathrm{past}}_1", font_size=30, color=C_JEPA),
                      MathTex(r"\hat F_1 \to F^{\,\mathrm{past}}_2", font_size=30, color=C_JEPA),
                      MathTex(r"\hat F_2", font_size=30, color=C_JEPA))
        for lb, bk in zip(labs, blocks):
            lb.next_to(bk, DOWN, buff=0.28)
        halos = VGroup(*[Circle(radius=r, stroke_width=0).set_fill(C_BAD, 0.13).move_to(blocks[i + 1])
                         for i, r in enumerate((0.5, 0.68, 0.86))])
        e3 = MathTex(r"\hat F^{\,\mathrm{fut}}_k = g\big(F^{\,\mathrm{past}}_k\big)", font_size=40, color=INK)
        e4 = MathTex(r"F^{\,\mathrm{past}}_{k+1} \leftarrow \hat F^{\,\mathrm{fut}}_k", font_size=40, color=INK)
        e3.move_to([-2.6, -0.35, 0])
        e4.move_to([2.6, -0.35, 0])
        n3 = MathTex("(3)", font_size=28, color=SOFT).next_to(e3, LEFT, buff=0.35)
        n4 = MathTex("(4)", font_size=28, color=SOFT).next_to(e4, RIGHT, buff=0.35)
        self.say("To forecast beyond one window, the predictor feeds on its own output: predicted latents become the "
                 "next step's past.", wait=0, anims=[FadeIn(blocks[0]), FadeIn(labs[0]), FadeIn(e3), FadeIn(n3)])
        for i in range(3):
            self.play(GrowArrow(ars[2 * i]), FadeIn(gs[i]), run_time=0.45)
            self.play(GrowArrow(ars[2 * i + 1]), FadeIn(blocks[i + 1]), FadeIn(labs[i + 1]), run_time=0.55)
        self.play(FadeIn(e4), FadeIn(n4), run_time=0.6)

        th = rbox(5.2, 0.55, C_VLM, fill_op=0.08, r=0.12, sw=2).move_to([0, 3.4, 0])
        tht = txt("thinker guidance (from observed frames only)", 19, C_VLM).move_to(th)
        guide = VGroup(*[arrow([np.clip(g.get_x(), -2.4, 2.4), th.get_bottom()[1], 0], g.get_top(), C_TJ, sw=2.5,
                               buff=0.05, tip=0.13) for g in gs])
        el = txt("error compounds", 19, C_BAD).next_to(halos[-1], UP, buff=0.05)
        self.say("Each step adds error to error, which is exactly where long-range guidance is supposed to help.",
                 wait=0, anims=[LaggedStart(*[FadeIn(h, scale=0.5) for h in halos], lag_ratio=0.4), FadeIn(el)])
        self.play(FadeIn(th), FadeIn(tht), LaggedStart(*[GrowArrow(a) for a in guide], lag_ratio=0.2), run_time=1.2)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Table 7: error against horizon.
        ox, oy, W, Hh, vmax = -5.0, -1.65, 6.3, 3.55, 0.16
        Hs = [4, 8, 16, 32]

        def pt(i, v):
            return np.array([ox + 0.6 + i * (W - 1.2) / 3, oy + v / vmax * Hh, 0])

        ax = VGroup(Line([ox, oy, 0], [ox + W, oy, 0], color=INK, stroke_width=2),
                    Line([ox, oy, 0], [ox, oy + Hh + 0.1, 0], color=INK, stroke_width=2))
        grid_ = VGroup()
        for v in (0.04, 0.08, 0.12, 0.16):
            grid_.add(Line([ox, pt(0, v)[1], 0], [ox + W, pt(0, v)[1], 0], color=FAINT, stroke_width=1))
        ytk = VGroup(*[txt(f"{v:.2f}", 16, SOFT).next_to([ox, pt(0, v)[1], 0], LEFT, buff=0.1)
                       for v in (0, 0.04, 0.08, 0.12, 0.16)])
        xtk = VGroup(*[txt(str(h), 18, SOFT).move_to(pt(i, 0) + DOWN * 0.3) for i, h in enumerate(Hs)])
        xlab = txt("rollout horizon H (steps, 4 per window)", 19, SOFT).next_to(xtk, DOWN, buff=0.12)
        ylab = txt("ADE@H", 19, SOFT).rotate(PI / 2).move_to([ox - 0.95, oy + Hh / 2, 0])
        ttl = txt("EgoDex recursive rollout (Table 7): error at horizon H ↓", 24).move_to([0, 3.3, 0])
        series = {"V-JEPA predictor": ([0.121, 0.126, 0.134, 0.142], C_JEPA, "o"),
                  "ThinkJEPA": ([0.071, 0.078, 0.092, 0.111], C_TJ, "s")}
        curves = {}
        for k, (vals, c, mk) in series.items():
            ps = [pt(i, v) for i, v in enumerate(vals)]
            line = VMobject(color=c, stroke_width=3.5).set_points_as_corners(ps)
            ms = VGroup(*[marker(mk, c, 0.18).move_to(p) for p in ps])
            curves[k] = VGroup(line, ms)
        v0 = pt(0, 0.140)
        vtop = np.array([v0[0] + 0.25, oy + Hh + 0.45, 0])
        vm = marker("^", C_VLM, 0.2).move_to(v0)
        va = arrow(v0, vtop, C_VLM, sw=3.5, buff=0.08, tip=0.16)
        vlab = VGroup(txt("Qwen3-VL alone: off the chart", 18, C_VLM, weight=BOLD),
                      txt("0.819, 1.375, 1.026 at H = 8, 16, 32", 18, C_VLM)).arrange(DOWN, buff=0.05,
                                                                                    aligned_edge=LEFT)
        vlab.next_to(vtop, RIGHT, buff=0.15).shift(DOWN * 0.15)
        leg = VGroup()
        for k, (vals, c, mk) in series.items():
            leg.add(VGroup(marker(mk, c, 0.18), txt(k, 19, c)).arrange(RIGHT, buff=0.15))
        leg.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.3, 0.9, 0], aligned_edge=LEFT)
        self.say("Rolled out in four-step windows to 32 steps, the VLM alone falls apart: its error jumps from 0.14 "
                 "to above 1.", wait=0, anims=[FadeIn(ttl), Create(ax), FadeIn(grid_), FadeIn(ytk), FadeIn(xtk),
                                               FadeIn(xlab), FadeIn(ylab)])
        self.play(FadeIn(vm, scale=0.5), run_time=0.4)
        self.play(GrowArrow(va), FadeIn(vlab), run_time=0.9)
        gap4 = DoubleArrow(pt(0, 0.071) + RIGHT * 0.3, pt(0, 0.121) + RIGHT * 0.3, buff=0, color=SOFT,
                           stroke_width=2, tip_length=0.1)
        g4 = txt("0.050", 17, SOFT).next_to(gap4, RIGHT, buff=0.08)
        gap32 = DoubleArrow(pt(3, 0.111) + RIGHT * 0.35, pt(3, 0.142) + RIGHT * 0.35, buff=0, color=SOFT,
                            stroke_width=2, tip_length=0.1)
        g32 = txt("0.031", 17, SOFT).next_to(gap32, RIGHT, buff=0.08)
        self.say("ThinkJEPA is best at every horizon, though its lead over V-JEPA shrinks from 0.050 to 0.031 as "
                 "errors accumulate.", wait=0,
                 anims=[Create(curves["V-JEPA predictor"][0]), FadeIn(curves["V-JEPA predictor"][1]), FadeIn(leg[0])])
        self.play(Create(curves["ThinkJEPA"][0]), FadeIn(curves["ThinkJEPA"][1]), FadeIn(leg[1]), run_time=1.0)
        self.play(GrowFromCenter(gap4), FadeIn(g4), GrowFromCenter(gap32), FadeIn(g32), run_time=0.8)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Fig. 2, schematically.
        xs = [-4.5, 0.0, 4.5]
        heads = ["VLM only", "V-JEPA predictor", "ThinkJEPA"]
        hcols = [C_VLM, C_JEPA, C_TJ]
        panels = VGroup()
        for x, hname, hc in zip(xs, heads, hcols):
            pnl = RoundedRectangle(width=4.1, height=3.2, corner_radius=0.12, color=FAINT, stroke_width=2)
            pnl.set_fill("#F1EEE6", 1).move_to([x, 0.5, 0])
            hd = txt(hname, 22, hc, weight=BOLD).next_to(pnl, UP, buff=0.12)
            ref = skeleton(1.45, "#B9B2A6", sw=2.5).move_to([x + 1.0, 0.75, 0])
            panels.add(VGroup(pnl, hd, ref))
        end = np.array([1.05, 1.15, 0])  # near the reference hand's fingertips, relative to the panel centre

        def tdots(points):
            n = len(points)
            return VGroup(*[Dot(p, radius=0.065, color=tcol(i / (n - 1))) for i, p in enumerate(points)])

        rng = np.random.default_rng(7)
        # ThinkJEPA: a smooth path from early to late, ending at the hand.
        Pt = pts((-1.45, -0.7), (-0.6, -0.55), (0.3, 0.2), tuple(end[:2]))
        good = tdots([bez(Pt, u) + np.array([xs[2], 0.5, 0]) for u in np.linspace(0, 1, 14)])
        # V-JEPA: most steps bunched in one spot (collapsed in time), then a short drift.
        bunch = [np.array([-0.85, -0.35, 0]) + 0.12 * rng.normal(size=3) * np.array([1, 1, 0]) for _ in range(9)]
        drift = [np.array([-0.85 + 0.35 * k, -0.35 + 0.25 * k, 0]) for k in range(1, 6)]
        coll = tdots([p + np.array([xs[1], 0.5, 0]) for p in bunch + drift])
        ring_c = Circle(radius=0.48, color=C_GOLD, stroke_width=3.5).move_to([xs[1] - 0.85, 0.15, 0])
        lab_c = txt("collapsed in time", 18, C_GOLD, weight=BOLD).next_to(ring_c, DOWN, buff=0.12)
        # VLM only: a noisy path, plus points where there is no hand at all.
        noisy = [bez(Pt, u) + 0.22 * rng.normal(size=3) * np.array([1, 1, 0]) for u in np.linspace(0, 1, 10)]
        phantom = [np.array([-1.4, 0.95, 0]) + 0.1 * rng.normal(size=3) * np.array([1, 1, 0]) for _ in range(5)]
        vdots = tdots([p + np.array([xs[0], 0.5, 0]) for p in noisy + phantom])
        ring_v = Circle(radius=0.42, color=C_GOLD, stroke_width=3.5).move_to([xs[0] - 1.4, 1.45, 0])
        lab_v = txt("phantom hand", 18, C_GOLD, weight=BOLD).next_to(ring_v, DOWN, buff=0.1)
        cb = VGroup(*[Rectangle(width=0.12, height=0.16, stroke_width=0).set_fill(tcol(i / 29), 1) for i in range(30)])
        cb.arrange(RIGHT, buff=0).move_to([0, -1.6, 0])
        cbl = VGroup(txt("early", 17, T_EARLY).next_to(cb, LEFT, buff=0.15),
                     txt("later", 17, T_LATE).next_to(cb, RIGHT, buff=0.15))
        note = tag("schematic of the paper's Fig. 2 (EgoDex examples), not real outputs").to_corner(UR, buff=0.2)
        self.say("In the paper's qualitative examples, V-JEPA's forecasts often collapse in time, with many steps piled "
                 "in one spot.", wait=0, anims=[FadeIn(panels), FadeIn(cb), FadeIn(cbl), FadeIn(note)])
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in coll], lag_ratio=0.1), run_time=1.4)
        self.play(Create(ring_c), FadeIn(lab_c), run_time=0.7)
        self.say("The VLM-only model even invents a hand that isn't there. ThinkJEPA's points move smoothly from early "
                 "to late.", wait=0, anims=[LaggedStart(*[FadeIn(d, scale=0.5) for d in vdots], lag_ratio=0.1)])
        self.play(Create(ring_v), FadeIn(lab_v), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in good], lag_ratio=0.1), run_time=1.4)
        self.clear_all()


# --------------------------------------------------------------------------
# T10: the fine print
# --------------------------------------------------------------------------
class T10_FinePrint(Explainer):
    TITLE = "Reading the tables closely"

    def construct(self):
        ay, xl, xr, lo, hi = -0.55, -6.2, 5.2, 0.05, 0.15

        def X(v):
            return xl + (v - lo) / (hi - lo) * (xr - xl)

        axis = Line([xl, ay, 0], [xr, ay, 0], color=INK, stroke_width=2)
        ticks = VGroup()
        for v in (0.06, 0.08, 0.10, 0.12, 0.14):
            ticks.add(Line([X(v), ay - 0.07, 0], [X(v), ay + 0.07, 0], color=INK, stroke_width=2))
            ticks.add(txt(f"{v:.2f}", 17, SOFT).move_to([X(v), ay - 0.32, 0]))
        brk = VGroup(Line([5.45, ay - 0.15, 0], [5.6, ay + 0.15, 0], color=INK, stroke_width=2),
                     Line([5.6, ay - 0.15, 0], [5.75, ay + 0.15, 0], color=INK, stroke_width=2),
                     Line([5.75, ay, 0], [6.7, ay, 0], color=INK, stroke_width=2))
        ttl = txt("Every EgoDex variant in the paper, on one axis: average error (ADE) ↓", 24).move_to([0, 3.35, 0])
        spec = ([(0.061, "full")] + [(0.071, "none")] +
                [(v, "app") for v in (0.069, 0.0706, 0.0707, 0.0708, 0.071, 0.071, 0.072, 0.073)] +
                [(0.128, "part")] * 5 + [(0.142, "vlm"), (0.142, "vlm"), (0.143, "vlm")])
        style = {"full": (C_TJ, 1.0), "none": (C_JEPA, 1.0), "app": (C_BASE, 1.0), "part": (C_VLM, 1.0),
                 "vlm": (C_VLM, 0.0)}
        placed = []
        dots = {k: VGroup() for k in style}
        for v, kind in sorted(spec, key=lambda s: s[0]):
            x = X(v)
            lvl = 0
            while any(abs(x - px) < 0.19 and pl == lvl for px, pl in placed):
                lvl += 1
            placed.append((x, lvl))
            col, op = style[kind]
            d = Circle(radius=0.085, color=col, stroke_width=2.5).set_fill(col, op if op else 0)
            if kind == "vlm":
                d.set_fill(BG, 1)
            dots[kind].add(d.move_to([x, ay + 0.24 + lvl * 0.22, 0]))
        pm = Circle(radius=0.085, color=C_VLM, stroke_width=2.5).set_fill(BG, 1).move_to([6.3, ay + 0.24, 0])
        pml = VGroup(txt("prompted VLM", 17, C_VLM), txt("10.855", 17, C_VLM)).arrange(DOWN, buff=0.04,
                                                                                      aligned_edge=RIGHT)
        pml.next_to(pm, UP, buff=0.15).align_to([6.95, 0, 0], RIGHT)

        def lab(lines, col, anchor, dy=0.2):
            g = VGroup(*[txt(s, 18, col, weight=BOLD if i == 0 else NORMAL) for i, s in enumerate(lines)])
            return g.arrange(DOWN, buff=0.04).next_to(anchor, UP, buff=dy)

        l_full = VGroup(txt("full design", 18, C_TJ, weight=BOLD), txt("0.061", 18, C_TJ)).arrange(DOWN, buff=0.04)
        l_full.next_to(dots["full"], LEFT, buff=0.2).shift(UP * 0.2)
        l_mid = lab(["no thinker, and 8 appendix", "variants: 0.069 to 0.073"], C_JEPA,
                    VGroup(dots["none"], dots["app"]))
        l_part = VGroup(txt("partial thinkers", 18, C_VLM, weight=BOLD), txt("(Tables 5, 6): 0.128", 18, C_VLM))
        l_part.arrange(DOWN, buff=0.04, aligned_edge=RIGHT).next_to(dots["part"], LEFT, buff=0.25)
        l_vlm = lab(["VLM features only", "0.142 to 0.143"], C_VLM, dots["vlm"], dy=0.5)
        self.say("Before the recap, let's place every EgoDex variant reported in the paper on one axis of average "
                 "error.", wait=0, anims=[FadeIn(ttl), Create(axis), FadeIn(ticks), FadeIn(brk)])
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for k in ("none", "app", "part", "vlm") for d in dots[k]],
                              lag_ratio=0.05), FadeIn(pm), FadeIn(pml), run_time=1.6)
        self.say("Three clusters appear. Partial thinkers sit near 0.13. Eight controlled appendix variants sit near "
                 "0.07, right beside no thinker.", wait=0, anims=[FadeIn(l_part), FadeIn(l_vlm)])
        self.play(FadeIn(l_mid), run_time=0.8)
        self.say("Only the full design reaches 0.061. The paper blames mismatched partial conditioning; a cliff this "
                 "sharp deserves replication.", wait=0, anims=[FadeIn(dots["full"], scale=0.5), FadeIn(l_full)])
        self.play(Flash(dots["full"][0], color=C_TJ, flash_radius=0.3), run_time=0.8)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Latent quality, the same model in two tables.
        t2 = txt("EgoDex latent forecasting, feature distance (FD) ↓", 24).move_to([0, 3.0, 0])
        cx = [-4.4, -0.2, 2.0, 4.1]
        hdr = VGroup(txt("no thinker", 20, C_JEPA, weight=BOLD).move_to([cx[1], 2.2, 0]),
                     txt("ThinkJEPA", 20, C_TJ, weight=BOLD).move_to([cx[2], 2.2, 0]))
        r1 = VGroup(txt("main results (Table 1)", 22).move_to([cx[0], 1.45, 0]),
                    txt("74.223", 22, C_JEPA).move_to([cx[1], 1.45, 0]), txt("74.032", 22, C_TJ).move_to([cx[2], 1.45, 0]),
                    txt("slightly better", 19, C_GT).move_to([cx[3] + 0.35, 1.45, 0]))
        r2 = VGroup(txt("ablation run (Table 5)", 22).move_to([cx[0], 0.75, 0]),
                    txt("74.223", 22, C_JEPA).move_to([cx[1], 0.75, 0]), txt("74.747", 22, C_TJ).move_to([cx[2], 0.75, 0]),
                    txt("slightly worse", 19, C_BAD).move_to([cx[3] + 0.35, 0.75, 0]))
        rule = Line([-6.2, 1.85, 0], [5.4, 1.85, 0], color=FAINT, stroke_width=2)
        traj = tag("trajectory error is 0.061 in both tables; on EgoExo4D, FD drops from 89.2 to 79.7")
        traj.move_to([0, 0.05, 0])
        self.say("On EgoDex, latent quality is a mixed picture: the main table shows a small improvement from the "
                 "thinker, the ablation table a small loss.", wait=0, anims=[FadeIn(t2), FadeIn(hdr), Create(rule)])
        self.play(FadeIn(r1, shift=0.1 * UP), run_time=0.7)
        self.play(FadeIn(r2, shift=0.1 * UP), run_time=0.7)
        self.play(FadeIn(traj), run_time=0.6)
        card = rbox(10.4, 1.1, C_GOLD, fill_op=0.06).move_to([0, -1.35, 0])
        ct = VGroup(txt("No seeds or error bars are reported.", 22, INK, weight=BOLD),
                    txt("BAIR: 68.7 → 67.0 latent distance.   Physion: 74.1% → 75.4% accuracy.", 19, SOFT))
        ct.arrange(DOWN, buff=0.1).move_to(card)
        self.say("And no seeds or error bars are reported, so differences as small as BAIR's and Physion's deserve some "
                 "caution.", wait=0, anims=[FadeIn(card), FadeIn(ct)])
        self.clear_all()


# --------------------------------------------------------------------------
# T11: recap
# --------------------------------------------------------------------------
class T11_Recap(Explainer):
    TITLE = "Recap"

    def construct(self):
        cor = model_box("VLM thinker", C_VLM, w=4.3, h=1.15, size=26, sub="cortex-like: what is happening, and why",
                        sub_size=18).move_to([-3.6, 2.55, 0])
        cer = model_box("JEPA predictor", C_JEPA, w=4.3, h=1.15, size=26, sub="cerebellum-like: fine-grained motion",
                        sub_size=18).move_to([3.6, 2.55, 0])
        g = arrow(cor.get_right(), cer.get_left(), C_TJ, sw=5, tip=0.24)
        gl = txt("guidance", 20, C_TJ, weight=BOLD).next_to(g, UP, buff=0.1)
        mt = tag("the authors' metaphor (Appendix I)").next_to(VGroup(cor, cer), DOWN, buff=0.15)
        self.say("The paper's own metaphor: a cortex-like VLM for meaning, guiding a cerebellum-like JEPA for fine "
                 "motion.", wait=0, anims=[FadeIn(cor), FadeIn(cer)])
        self.play(GrowArrow(g), FadeIn(gl), FadeIn(mt), run_time=0.9)

        items = [("1", "Use the VLM as a thinker, not as the predictor.", C_TJ),
                 ("2", "Two clocks: a long, sparse view for meaning; a short, dense one for motion.", C_TJ),
                 ("3", "Read the thinker at many depths, not just its last layer.", C_TJ),
                 ("4", "Inject by modulation (FiLM), so the output stays a V-JEPA latent.", C_TJ)]
        rows = VGroup()
        for n, s, c in items:
            badge = VGroup(Circle(0.2, color=c, stroke_width=2.5).set_fill(c, 0.12), txt(n, 20, c, weight=BOLD))
            badge[1].move_to(badge[0])
            rows.add(VGroup(badge, txt(s, 23, INK)).arrange(RIGHT, buff=0.25))
        rows.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0, 0.05, 0])
        self.say("Use the VLM as a thinker, not a predictor. Give it a long sparse view, and the JEPA a short dense "
                 "one.", wait=0, anims=[FadeIn(rows[0], shift=0.1 * RIGHT)])
        self.play(FadeIn(rows[1], shift=0.1 * RIGHT), run_time=0.7)
        self.say("Read the thinker at many depths, not just the last layer, and inject it by modulation so the latent "
                 "interface stays intact.", wait=0, anims=[FadeIn(rows[2], shift=0.1 * RIGHT)])
        self.play(FadeIn(rows[3], shift=0.1 * RIGHT), run_time=0.7)
        nxt = VGroup(txt("Next, per the authors:", 20, SOFT, weight=BOLD),
                     txt("closed-loop planning · broader generalization · longer videos,", 20, SOFT),
                     txt("with efficient caching and adaptive temporal guidance", 20, SOFT)).arrange(DOWN, buff=0.06)
        nxt.move_to([0, -1.85, 0])
        self.say("Next steps named by the authors: closed-loop planning, broader generalization, and longer videos "
                 "with adaptive temporal guidance.", wait=0, anims=[FadeIn(nxt, shift=0.1 * UP)])
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        title = Text("ThinkJEPA", font="CMU Serif", font_size=64, weight=BOLD, t2c={"Think": C_VLM, "JEPA": C_JEPA})
        sub = txt("Empowering Latent World Models with Large Vision–Language Reasoning Models", 24, SOFT)
        links = VGroup(txt("paper   arxiv.org/abs/2603.22281", 24, INK),
                       txt("project   zhanghaichao.xyz/ThinkJEPA", 24, INK),
                       txt("code   github.com/Hai-chao-Zhang/ThinkJEPA", 24, INK)).arrange(DOWN, buff=0.16)
        more = txt("Also in this series: V-JEPA 2, explained · Is a higher frame rate always better?", 20, SOFT)
        card = VGroup(title, sub, links, more).arrange(DOWN, buff=0.4).move_to(UP * 0.55)
        self.say("That's ThinkJEPA. The paper, project page and code are linked below.", wait=0,
                 anims=[FadeIn(card, shift=0.1 * UP)])
        self.wait(1.5)
        self.clear_all()
