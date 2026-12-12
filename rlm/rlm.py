"""A 3Blue1Brown-style explainer of "Recursive Language Models" (Zhang, Kraska & Khattab, 2025-26),
on a light theme.

  R01 Hook: a fixed context window, and context rot (GPT-5 on three tasks, Fig. 1).
  R02 Complexity: how much of the prompt an answer depends on: O(1), O(N), O(N^2).
  R03 Compaction: summarizing a full context forgets exactly what dense tasks need.
  R04 Idea: the prompt becomes a variable in a REPL; the model writes code and calls itself on pieces.
  R05 Loop: Algorithm 1, metadata-only history, K/c root turns, unbounded sub-calls per turn.
  R06 Design: three choices that separate an RLM from a look-alike agent (Algorithm 2).
  R07 Trajectory: a real OOLONG-Pairs run (Appendix E.2): sub-calls label, code pairs, a variable holds the answer.
  R08 Results: Table 1 with GPT-5; median gains; cost.
  R09 Depth: REPL alone vs recursion; recursion depth 0-3.
  R10 Scaling: Fig. 1 again, now with the RLM, out to 1M tokens; cost per query; a cheap 8.3M-token run.
  R11 Reasoning: LongCoT-mini (Table 2): an RLM orchestrating a graph of sub-problems.
  R12 Training: RLM-Qwen3-8B from about 1,000 distilled trajectories (Fig. 3a, Fig. 6), and RL length generalization.
  R13 Limits: speed, cost tails, brittle hand-offs, and the need for a capable coder.
  R14 Recap.

Numbers on screen are from the paper (arXiv:2512.24601v3). Curves read off figures are marked as approximate.
Render with ./render.sh, or one scene with `manim -ql rlm.py R04_Idea`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import (BG, C_BAD, C_BAD_L, C_ENV, C_ENV_L, C_GOOD, C_LM, C_LM_L, C_NEEDLE, C_RLM, C_RLM_L, C_VAR,  # noqa: E402
                   C_VAR_L, CODE_BG, CODE_EDGE, FAINT, INK, MONO, SOFT, Explainer, mono, tag, txt)

# Six OOLONG (trec_coarse) answer types, as colours for the label chips.
CATS = ["#2B6CB0", "#2F855A", "#B7791F", "#C53030", "#6B46C1", "#2C7A7B"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def rbox(w, h, color=INK, fill=None, fill_op=0.08, r=0.14, sw=2.5) -> RoundedRectangle:
    b = RoundedRectangle(width=w, height=h, corner_radius=r, color=color, stroke_width=sw)
    b.set_fill(fill or color, fill_op)
    return b


def lm_box(label="LM", color=C_LM, w=2.2, h=0.85, size=26, sub=None) -> VGroup:
    """A model: a rounded box with a name (and an optional small second line)."""
    b = rbox(w, h, color, fill_op=0.1)
    t = txt(label, size, color, weight=BOLD)
    if sub:
        s = txt(sub, size * 0.62, SOFT)
        VGroup(t, s).arrange(DOWN, buff=0.06).move_to(b)
        g = VGroup(b, t, s)
    else:
        t.move_to(b)
        g = VGroup(b, t)
    if t.width > w - 0.2:
        t.scale_to_fit_width(w - 0.2)
    return g


def chip(label, color=C_VAR, size=20, sub=None) -> VGroup:
    """A REPL variable: its name in mono, optionally a short description after it."""
    t = mono(label, size, color, weight=BOLD)
    parts = [t]
    if sub:
        parts.append(txt(sub, size * 0.95, SOFT))
    row = VGroup(*parts).arrange(RIGHT, buff=0.15)
    b = rbox(row.width + 0.3, max(row.height, 0.3) + 0.22, color, fill_op=0.1, r=0.1, sw=2)
    row.move_to(b)
    return VGroup(b, row)


def code_line(s, size=20, color=INK, t2c=None) -> Text:
    """One line of code. A hidden '|' strut keeps indentation and baselines consistent across lines."""
    t = Text("|" + s, font=MONO, font_size=size, color=color, t2c=t2c or {})
    t[0].set_opacity(0)
    return t


def auto_t2c(line: str, extra=None) -> dict:
    d = {}
    m = re.search(r"#.*$", line)
    if m:
        d[m.group(0)] = SOFT
    code = line[:m.start()] if m else line
    for w, c in (("llm_query", C_RLM), ("sub_RLM", C_RLM), ("rlm_query", C_RLM), ("context", C_VAR),
                 ("FINAL_VAR", C_GOOD)):
        if w in code:
            d[w] = c
    for k, v in (extra or {}).items():
        if k in line:
            d[k] = v
    return d


class CodeBlock(VGroup):
    """A light code panel. self.rows[i] is line i; self.bg the panel."""

    def __init__(self, lines, size=20, width=None, lh=1.42, pad=(0.22, 0.16), extra=None, bg=CODE_BG, edge=CODE_EDGE,
                 color=INK, z=False):
        super().__init__()
        rows = VGroup()
        for s in lines:
            rows.add(code_line(s, size, color, auto_t2c(s, extra)))
        step = rows[0][0].height * lh
        for i, r in enumerate(rows):
            r.shift(np.array([0.0 - r[0].get_left()[0], -i * step - r[0].get_bottom()[1], 0.0]))
        w = width or (rows.width + 2 * pad[0])
        h = rows.height + 2 * pad[1]
        self.bg = RoundedRectangle(width=w, height=h, corner_radius=0.1, stroke_width=1.5, color=edge)
        self.bg.set_fill(bg, 1)
        if z:  # draw the panel below z = -1, so highlight bars can sit between the panel and the text
            self.bg.set_z_index(-2)
        rows.move_to(self.bg).align_to(self.bg, LEFT).shift(RIGHT * pad[0])
        self.rows = rows
        self.add(self.bg, rows)

    def highlight(self, i, j=None, color=C_RLM, op=0.18):
        """A bar behind rows i..j (inclusive). Needs z=True so it sits under the text."""
        j = i if j is None else j
        top = self.rows[i][0].get_top()[1] + 0.04
        bot = self.rows[j][0].get_bottom()[1] - 0.04
        hl = Rectangle(width=self.bg.width - 0.1, height=top - bot, stroke_width=0)
        hl.set_fill(color, op).move_to([self.bg.get_center()[0], (top + bot) / 2, 0])
        return hl.set_z_index(-1)


def out_text(s, size=17, color=SOFT) -> Text:
    return Text(s, font=MONO, font_size=size, color=color)


def doc(n=14, w=2.2, lh=0.16, seed=1, color=FAINT, sw=3.5) -> VGroup:
    """A page of text: grey lines of random length."""
    rng = np.random.default_rng(seed)
    g = VGroup()
    for i in range(n):
        L = w * (0.55 + 0.45 * rng.random()) if i % 6 != 5 else w * 0.35
        g.add(Line([0, -i * lh, 0], [L, -i * lh, 0], color=color, stroke_width=sw))
    return g


def tokens(n, size=0.16, gap=0.05, color=C_LM, op=0.55) -> VGroup:
    g = VGroup(*[Square(size, stroke_width=0).set_fill(color, op) for _ in range(n)])
    g.arrange(RIGHT, buff=gap)
    return g


def arrow(a, b, color=SOFT, sw=3, buff=0.1, tip=0.18) -> Arrow:
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw, tip_length=tip, max_tip_length_to_length_ratio=0.3)


def marker(kind, color, s=0.15) -> VMobject:
    if kind == "o":
        m = Circle(radius=s * 0.55)
    elif kind == "^":
        m = Triangle().scale(s * 0.75)
    else:
        m = Square(s * 0.95)
    return m.set_fill(color, 1).set_stroke(INK, 1.2)


def cross(p, color=C_BAD, s=0.22, sw=6) -> VGroup:
    p = np.asarray(p, dtype=float)
    return VGroup(Line(p + s * (UL), p + s * (DR), color=color, stroke_width=sw),
                  Line(p + s * (UR), p + s * (DL), color=color, stroke_width=sw))


def check(p, color=C_GOOD, s=0.22, sw=6) -> VMobject:
    p = np.asarray(p, dtype=float)
    return VMobject(color=color, stroke_width=sw).set_points_as_corners(
        [p + s * np.array([-1, 0, 0]), p + s * np.array([-0.35, -0.65, 0]), p + s * np.array([1, 0.8, 0])])


# --------------------------------------------------------------------------
# Data from the paper
# --------------------------------------------------------------------------
LENS = ["8K", "16K", "33K", "66K", "131K", "262K", "524K", "1M"]
# Fig. 1, read off the figure (approximate). GPT-5 stops at 262K: longer inputs exceed its window.
GPT5_CURVES = {"S-NIAH": [100] * 6, "OOLONG": [92, 77, 49, 45, 44, 31], "OOLONG-Pairs": [81, 56, 3.4, 0, 0, 0]}
RLM_CURVES = {"S-NIAH": [100] * 8, "OOLONG": [84, 77, 64, 61, 57, 51, 49.5, 46],
              "OOLONG-Pairs": [74, 60, 58, 61, 67, 56, 54, 49.5]}
MARK = {"S-NIAH": "o", "OOLONG": "^", "OOLONG-Pairs": "s"}
WIDTH = {"S-NIAH": 2.5, "OOLONG": 3.5, "OOLONG-Pairs": 5.0}


class LenPlot(VGroup):
    """Score (0-100) against input length on a log2 axis from 8K to 1M tokens."""

    def __init__(self, w=8.0, h=3.6, n=8, size=20, ylabel="score (%)"):
        super().__init__()
        self.n = n
        o = np.array([-w / 2, -h / 2, 0.0])
        self.ax = VGroup(Line(o, o + [w, 0, 0], color=INK, stroke_width=2),
                         Line(o, o + [0, h, 0], color=INK, stroke_width=2))
        grid = VGroup()
        for v in range(0, 101, 20):
            y = self.pt(0, v)[1]
            if v:
                grid.add(Line([o[0], y, 0], [o[0] + w, y, 0], color=FAINT, stroke_width=1))
            grid.add(txt(str(v), size - 2, SOFT).move_to([o[0] - 0.3, y, 0]))
        xl = VGroup()
        for i in range(n):
            col = C_BAD if i >= 6 else SOFT
            xl.add(txt(LENS[i], size - 2, col).move_to(self.pt(i, 0) + DOWN * 0.3))
        xt = txt("input length (tokens, log scale)", size, SOFT).next_to(xl, DOWN, buff=0.15)
        yt = txt(ylabel, size, SOFT).rotate(PI / 2).move_to([o[0] - 0.75, 0, 0])
        self.grid, self.xl, self.xt, self.yt = grid, xl, xt, yt
        self.add(grid, self.ax, xl, xt, yt)

    def pt(self, i, v):
        o = self.ax[0].get_start()
        w = self.ax[0].get_end()[0] - o[0]
        h = self.ax[1].get_end()[1] - o[1]
        return o + np.array([i * w / (self.n - 1), v / 100 * h, 0.0])

    def region(self, i0, i1, color, op=0.12):
        a, b = self.pt(i0, 0), self.pt(i1, 100)
        r = Rectangle(width=b[0] - a[0], height=b[1] - a[1], stroke_width=0).set_fill(color, op)
        return r.move_to((a + b) / 2)

    def curve(self, ys, color, kind, sw=3.5, s=0.15) -> VGroup:
        pts = [self.pt(i, y) for i, y in enumerate(ys)]
        line = VMobject(color=color, stroke_width=sw).set_points_as_corners(pts)
        ms = VGroup(*[marker(kind, color, s).move_to(p) for p in pts])
        return VGroup(line, ms)


# --------------------------------------------------------------------------
# R01: the hook
# --------------------------------------------------------------------------
class R01_Hook(Explainer):
    TITLE = "Context rot"

    def construct(self):
        title = txt("Recursive Language Models", 62)
        sub = txt("Alex L. Zhang, Tim Kraska, Omar Khattab  ·  MIT CSAIL", 28, SOFT)
        ref = txt("arXiv:2512.24601", 24, SOFT)
        VGroup(title, sub, ref).arrange(DOWN, buff=0.32).move_to(UP * 0.5)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(sub, shift=0.1 * UP), FadeIn(ref, shift=0.1 * UP))
        self.wait(1.6)
        self.play(FadeOut(VGroup(title, sub, ref)))

        # A model and its window.
        lm = lm_box("GPT-5", C_LM, w=2.6, h=0.95, size=30).move_to(UP * 2.55)
        win = RoundedRectangle(width=7.2, height=0.62, corner_radius=0.08, color=C_LM, stroke_width=2.5)
        win.move_to(UP * 0.55)
        wl = txt("context window", 24, C_LM).next_to(win, DOWN, buff=0.18).align_to(win, LEFT)
        up = arrow(win.get_top(), lm.get_bottom(), C_LM, buff=0.12)
        self.say("A language model reads its whole prompt at once, through a fixed-size context window.",
                 anims=[FadeIn(lm), Create(win), FadeIn(wl), GrowArrow(up)])

        short = tokens(18, color=C_LM).move_to([-9.5, win.get_y(), 0])
        self.play(short.animate.align_to(win, LEFT).shift(RIGHT * 0.15), run_time=1.2)
        size = txt("≈ 272K tokens for GPT-5", 24, C_LM).next_to(win, DOWN, buff=0.18).align_to(win, RIGHT)
        self.say("GPT-5's window holds about 272 thousand tokens. A longer prompt simply doesn't fit.",
                 anims=[FadeIn(size)])
        long = tokens(44, color=C_LM).move_to([-12, win.get_y(), 0])
        self.play(FadeOut(short), long.animate.align_to(win, LEFT).shift(RIGHT * 0.15), run_time=1.4)
        over = VGroup(*[t for t in long if t.get_x() > win.get_right()[0] - 0.05])
        self.play(*[t.animate.set_fill(C_BAD, 0.75) for t in over],
                  FadeIn(txt("doesn't fit", 24, C_BAD).next_to(over, UP, buff=0.18)), run_time=0.8)
        self.wait(1.6)

        # Context rot: quality falls even inside the window.
        self.play(*[FadeOut(m) for m in self.mobjects if m not in (lm, win, wl, up, size, self.caption)],
                  run_time=0.5)
        q_lab = txt("answer quality", 22, SOFT).move_to([4.3, 2.85, 0])
        q_bg = Rectangle(width=2.6, height=0.22, stroke_width=1.5, color=FAINT).next_to(q_lab, DOWN, buff=0.15)
        q = ValueTracker(1.0)
        q_bar = always_redraw(lambda: Rectangle(width=max(2.6 * q.get_value(), 0.02), height=0.22, stroke_width=0)
                              .set_fill(interpolate_color(ManimColor(C_BAD), ManimColor(C_GOOD), q.get_value()), 0.9)
                              .align_to(q_bg, LEFT).set_y(q_bg.get_y()))
        fill = tokens(34, color=C_LM).align_to(win, LEFT).shift(RIGHT * 0.15).set_y(win.get_y())
        for t in fill:
            t.set_fill(opacity=0)
        self.say("And even inside the window, answers get worse as the prompt grows. This decay is called context rot.",
                 anims=[FadeIn(q_lab), FadeIn(q_bg), FadeIn(q_bar)])
        self.add(fill)
        self.play(LaggedStart(*[t.animate.set_fill(C_LM, 0.55) for t in fill], lag_ratio=0.08),
                  q.animate.set_value(0.25), run_time=3.2, rate_func=linear)
        self.wait(0.5)
        self.clear_all()

        # GPT-5 on three tasks (Fig. 1, left).
        plot = LenPlot(w=9.6, h=4.0).move_to([0.25, 0.5, 0])
        red = plot.region(5.06, 7, C_BAD, 0.10)
        red_t = txt("exceeds the window", 20, C_BAD).move_to(plot.pt(6.0, 88))
        head = txt("GPT-5", 28, C_LM, weight=BOLD).next_to(plot.pt(0, 100), UP, buff=0.3)
        head.align_to(plot.pt(0, 100), LEFT)
        note = tag("redrawn from the paper's Fig. 1; values approximate").to_corner(UR, buff=0.3)
        self.play(FadeIn(plot), FadeIn(head), FadeIn(note))
        self.play(FadeIn(red), FadeIn(red_t))
        curves = {k: plot.curve(v, C_LM, MARK[k], WIDTH[k]) for k, v in GPT5_CURVES.items()}
        labels = {
            "S-NIAH": txt("S-NIAH: find one fact", 21, C_LM).move_to(plot.pt(3.9, 91)),
            "OOLONG": txt("OOLONG", 21, C_LM).next_to(plot.pt(5, 31), RIGHT, buff=0.18).shift(DOWN * 0.05),
            "OOLONG-Pairs": txt("OOLONG-Pairs", 21, C_LM).next_to(plot.pt(5, 0), RIGHT, buff=0.18).shift(UP * 0.2),
        }
        self.say("Here is GPT-5 on three tasks, as the input grows from 8 thousand tokens. Finding a single fact holds "
                 "up perfectly.", anims=[Create(curves["S-NIAH"][0], run_time=1.6),
                                         LaggedStart(*[FadeIn(m) for m in curves["S-NIAH"][1]], run_time=1.6),
                                         FadeIn(labels["S-NIAH"])])
        self.say("But a task that needs every line falls from about 90 to about 30 percent, and one that needs every "
                 "pair of lines collapses to nearly zero by 33 thousand tokens.",
                 anims=[Create(curves["OOLONG"][0], run_time=2.0),
                        LaggedStart(*[FadeIn(m) for m in curves["OOLONG"][1]], run_time=2.0),
                        FadeIn(labels["OOLONG"])], wait=0.6)
        self.play(Create(curves["OOLONG-Pairs"][0]), LaggedStart(*[FadeIn(m) for m in curves["OOLONG-Pairs"][1]]),
                  FadeIn(labels["OOLONG-Pairs"]), run_time=1.8)
        self.wait(2.0)
        q1 = txt("Can a general-purpose model read inputs", 34)
        q2 = txt("orders of magnitude longer than its window?", 34)
        qq = VGroup(q1, q2).arrange(DOWN, buff=0.18).move_to(UP * 0.6)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)
        self.say("The paper asks how a general-purpose model can handle inputs orders of magnitude longer, purely at "
                 "inference time.", anims=[FadeIn(qq, shift=0.1 * UP)])
        self.clear_all()


# --------------------------------------------------------------------------
# R02: work per token
# --------------------------------------------------------------------------
class R02_Complexity(Explainer):
    TITLE = "Not all long prompts are equally hard"

    def lines(self, x, n=10, w=2.6, gap=0.28, top=2.05):
        g = VGroup()
        for i in range(n):
            r = RoundedRectangle(width=w, height=0.12, corner_radius=0.05, stroke_width=0).set_fill(FAINT, 1)
            g.add(r.move_to([x, top - i * gap, 0]))
        return g

    def construct(self):
        xs = [-4.7, 0.0, 4.7]
        names = ["S-NIAH", "OOLONG", "OOLONG-Pairs"]
        whats = ["find one needle", "label every line, then count", "list every qualifying pair"]
        heads = VGroup()
        for x, nm, wt in zip(xs, names, whats):
            m = marker(MARK[nm], C_LM, 0.2)
            t = txt(nm, 30, weight=BOLD)
            hd = VGroup(m, t).arrange(RIGHT, buff=0.15).move_to([x, 3.35, 0])
            sub = txt(wt, 22, SOFT).move_to([x, 2.75, 0])
            heads.add(VGroup(hd, sub))
        self.say("Why do some tasks rot faster than others? Count how much of the prompt each answer depends on.",
                 anims=[LaggedStart(*[FadeIn(h, shift=0.1 * DOWN) for h in heads], lag_ratio=0.3, run_time=1.6)])

        # S-NIAH: one line matters.
        L1 = self.lines(xs[0] - 0.45)
        self.play(LaggedStart(*[FadeIn(r) for r in L1], lag_ratio=0.05), run_time=0.8)
        needle = L1[6]
        n_lab = txt("needle", 20, C_NEEDLE).next_to(needle, RIGHT, buff=0.15)
        o1 = txt("work: constant,  O(1)", 24, C_NEEDLE).move_to([xs[0], -1.6, 0])
        self.say("S-NIAH hides one needle in unrelated text. However long the prompt, only one line matters.",
                 anims=[needle.animate.set_fill(C_NEEDLE, 1).stretch_to_fit_height(0.16), FadeIn(n_lab)])
        self.play(FadeIn(o1, shift=0.1 * UP))

        # OOLONG: every line gets a semantic label, then labels are counted.
        L2 = self.lines(xs[1] - 0.3)
        self.play(LaggedStart(*[FadeIn(r) for r in L2], lag_ratio=0.05), run_time=0.8)
        cats = np.array([0, 3, 1, 1, 5, 2, 0, 1, 4, 3])
        chips = VGroup(*[RoundedRectangle(width=0.34, height=0.16, corner_radius=0.05, stroke_width=0)
                       .set_fill(CATS[c], 0.95).next_to(r, RIGHT, buff=0.12) for r, c in zip(L2, cats)])
        counts = np.bincount(cats, minlength=6)
        hist = VGroup()
        for k in range(6):
            b = Rectangle(width=0.3, height=0.16 * counts[k] + 0.02, stroke_width=0).set_fill(CATS[k], 0.95)
            hist.add(b)
        hist.arrange(RIGHT, buff=0.1, aligned_edge=DOWN).move_to([xs[1], -1.28, 0], aligned_edge=DOWN)
        o2 = txt("work: linear,  O(N)", 24, C_ENV).move_to([xs[1], -1.6, 0])
        self.say("OOLONG asks about label statistics: every line must be classified by its meaning, then the labels "
                 "are counted. The work grows linearly.",
                 anims=[LaggedStart(*[FadeIn(c, shift=0.1 * LEFT) for c in chips], lag_ratio=0.25, run_time=3.0)])
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in hist], lag_ratio=0.15), run_time=1.0)
        self.play(FadeIn(o2, shift=0.1 * UP))

        # OOLONG-Pairs: every pair of users.
        n = 10
        cell = 0.3
        x0, y0 = xs[2] - n * cell / 2 + 0.15, 1.95
        users = VGroup(*[Dot(radius=0.055, color=SOFT).move_to([x0 - 0.25, y0 - (i + 0.5) * cell, 0])
                         for i in range(n)])
        users_top = VGroup(*[Dot(radius=0.055, color=SOFT).move_to([x0 + (j + 0.5) * cell, y0 + 0.25, 0])
                             for j in range(n)])
        qual = [0, 2, 3, 6, 7, 9]
        cells = VGroup()
        lit = []
        for i in range(n):
            for j in range(i + 1, n):
                c = Square(cell * 0.86, stroke_width=0).set_fill(FAINT, 0.7)
                c.move_to([x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, 0])
                cells.add(c)
                if i in qual and j in qual:
                    lit.append(c)
        o3 = txt("work: quadratic,  O(N²)", 24, C_VAR).move_to([xs[2], -1.6, 0])
        self.say("OOLONG-Pairs asks for every pair of users that meets a condition. The work grows with the square of "
                 "the length.", anims=[FadeIn(users), FadeIn(users_top),
                                       LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.01, run_time=1.5)])
        self.play(*[users[i].animate.set_color(C_VAR).scale(1.4) for i in qual],
                  *[users_top[i].animate.set_color(C_VAR).scale(1.4) for i in qual], run_time=0.6)
        self.play(LaggedStart(*[c.animate.set_fill(C_VAR, 0.85) for c in lit], lag_ratio=0.06), run_time=1.6)
        self.play(FadeIn(o3, shift=0.1 * UP))

        # The effective window shrinks as the task gets denser (schematic).
        eff = VGroup()
        for x, L, col in zip(xs, [3.2, 1.6, 0.7], [C_NEEDLE, C_ENV, C_VAR]):
            bar = Rectangle(width=L, height=0.2, stroke_width=0).set_fill(col, 0.85)
            eff.add(bar.move_to([x - 1.6, -2.45, 0], aligned_edge=LEFT))
        eff_t = tag("how long an input each task tolerates (schematic)", 20).move_to([0, -2.08, 0])
        self.say("So a model's effective context window isn't a single number. The denser the task, the sooner it "
                 "breaks.", anims=[LaggedStart(*[GrowFromEdge(b, LEFT) for b in eff], lag_ratio=0.3, run_time=1.5),
                                   FadeIn(eff_t)])
        self.clear_all()


# --------------------------------------------------------------------------
# R03: compaction
# --------------------------------------------------------------------------
class R03_Compaction(Explainer):
    TITLE = "The usual fix: compaction"

    def construct(self):
        win = RoundedRectangle(width=8.0, height=0.8, corner_radius=0.08, color=C_LM, stroke_width=2.5)
        win.move_to([-1.2, 1.6, 0])
        wl = txt("context window", 22, C_LM).next_to(win, UP, buff=0.15).align_to(win, LEFT)
        lm = lm_box("LM", C_LM, w=1.4, h=0.8).next_to(win, RIGHT, buff=0.6)
        ar = arrow(win.get_right(), lm.get_left(), C_LM, buff=0.08)
        self.play(Create(win), FadeIn(wl), FadeIn(lm), GrowArrow(ar))

        rng = np.random.default_rng(7)
        left = win.get_left()[0] + 0.12
        right = win.get_right()[0] - 0.12

        def batch(n):
            cols = [CATS[k] for k in rng.integers(0, 6, n)]
            return VGroup(*[Square(0.2, stroke_width=0).set_fill(c, 0.85) for c in cols]).arrange(RIGHT, buff=0.06)

        summaries = VGroup()
        self.say("The most popular general fix is compaction: when the context fills up, summarize it, and continue.")
        for rnd in range(2):
            start = left + (summaries.width + 0.1 if len(summaries) else 0)
            b = batch(int((right - start) / 0.26))
            b.move_to([-9, win.get_y(), 0])
            self.play(b.animate.move_to([start + b.width / 2, win.get_y(), 0]), run_time=1.3)
            full = txt("full", 22, C_BAD).next_to(win, DOWN, buff=0.15).align_to(win, RIGHT)
            self.play(FadeIn(full), win.animate.set_stroke(C_BAD), run_time=0.4)
            s = RoundedRectangle(width=1.15, height=0.6, corner_radius=0.06, stroke_width=0).set_fill(SOFT, 0.4)
            st = txt("summary", 18, INK).move_to(s)
            sm = VGroup(s, st).move_to([left + len(summaries) * 1.25 + 0.575, win.get_y(), 0])
            keep = VGroup(*[b[i] for i in range(0, len(b), 7)])
            lost = VGroup(*[b[i] for i in range(len(b)) if i % 7])
            self.play(lost.animate.set_opacity(0.0).scale(0.4), keep.animate.move_to(sm).scale(0.3).set_opacity(0),
                      FadeIn(sm), FadeOut(full), win.animate.set_stroke(C_LM), run_time=1.2)
            self.remove(b)
            summaries.add(sm)
        self.say("That assumes early details can safely be forgotten. In dense tasks, those details are the answer.")
        q = VGroup(txt("Which pairs of users both", 22), txt("asked about a location?", 22)).arrange(DOWN, buff=0.08)
        qb = rbox(q.width + 0.4, q.height + 0.3, C_VAR, fill_op=0.06).move_to(q)
        qq = VGroup(qb, q).move_to([4.6, -0.35, 0])
        self.play(FadeIn(qq, shift=0.1 * LEFT))
        miss = txt("?", 44, C_BAD, weight=BOLD).next_to(summaries, DOWN, buff=0.25)
        self.play(FadeIn(miss, scale=1.4), Indicate(summaries, color=C_BAD))

        # The score.
        rows = VGroup()
        for k, lab in enumerate(["GPT-5 alone", "GPT-5 + compaction agent"]):
            y = -0.85 - 0.5 * k
            rows.add(VGroup(txt(lab, 24).move_to([-6.0, y, 0], aligned_edge=LEFT),
                            txt("0.1", 26, C_BAD, weight=BOLD).move_to([-0.4, y, 0], aligned_edge=RIGHT)))
        hd = txt("OOLONG-Pairs, F1 (Table 1)", 22, SOFT).move_to([-6.0, -0.3, 0], aligned_edge=LEFT)
        self.say("On OOLONG-Pairs, a GPT-5 compaction agent scores 0.1 F1, exactly as badly as GPT-5 alone.",
                 anims=[FadeIn(hd), LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in rows], lag_ratio=0.4)])
        self.hold()
        self.play(FadeOut(VGroup(rows, hd, qq, miss)))

        # Retrieval: fetch snippets, but they still land in the window.
        corpus = VGroup(*[doc(6, 0.9, 0.11, seed=s, sw=2.5) for s in range(12)])
        corpus.arrange_in_grid(3, 4, buff=(0.25, 0.3)).move_to([3.9, -0.75, 0])
        cl = txt("external documents", 20, SOFT).next_to(corpus, DOWN, buff=0.15)
        picks = [corpus[1], corpus[6], corpus[10], corpus[3], corpus[8], corpus[4]]
        self.say("Retrieval and coding agents can fetch snippets from outside, but every snippet they read still lands "
                 "in the same window.", anims=[FadeIn(corpus), FadeIn(cl)])
        copies = [p.copy() for p in picks]
        slots = [summaries.get_right()[0] + 0.55 + k * 0.95 for k in range(len(picks))]
        for k in range(0, len(picks), 2):
            self.play(*[copies[j].animate.scale(0.62).move_to([slots[j], win.get_y(), 0]).set_color(C_LM)
                        for j in (k, k + 1)], *[picks[j].animate.set_color(C_LM) for j in (k, k + 1)], run_time=0.9)
        full = txt("full again", 22, C_BAD).next_to(win, DOWN, buff=0.15).align_to(win, RIGHT)
        self.play(win.animate.set_stroke(C_BAD), FadeIn(full), run_time=0.5)
        self.wait(1.0)
        self.clear_all()


# --------------------------------------------------------------------------
# R04: the idea
# --------------------------------------------------------------------------
class R04_Idea(Explainer):
    TITLE = "The prompt becomes a variable"

    def construct(self):
        # The archive, and how a person would handle it.
        book = VGroup(*[doc(16, 1.5, 0.14, seed=s, sw=2.5) for s in range(5)])
        for k, p in enumerate(book):
            pg = rbox(1.9, 2.6, SOFT, fill=BG, fill_op=1, r=0.06, sw=1.5).move_to(p)
            p.add_to_back(pg)
            p.shift(RIGHT * k * 0.18 + DOWN * k * 0.18)
        book.move_to([4.7, 0.9, 0])
        bl = txt("a very long prompt", 22, SOFT).next_to(book, DOWN, buff=0.25)
        self.say("Think about how you'd answer a question about a huge archive. You wouldn't read it in one breath. "
                 "You'd search it, take notes, and hand chapters to helpers.", anims=[FadeIn(book), FadeIn(bl)])

        # The RLM: a model above a REPL.
        frame = rbox(9.3, 6.3, C_RLM, fill_op=0.03, r=0.2, sw=3).move_to([-2.35, 0.6, 0])
        fl_t = txt("RLM", 24, C_RLM, weight=BOLD)
        fl = VGroup(Rectangle(width=fl_t.width + 0.24, height=fl_t.height + 0.12, stroke_width=0).set_fill(BG, 1),
                    fl_t)  # a tab on the frame's top edge
        fl.move_to(frame.get_top()).align_to(frame, LEFT).shift(RIGHT * 0.35)
        lm = lm_box("Language model", C_LM, w=2.9, h=0.75, size=24).move_to([-4.85, 3.12, 0])
        env = rbox(8.9, 4.75, C_ENV, fill_op=0.05, r=0.16, sw=2.5).move_to([-2.35, -0.03, 0])
        el = txt("REPL environment (Python)", 21, C_ENV).next_to(env.get_corner(UL), DR, buff=0.14)
        note = VGroup(tag("illustrative example,"), tag("after the paper's Fig. 2")).arrange(DOWN, buff=0.05,
                                                                                            aligned_edge=RIGHT)
        note.to_corner(UR, buff=0.25)
        self.say("A Recursive Language Model does exactly that. The prompt is never fed to the neural network "
                 "directly. It is loaded into a Python REPL, as a string variable.",
                 anims=[FadeIn(frame), FadeIn(fl), FadeIn(lm), FadeIn(env), FadeIn(el), FadeIn(note)])
        ctx = chip("context", C_VAR, 22, sub="str, 41M chars").move_to([0, 1.62, 0])
        ctx.align_to(env, LEFT).shift(RIGHT * 0.25)
        self.play(book.animate.scale(0.25).move_to(ctx), FadeOut(bl), run_time=1.3)
        self.play(FadeOut(book), FadeIn(ctx), run_time=0.5)

        meta = VGroup(mono("context: str, 41,000,000 chars", 15, SOFT),
                      mono("prefix: 'You are reading an extre…'", 15, SOFT)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        mb = rbox(meta.width + 0.3, meta.height + 0.24, SOFT, fill=BG, fill_op=1, r=0.08, sw=1.5)
        meta_g = VGroup(mb, meta.move_to(mb)).next_to(lm, RIGHT, buff=0.55)
        ma = arrow(meta_g.get_left(), lm.get_right(), SOFT, buff=0.06)
        self.say("The model only sees metadata: the variable's type, its length, and a short prefix.",
                 anims=[FadeIn(meta_g, shift=0.1 * LEFT), GrowArrow(ma)])

        # Cell 1: peek.
        c1 = CodeBlock(['print(context[:100])'], size=17)
        c1.next_to(ctx, DOWN, buff=0.3).align_to(ctx, LEFT)
        o1 = out_text("You are reading an extremely long book. Can you list all…", 15).next_to(c1, DOWN, buff=0.1)
        o1.align_to(c1, LEFT).shift(RIGHT * 0.15)
        self.say("To learn more, it writes code: print a slice, search with a regex, split the text into chapters.",
                 anims=[FadeIn(c1, shift=0.1 * DOWN)])
        self.play(FadeIn(o1, shift=0.05 * DOWN))

        # Cell 2: split, then sub-calls.
        c2 = CodeBlock(['part1, part2 = context.split("Chapter 2")',
                        'pre = llm_query(f"In Chapter 1, find… {part1}")',
                        'post = llm_query(f"Look for the items… {part2}")'], size=17)
        c2.next_to(o1, DOWN, buff=0.22).align_to(c1, LEFT)
        self.play(FadeIn(c2.bg), FadeIn(c2.rows[0]))
        p1 = chip("part1", C_VAR, 18).next_to(ctx, RIGHT, buff=0.2)
        p2 = chip("part2", C_VAR, 18).next_to(p1, RIGHT, buff=0.15)
        self.play(TransformFromCopy(ctx, p1), TransformFromCopy(ctx, p2), run_time=0.9)
        self.say("The REPL also provides a function, llm_query, that calls a language model on any string the code "
                 "builds.", anims=[FadeIn(c2.rows[1]), FadeIn(c2.rows[2])], t2c={"llm_query": C_RLM})

        subs = VGroup()
        for k, (y, lab) in enumerate([(2.6, "“In Chapter 1, find…”"), (0.55, "“Look for the items…”")]):
            s = lm_box("sub-call", C_RLM, w=2.2, h=0.7, size=22).move_to([4.9, y, 0])
            pg = doc(4, 1.3, 0.12, seed=10 + k, sw=2.5, color=C_VAR)
            pgb = rbox(1.6, 0.66, C_VAR, fill=BG, fill_op=1, r=0.06, sw=1.5)
            page = VGroup(pgb, pg.move_to(pgb)).next_to(s, DOWN, buff=0.12)
            ql = txt(lab, 18, SOFT).next_to(page, DOWN, buff=0.08)
            subs.add(VGroup(s, page, ql))
        a1 = arrow(c2.rows[1].get_right() + RIGHT * 0.1, subs[0][0].get_left(), C_RLM, buff=0.12)
        a2 = arrow(c2.rows[2].get_right() + RIGHT * 0.1, subs[1][0].get_left(), C_RLM, buff=0.12)
        self.say("Each sub-call reads a piece small enough for its own window, and its answer comes back as a new "
                 "variable.", anims=[GrowArrow(a1), GrowArrow(a2), FadeIn(subs[0][0]), FadeIn(subs[1][0])])
        self.play(TransformFromCopy(p1, subs[0][1]), TransformFromCopy(p2, subs[1][1]), FadeIn(subs[0][2]),
                  FadeIn(subs[1][2]), run_time=1.1)
        r1 = chip("pre", C_VAR, 18).next_to(p2, RIGHT, buff=0.15)
        r2 = chip("post", C_VAR, 18).next_to(r1, RIGHT, buff=0.15)
        self.play(TransformFromCopy(subs[0][0], r1), TransformFromCopy(subs[1][0], r2), run_time=1.1)

        # Cell 3: return a variable.
        c3 = CodeBlock(['answer = pre + "\\n" + post', 'FINAL_VAR(answer)'], size=17)
        c3.next_to(c2, DOWN, buff=0.22).align_to(c1, LEFT)
        fin = VGroup(txt("Final response", 20, C_GOOD, weight=BOLD),
                     txt("“From chapter 1, Bob was", 19, INK), txt("carrying a flask…”", 19, INK))
        fin.arrange(DOWN, buff=0.06)
        fb = rbox(fin.width + 0.4, fin.height + 0.25, C_GOOD, fill_op=0.08).move_to(fin)
        fin_g = VGroup(fb, fin).move_to([4.9, -1.85, 0])
        fa = arrow(c3.rows[1].get_right() + RIGHT * 0.1, fin_g.get_left(), C_GOOD, buff=0.12)
        self.say("When the answer is ready, the model returns a variable as its final response.",
                 anims=[FadeIn(c3, shift=0.1 * DOWN)], wait=0.4)
        self.play(GrowArrow(fa), FadeIn(fin_g, shift=0.1 * RIGHT))
        self.wait(2.0)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Same interface as an LM.
        def iface(name, color, y):
            b = lm_box(name, color, w=3.2, h=1.1, size=30).move_to([0, y, 0])
            i = arrow([-4.2, y, 0], b.get_left(), SOFT, buff=0.1)
            o = arrow(b.get_right(), [4.2, y, 0], SOFT, buff=0.1)
            si = txt("string in", 22, SOFT).next_to(i, UP, buff=0.1)
            so = txt("string out", 22, SOFT).next_to(o, UP, buff=0.1)
            return VGroup(b, i, o, si, so)

        top = iface("LM", C_LM, 1.6)
        bot = iface("RLM", C_RLM, -0.6)
        self.say("From outside, nothing changed: a string goes in, a string comes out. An RLM is a drop-in replacement "
                 "for a language model.", anims=[FadeIn(top), FadeIn(bot)])
        self.clear_all()


# --------------------------------------------------------------------------
# R05: the loop
# --------------------------------------------------------------------------
class R05_Loop(Explainer):
    TITLE = "The RLM loop"

    def construct(self):
        alg = CodeBlock(["state ← InitREPL(prompt=P)",
                         "state ← AddFunction(state, sub_RLM)",
                         "hist ← [Metadata(state)]",
                         "while True:",
                         "    code ← LLM(hist)",
                         "    (state, stdout) ← REPL(state, code)",
                         "    hist ← hist ∥ code ∥ Metadata(stdout)",
                         "    if state[Final] is set:",
                         "        return state[Final]"], size=19, lh=1.55, z=True,
                        extra={"Final": C_GOOD, "Metadata": C_VAR})
        alg.move_to([-3.45, 0.6, 0])
        head = txt("Algorithm 1 (from the paper)", 22, SOFT).next_to(alg, UP, buff=0.18).align_to(alg, LEFT)

        # The machine on the right: the root's history, the model, the REPL.
        bar = Rectangle(width=0.62, height=4.7, color=C_LM, stroke_width=2.5).move_to([0.75, -0.05, 0])
        bar_t = VGroup(txt("root's", 20, C_LM), txt("window", 20, C_LM)).arrange(DOWN, buff=0.04)
        bar_t.next_to(bar, UP, buff=0.12)
        lm = lm_box("LLM", C_LM, w=2.0, h=0.75, size=26).move_to([3.6, 2.35, 0])
        repl = rbox(2.7, 1.75, C_ENV, fill_op=0.06).move_to([3.6, -0.4, 0])
        rl = txt("REPL", 22, C_ENV, weight=BOLD).next_to(repl.get_corner(UL), DR, buff=0.1)
        ctx = chip("context", C_VAR, 17).move_to(repl.get_center() + np.array([-0.45, 0.05, 0]))
        fn = chip("sub_RLM", C_RLM, 17).next_to(ctx, DOWN, buff=0.1).align_to(ctx, LEFT)
        a_up = arrow([bar.get_right()[0], 2.35, 0], lm.get_left(), C_LM, buff=0.08)
        a_up_t = txt("hist", 18, C_LM).next_to(a_up, UP, buff=0.05)
        a_dn = arrow(lm.get_bottom(), repl.get_top(), C_LM, buff=0.08)
        a_dn_t = txt("code", 18, C_LM).next_to(a_dn, RIGHT, buff=0.08)
        a_back = arrow(repl.get_left(), [bar.get_right()[0], repl.get_y(), 0], C_VAR, buff=0.08)
        a_back_t = txt("metadata", 18, C_VAR).next_to(a_back, UP, buff=0.05)

        hl = alg.highlight(0, 2)
        self.play(FadeIn(alg), FadeIn(head))
        blocks = VGroup()
        level = [bar.get_bottom()[1] + 0.06]

        def block(h, color, op=0.75):
            b = Rectangle(width=0.5, height=h, stroke_width=0).set_fill(color, op)
            b.move_to([bar.get_x(), level[0] + h / 2, 0])
            level[0] += h + 0.04
            blocks.add(b)
            return b

        b0 = block(0.12, C_VAR)
        self.say("Here is the whole algorithm. Start a REPL with the prompt stored inside, and add a function for "
                 "sub-calls.", anims=[FadeIn(hl), FadeIn(repl), FadeIn(rl), FadeIn(ctx), FadeIn(fn),
                                      Create(bar), FadeIn(bar_t), FadeIn(lm)], wait=0.6)
        self.play(FadeIn(b0, shift=0.2 * DOWN), GrowArrow(a_up), FadeIn(a_up_t))

        def iteration(fast=False, show_meta_text=False):
            rt = 0.45 if fast else 0.8
            code_tok = RoundedRectangle(width=0.5, height=0.22, corner_radius=0.04, stroke_width=0)
            code_tok.set_fill(C_LM, 0.8).move_to(lm.get_bottom() + DOWN * 0.2)
            anims = [] if fast else [hl.animate.become(alg.highlight(4))]
            self.play(FadeIn(code_tok), *anims, run_time=rt)
            self.play(code_tok.animate.move_to(repl.get_top() + DOWN * 0.18), run_time=rt)
            anims = [] if fast else [hl.animate.become(alg.highlight(5))]
            self.play(FadeOut(code_tok), Indicate(repl, color=C_ENV, scale_factor=1.04), *anims, run_time=rt)
            out = RoundedRectangle(width=2.5, height=0.42, corner_radius=0.05, stroke_width=0).set_fill(SOFT, 0.25)
            out.next_to(repl, DOWN, buff=0.12)
            out_t = mono("stdout: 41,822 lines…", 15, SOFT).move_to(out)
            self.play(FadeIn(out), FadeIn(out_t), run_time=rt * 0.7)
            anims = [] if fast else [hl.animate.become(alg.highlight(6))]
            meta = Rectangle(width=0.5, height=0.08, stroke_width=0).set_fill(C_VAR, 0.7).move_to(out)
            cb = block(0.16, C_LM)
            mb = block(0.08, C_VAR)
            cb_src = cb.copy().move_to(lm.get_left() + LEFT * 0.4)
            self.play(Transform(VGroup(out, out_t), meta), *anims, run_time=rt)
            self.remove(out, out_t)
            self.add(meta)
            self.play(Transform(meta, mb), Transform(cb_src, cb), run_time=rt)
            self.remove(meta, cb_src)
            self.add(cb, mb)

        self.say("Then loop. The model writes code from its history, and the REPL runs it.", wait=0)
        self.play(GrowArrow(a_dn), FadeIn(a_dn_t), run_time=0.5)
        iteration()
        self.say("Only short metadata about the output, like a prefix and its length, is appended to the history.",
                 anims=[GrowArrow(a_back), FadeIn(a_back_t)], wait=0.3)
        iteration(fast=True)
        iteration(fast=True)

        fin = chip("Final", C_GOOD, 17).next_to(ctx, RIGHT, buff=0.12)
        resp = txt("response", 22, C_GOOD).move_to([3.6, -2.35, 0])
        ra = arrow(repl.get_bottom(), resp.get_top(), C_GOOD, buff=0.1)
        self.say("The loop ends when the code sets a variable called Final, and that value is returned.",
                 anims=[hl.animate.become(alg.highlight(7, 8))], wait=0.3)
        self.play(FadeIn(fin, scale=1.3))
        self.play(GrowArrow(ra), FadeIn(resp))
        self.wait(0.8)

        # K / c: the root's own budget bounds its number of turns.
        kc = VGroup(txt("each turn adds at most  c  tokens", 24),
                    txt("⇒  at most  K / c  root turns", 24, C_LM)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        kcb = rbox(kc.width + 0.4, kc.height + 0.3, C_LM, fill_op=0.05).move_to(kc)
        kc_g = VGroup(kcb, kc).move_to([-3.6, -2.05, 0])
        brace = Brace(VGroup(*blocks[1:3]), RIGHT, buff=0.05, color=C_LM)
        bt = txt("c", 22, C_LM).next_to(brace, RIGHT, buff=0.05)
        self.say("If each turn adds at most c tokens, the root gets about K over c turns before its own window fills.",
                 anims=[FadeOut(resp), FadeOut(ra), FadeIn(kc_g), FadeIn(brace), FadeIn(bt)], wait=0.5)
        self.play(Indicate(bar, color=C_LM, scale_factor=1.03))

        # But a single turn can fan out.
        fan = VGroup()
        for r in range(6):
            for c in range(4):
                b = RoundedRectangle(width=0.3, height=0.2, corner_radius=0.04, stroke_width=1.5, color=C_RLM)
                fan.add(b.set_fill(C_RLM, 0.25).move_to([5.55 + c * 0.4, 1.0 - r * 0.42, 0]))
        lines = VGroup(*[Line(repl.get_right(), b.get_left(), color=C_RLM, stroke_width=1, stroke_opacity=0.5)
                         for b in fan[::4]])
        fan_t = VGroup(txt("sub-calls in", 18, C_RLM), txt("one turn", 18, C_RLM)).arrange(DOWN, buff=0.03)
        fan_t.next_to(fan, UP, buff=0.12)
        self.say("But one turn can launch any number of sub-calls, say one per chunk in a loop. The steps are bounded; "
                 "the work is not.", anims=[FadeOut(brace), FadeOut(bt)], wait=0)
        self.play(LaggedStart(*[GrowFromPoint(b, repl.get_right()) for b in fan], lag_ratio=0.06),
                  Create(lines), FadeIn(fan_t), run_time=2.2)
        self.clear_all()


# --------------------------------------------------------------------------
# R06: three design choices
# --------------------------------------------------------------------------
class R06_Design(Explainer):
    TITLE = "Three design choices"

    def badge(self, n, p, r=0.17):
        c = Circle(radius=r, color=C_BAD, stroke_width=2).set_fill(C_BAD, 1).move_to(p)
        return VGroup(c, txt(str(n), 18, "#FFFFFF", weight=BOLD).move_to(c))

    def construct(self):
        alg = CodeBlock(["actions ← {Finish, Exec, Search, sub_LLM}",
                         "hist ← [Metadata(actions), P]",
                         "while True:",
                         "    (action, val) ← LLM(hist)",
                         "    if action is Finish:",
                         "        return val",
                         "    out ← RUN(action, val)",
                         "    hist ← hist ∥ (action, val, out)",
                         "    if Tok(hist) > K:",
                         "        hist ← Compact(hist)"], size=16, lh=1.6, z=True, extra={"sub_LLM": C_RLM})
        alg.move_to([-4.0, 0.25, 0])
        head = txt("Algorithm 2: a look-alike agent", 22, SOFT).next_to(alg, UP, buff=0.18).align_to(alg, LEFT)
        rows_for = {1: 1, 2: 5, 3: 6}
        badges = {n: self.badge(n, [alg.bg.get_right()[0] - 0.3, alg.rows[i][0].get_y(), 0])
                  for n, i in rows_for.items()}
        self.say("This might sound like any coding agent with a sub-agent tool. The paper argues the difference lies "
                 "in three design choices.", anims=[FadeIn(alg), FadeIn(head)])

        xa, xr = 1.95, 5.35
        ys = {1: 1.75, 2: 0.05, 3: -1.7}
        h1 = txt("look-alike agent", 24, SOFT, weight=BOLD).move_to([xa, 3.05, 0])
        h2 = txt("RLM", 24, C_RLM, weight=BOLD).move_to([xr, 3.05, 0])
        sep = DashedLine([3.65, 2.8, 0], [3.65, -2.55, 0], color=FAINT, stroke_width=1.5)
        self.play(FadeIn(h1), FadeIn(h2), Create(sep))

        names = {1: "prompt", 2: "answer", 3: "recursion"}

        def mark(n):
            i = rows_for[n]
            b = self.badge(n, [-0.55, ys[n] + 0.4, 0])
            lab = txt(names[n], 19, C_BAD).next_to(b, DOWN, buff=0.08)
            return [alg.highlight(i, color=C_BAD, op=0.14), badges[n], VGroup(b, lab)]

        # 1. The prompt.
        w1 = Rectangle(width=2.6, height=0.38, color=C_LM, stroke_width=2).move_to([xa, ys[1] + 0.35, 0])
        toks = tokens(12, 0.17, 0.045, C_LM, 0.6).move_to(w1).align_to(w1, LEFT).shift(RIGHT * 0.06)
        spill = tokens(4, 0.17, 0.045, C_BAD, 0.7).next_to(toks, RIGHT, buff=0.045)
        c1a = txt("P copied into the window,", 19, SOFT).move_to([xa, ys[1] - 0.2, 0])
        c1b = txt("then compacted", 19, SOFT).move_to([xa, ys[1] - 0.5, 0])
        r1 = chip("context", C_VAR, 18).move_to([xr, ys[1] + 0.35, 0])
        r1t = txt("a handle; P stays outside", 19, SOFT).move_to([xr, ys[1] - 0.2, 0])
        m = mark(1)
        self.say("First, where the prompt lives. A typical agent copies it into the model's history, so it inherits "
                 "the window limit and falls back on compaction.", anims=[FadeIn(m[0]), FadeIn(m[1]), FadeIn(m[2])],
                 wait=0)
        self.play(Create(w1), FadeIn(toks, lag_ratio=0.1), run_time=1.0)
        self.play(FadeIn(spill, shift=0.1 * RIGHT), FadeIn(c1a), FadeIn(c1b), run_time=0.8)
        self.play(FadeIn(r1, shift=0.1 * UP), FadeIn(r1t))
        self.wait(0.6)

        # 2. The answer.
        fin = mono("return val", 18, INK).move_to([xa, ys[2] + 0.45, 0])
        rib = tokens(14, 0.14, 0.03, C_LM, 0.6).move_to([xa, ys[2] + 0.05, 0])
        cap = Brace(rib, DOWN, buff=0.05, color=C_BAD)
        cap_t = txt("at most K tokens", 19, C_BAD).next_to(cap, DOWN, buff=0.04)
        r2 = chip("final", C_VAR, 18, sub="8,515 lines").move_to([xr, ys[2] + 0.35, 0])
        r2t = VGroup(txt("built in the REPL,", 19, SOFT).move_to([xr, ys[2] - 0.2, 0]),
                     txt("any length", 19, SOFT).move_to([xr, ys[2] - 0.5, 0]))
        m2 = mark(2)
        self.say("Second, where the answer lives. If it must be spoken through a finish action, it can never be longer "
                 "than the window.", anims=[FadeOut(m[0]), FadeIn(m2[0]), FadeIn(m2[1]), FadeIn(m2[2])], wait=0)
        self.play(FadeIn(fin), FadeIn(rib, lag_ratio=0.1), run_time=0.9)
        self.play(GrowFromCenter(cap), FadeIn(cap_t))
        self.play(FadeIn(r2, shift=0.1 * UP), FadeIn(r2t))
        self.wait(0.6)

        # 3. Recursion.
        few = VGroup(*[lm_box("sub_LLM", C_RLM, w=0.82, h=0.36, size=13) for _ in range(3)])
        few.arrange(RIGHT, buff=0.12).move_to([xa, ys[3] + 0.4, 0])
        c3a = txt("each call is a tool call", 19, SOFT).move_to([xa, ys[3] - 0.12, 0])
        c3b = txt("the model writes out", 19, SOFT).move_to([xa, ys[3] - 0.42, 0])
        loop = CodeBlock(["for c in chunks:", "    llm_query(c)"], size=15).move_to([xr, ys[3] + 0.5, 0])
        grid = VGroup()
        for r in range(4):
            for c in range(12):
                b = RoundedRectangle(width=0.15, height=0.1, corner_radius=0.02, stroke_width=1, color=C_RLM)
                grid.add(b.set_fill(C_RLM, 0.35).move_to([xr - 1.21 + c * 0.22, ys[3] - 0.1 - r * 0.15, 0]))
        r3t = txt("one call per chunk or pair", 19, SOFT).move_to([xr, ys[3] - 0.85, 0])
        m3 = mark(3)
        self.say("Third, and most important, where recursion happens. If sub-calls are tool calls, the model must write "
                 "out each one, so it can only delegate a few.",
                 anims=[FadeOut(m2[0]), FadeIn(m3[0]), FadeIn(m3[1]), FadeIn(m3[2])], wait=0)
        self.play(LaggedStart(*[FadeIn(b, shift=0.1 * DOWN) for b in few], lag_ratio=0.5), run_time=1.5)
        self.play(FadeIn(c3a), FadeIn(c3b))
        self.say("Inside code, a two-line loop can launch one call per chunk, or per pair of chunks: work that grows "
                 "linearly, or even quadratically, with the prompt.", anims=[FadeIn(loop)], wait=0)
        self.play(LaggedStart(*[GrowFromPoint(b, loop.get_right()) for b in grid], lag_ratio=0.03), run_time=2.0)
        self.play(FadeIn(r3t))
        self.clear_all()


# --------------------------------------------------------------------------
# R07: a real trajectory (Appendix E.2)
# --------------------------------------------------------------------------
class R07_Trajectory(Explainer):
    TITLE = "An RLM at work"

    def construct(self):
        q1 = txt("OOLONG-Pairs, query 3  ·  a 32K-token prompt  ·  Qwen3-Coder-480B as the RLM", 20, SOFT)
        q2 = txt("“List all pairs of user IDs where both users have at least one question labelled", 22)
        q3 = txt("description and abstract concept, or abbreviation.”", 22)
        q = VGroup(q1, q2, q3).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        qb = rbox(q.width + 0.4, q.height + 0.25, C_VAR, fill_op=0.05).move_to(q)
        query = VGroup(qb, q).move_to([0, 3.2, 0])
        src = tag("code condensed from the run logged in the paper's Appendix E.2").move_to([0, 2.5, 0])
        src.align_to([6.85, 0, 0], RIGHT)

        env = rbox(5.5, 4.85, C_ENV, fill_op=0.04).move_to([4.05, -0.15, 0])
        envt = txt("REPL variables", 20, C_ENV, weight=BOLD).next_to(env.get_corner(UL), DR, buff=0.12)
        slots = [np.array([1.6, 1.55 - 0.62 * k, 0]) for k in range(6)]

        def var(k, name, sub):
            return chip(name, C_VAR, 17, sub=sub).move_to(slots[k], aligned_edge=LEFT)

        self.say("Here is a real run from the paper's appendix: an OOLONG-Pairs query over a 32-thousand-token prompt, "
                 "with Qwen3-Coder as the RLM.", anims=[FadeIn(query), FadeIn(env), FadeIn(envt), FadeIn(src)])
        v_ctx = var(0, "context", "str, 76,803 chars")
        self.play(FadeIn(v_ctx, shift=0.1 * RIGHT))

        def step(label, lines, out_lines, y=2.15, size=17):
            st = txt(label, 21, C_RLM, weight=BOLD).move_to([-6.85, y, 0], aligned_edge=LEFT)
            cb = CodeBlock(lines, size=size).next_to(st, DOWN, buff=0.12).align_to(st, LEFT)
            outs = VGroup(*[out_text(s, 15) for s in out_lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
            outs.next_to(cb, DOWN, buff=0.12).align_to(cb, LEFT).shift(RIGHT * 0.15)
            return st, cb, outs

        # 1. Probe.
        st, cb, outs = step("1  probe", ['print(len(context))', 'lines = context.split("\\n")', 'print(lines[5])'],
                            ["76803", "Date: Jun 29, 2022 || User: 44436 ||", "Instance: What does IOC stand for ?"])
        self.say("It starts by probing: about 77 thousand characters, one question per line, each tagged with a user "
                 "ID.", anims=[FadeIn(st), FadeIn(cb, shift=0.1 * DOWN)], wait=0.3)
        self.play(FadeIn(outs, shift=0.05 * DOWN))
        v_lines = var(1, "lines", "794 lines")
        self.play(FadeIn(v_lines, shift=0.1 * RIGHT))
        self.wait(0.6)
        prev = VGroup(st, cb, outs)

        # 2. Label with sub-calls.
        st, cb, outs = step("2  label with sub-calls", ['for i in range(0, len(lines), 100):',
                                                         '    batch = lines[i:i + 100]',
                                                         '    labels += llm_query(LABEL_PROMPT + batch)'],
                            ["Processed batch 8/8", "44436: abbreviation"])
        fan = VGroup()
        for k in range(8):
            b = lm_box("sub-call", C_RLM, w=1.3, h=0.42, size=15)
            fan.add(b.move_to([-6.15 + (k % 4) * 1.5, -1.45 - (k // 4) * 0.58, 0]))
        self.say("The labels aren't written down, so meaning is needed. It sends the lines to sub-calls, one hundred at "
                 "a time: eight calls in all.", anims=[FadeOut(prev), FadeIn(st), FadeIn(cb, shift=0.1 * DOWN)],
                 wait=0.2)
        self.play(LaggedStart(*[GrowFromPoint(b, cb.rows[2].get_right()) for b in fan], lag_ratio=0.15),
                  run_time=1.6)
        v_lab = var(2, "labels", "one per question")
        self.play(*[Indicate(b, color=C_RLM, scale_factor=1.05) for b in fan], FadeIn(outs), run_time=0.6)
        ghosts = [b.copy() for b in fan]
        self.play(*[g.animate.move_to(v_lab).scale(0.3).set_opacity(0) for g in ghosts], FadeIn(v_lab), run_time=1.0)
        self.remove(*ghosts)
        self.wait(0.6)
        prev = VGroup(st, cb, fan, outs)

        # 3. Plain Python: group by user and filter.
        st, cb, outs = step("3  group and filter, in plain Python",
                            ['users = group_by_user(lines, labels)',
                             'want = {"description and abstract concept",',
                             '        "abbreviation"}',
                             'target = [u for u, ls in users.items()',
                             '          if ls & want]',
                             'print(len(target))'], ["131"])
        v_t = var(3, "target", "131 users")
        self.say("Back in plain Python, it groups the labels by user, and finds 131 users who match.",
                 anims=[FadeOut(prev), FadeIn(st), FadeIn(cb, shift=0.1 * DOWN)], wait=0.3)
        self.play(FadeIn(outs), FadeIn(v_t, shift=0.1 * RIGHT))
        self.wait(0.6)
        prev = VGroup(st, cb, outs)

        # 4. All pairs, no model needed.
        st, cb, outs = step("4  every pair, no model needed",
                            ['pairs = [(a, b) for i, a in enumerate(target)',
                             '         for b in target[i + 1:]]',
                             'final = "\\n".join(map(str, pairs))',
                             'print(len(pairs))'], ["8515"])
        math = MathTex(r"\tfrac{131 \times 130}{2} = 8{,}515", font_size=40, color=C_VAR)
        v_p = var(4, "pairs", "8,515 pairs")
        v_f = var(5, "final", "8,515 lines")
        self.say("Listing every pair needs no language model at all: 131 times 130 over 2 is 8,515 pairs, built in a "
                 "loop.", anims=[FadeOut(prev), FadeIn(st), FadeIn(cb, shift=0.1 * DOWN)], wait=0.2)
        outs.next_to(cb, DOWN, buff=0.12).align_to(cb, LEFT).shift(RIGHT * 0.15)
        math.next_to(outs, DOWN, buff=0.3).align_to(cb, LEFT).shift(RIGHT * 0.3)
        self.play(FadeIn(outs), Write(math), run_time=1.2)
        self.play(FadeIn(v_p, shift=0.1 * RIGHT))
        self.play(FadeIn(v_f, shift=0.1 * RIGHT))
        prev = VGroup(st, cb, outs, math)

        # The answer is ready in a variable.
        ret = CodeBlock(['FINAL_VAR(final)'], size=20).move_to([-3.9, 0.9, 0])
        roles = VGroup(
            VGroup(Dot(color=C_RLM, radius=0.07), txt("meaning → sub-calls", 22)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(color=C_ENV, radius=0.07), txt("counting and pairing → code", 22)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(color=C_VAR, radius=0.07), txt("the long answer → a variable", 22)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).next_to(ret, DOWN, buff=0.45).align_to(ret, LEFT)
        self.say("The answer, thousands of lines long, sits in a variable, ready to return. Each kind of work went to "
                 "the right tool.", anims=[FadeOut(prev), FadeIn(ret, shift=0.1 * DOWN)], wait=0.2)
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in roles], lag_ratio=0.5), run_time=1.8)
        self.play(Indicate(v_f, color=C_GOOD))
        self.wait(0.5)

        # What actually happened.
        x = cross(ret.get_center(), s=0.3)
        tw = VGroup(txt("In the logged run, the model kept re-checking,", 21, C_BAD),
                    txt("redid the work five more times, then typed", 21, C_BAD),
                    txt("an answer itself, not the variable: wrong.", 21, C_BAD)).arrange(DOWN, buff=0.08,
                                                                                         aligned_edge=LEFT)
        twb = rbox(tw.width + 0.4, tw.height + 0.3, C_BAD, fill=BG, fill_op=1).move_to(tw)
        twg = VGroup(twb, tw).move_to(roles.get_center())
        self.say("One honest footnote: in this run the model then kept re-checking, and finally typed an answer itself "
                 "instead of returning the variable. It was wrong.", anims=[FadeIn(src)], wait=0.2)
        self.play(FadeOut(roles), FadeIn(twg), Create(x), run_time=1.0)
        self.clear_all()


# --------------------------------------------------------------------------
# R08: main results (Table 1, GPT-5)
# --------------------------------------------------------------------------
METHODS = [  # (label, colour)
    ("GPT-5 alone", "#9AA3AD"),
    ("compaction agent", "#8FB3DC"),
    ("CodeAct + sub-calls", "#3F7CC0"),
    ("OpenCode + offloading", "#B4A7D6"),
    ("Claude Code + offloading (Opus 4.1)", "#7B68B5"),
    ("RLM(GPT-5), depth 1", C_RLM),
]
BENCH = [  # (name, length, scores per method; True marks runs that hit the context limit)
    ("CodeQA", "23K–4.2M tokens", [(24.0, True), (58.0, False), (24.0, True), (64.0, False), (62.0, False),
                                   (62.0, False)]),
    ("BrowseComp+ (1K docs)", "6M–11M tokens", [(0.0, True), (70.5, False), (0.0, True), (94.0, False),
                                                (84.0, False), (91.3, False)]),
    ("OOLONG", "131K tokens", [(44.0, False), (46.0, False), (40.0, False), (52.0, False), (48.0, False),
                               (56.0, False)]),
    ("OOLONG-Pairs (F1)", "32K tokens", [(0.1, False), (0.1, False), (28.4, False), (4.8, False), (6.5, False),
                                         (58.0, False)]),
]


class R08_Results(Explainer):
    TITLE = "Results"

    def construct(self):
        base_y, H = -1.45, 3.3
        bw, gap = 0.4, 0.07
        centers = [-4.85, -1.62, 1.62, 4.85]
        legend = VGroup()
        for lab, col in METHODS:
            sw = Square(0.2, stroke_width=0).set_fill(col, 1)
            legend.add(VGroup(sw, txt(lab, 18)).arrange(RIGHT, buff=0.1))
        row1 = VGroup(*legend[:3]).arrange(RIGHT, buff=0.45)
        row2 = VGroup(*legend[3:]).arrange(RIGHT, buff=0.45)
        VGroup(row1, row2).arrange(DOWN, buff=0.14).move_to([0, 3.3, 0])
        axis = Line([-6.6, base_y, 0], [6.6, base_y, 0], color=INK, stroke_width=2)
        heads = VGroup()
        for (name, length, _), cx in zip(BENCH, centers):
            heads.add(VGroup(txt(name, 21, weight=BOLD), txt(length, 18, SOFT)).arrange(DOWN, buff=0.06)
                      .move_to([cx, base_y - 0.45, 0]))
        self.say("Now the results. Four benchmarks, with prompts from 23 thousand to 11 million tokens. GPT-5 is the "
                 "root, and GPT-5-mini answers the sub-calls.", anims=[FadeIn(legend), Create(axis), FadeIn(heads)],
                 wait=0.3)
        bars = [[None] * 6 for _ in BENCH]
        vals = [[None] * 6 for _ in BENCH]
        for g, ((name, length, scores), cx) in enumerate(zip(BENCH, centers)):
            x0 = cx - (6 * bw + 5 * gap) / 2 + bw / 2
            for m, (v, star) in enumerate(scores):
                col = METHODS[m][1]
                b = Rectangle(width=bw, height=max(v / 100 * H, 0.025), stroke_width=0).set_fill(col, 1)
                b.move_to([x0 + m * (bw + gap), base_y, 0], aligned_edge=DOWN)
                s = (f"{v:.0f}" if float(v).is_integer() and v >= 1 else f"{v:.1f}") + ("*" if star else "")
                t = txt(s, 14 if m < 5 else 16, INK if m < 5 else C_RLM, weight=BOLD if m == 5 else NORMAL)
                t.next_to(b, UP, buff=0.05)
                bars[g][m], vals[g][m] = b, t
        for m in range(5):
            self.play(*[GrowFromEdge(bars[g][m], DOWN) for g in range(4)],
                      *[FadeIn(vals[g][m]) for g in range(4)], run_time=0.45)
        star = tag("* hit the context limit on some inputs").move_to([4.9, 2.55, 0])
        self.add(star)
        self.say("Coding agents that offload the prompt to a file do well on code and document search, and the RLM is "
                 "right with them.", anims=[*[GrowFromEdge(bars[g][5], DOWN) for g in range(4)],
                                            *[FadeIn(vals[g][5]) for g in range(4)]], run_time=0.9)
        box = SurroundingRectangle(VGroup(*bars[3], *vals[3]), color=C_RLM, buff=0.12, corner_radius=0.1)
        box2 = SurroundingRectangle(VGroup(*bars[2], *vals[2]), color=C_RLM, buff=0.12, corner_radius=0.1)
        self.say("On the dense tasks it pulls ahead. On OOLONG-Pairs it scores 58 F1, where no baseline tops 29.",
                 anims=[Create(box), Create(box2)])
        self.hold()
        chips_ = VGroup(
            txt("+26%  vs compaction", 24, C_RLM, weight=BOLD),
            txt("+130%  vs CodeAct + sub-calls", 24, C_RLM, weight=BOLD),
            txt("+13%  vs Claude Code", 24, C_RLM, weight=BOLD),
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        cap = txt("median relative gain of RLM(GPT-5) over the four tasks", 20, SOFT)
        card = VGroup(cap, chips_).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        cb = rbox(card.width + 0.5, card.height + 0.4, C_RLM, fill=BG, fill_op=1).move_to(card)
        card_g = VGroup(cb, card).move_to([0, 0.55, 0])
        chart = VGroup(*[b for g in bars for b in g], *[t for g in vals for t in g])
        self.say("Across the four, its median gain is 26% over compaction, 130% over CodeAct with sub-calls, and 13% "
                 "over Claude Code.", anims=[FadeOut(box), FadeOut(box2), chart.animate.set_opacity(0.18),
                                             FadeIn(card_g, scale=0.95)])
        self.hold()

        cost = VGroup(
            txt("BrowseComp+ (6M–11M tokens), average cost per query", 22, SOFT),
            VGroup(txt("RLM(GPT-5)", 24), txt("$0.99", 26, C_RLM, weight=BOLD)).arrange(RIGHT, buff=0.4),
            VGroup(txt("GPT-5-mini reading it all (extrapolated)", 24), txt("$1.50 – $2.75", 26, weight=BOLD))
            .arrange(RIGHT, buff=0.4),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        ccb = rbox(cost.width + 0.5, cost.height + 0.4, SOFT, fill=BG, fill_op=1).move_to(cost)
        cost_g = VGroup(ccb, cost).move_to([0, 0.55, 0])
        self.say("And cost stays comparable. On BrowseComp-Plus, the RLM averages 99 cents a query. Just reading the "
                 "input with GPT-5-mini would cost $1.50 to $2.75.", anims=[FadeOut(card_g), FadeIn(cost_g)])
        self.clear_all()


# --------------------------------------------------------------------------
# R09: the REPL or the recursion? (Table 1, recursion depth)
# --------------------------------------------------------------------------
DEPTH_ROWS = ["GPT-5 alone", "depth 0", "depth 1", "depth 2", "depth 3"]
DEPTH_COLS = ["#9AA3AD", "#F6C9A4", "#EE9A57", C_RLM, "#9C4221"]
DEPTH = [  # GPT-5 rows of Table 1: base, then RLM with max recursion depth 0-3
    ("CodeQA", [(24.0, True), (58.0, False), (62.0, False), (66.0, False), (58.0, False)]),
    ("BrowseComp+", [(0.0, True), (88.0, False), (91.3, False), (92.0, False), (92.0, False)]),
    ("OOLONG", [(44.0, False), (36.0, False), (56.0, False), (56.5, False), (58.0, False)]),
    ("OOLONG-Pairs", [(0.1, False), (43.9, False), (58.0, False), (65.5, False), (76.0, False)]),
]


class R09_Depth(Explainer):
    TITLE = "The REPL, or the recursion?"

    def construct(self):
        legend = VGroup(
            txt("depth 0: a REPL, no sub-calls", 19),
            txt("depth 1: sub-calls are plain LMs", 19),
            txt("depth 2–3: sub-calls are RLMs themselves", 19),
        ).arrange(RIGHT, buff=0.45).move_to([0, 3.35, 0])
        for t, c in zip(legend, DEPTH_COLS[1:4]):
            t.set_color(c if c != DEPTH_COLS[1] else "#C0763A")
        ys = [1.6, 1.05, 0.5, -0.05, -0.6]
        labels = VGroup(*[txt(r, 20).move_to([-5.25, y, 0], aligned_edge=RIGHT) for r, y in zip(DEPTH_ROWS, ys)])
        x0s = [-5.0, -2.05, 0.9, 3.85]
        L = 2.25
        panels = []
        for (name, vals), x0 in zip(DEPTH, x0s):
            head = txt(name, 22, weight=BOLD).move_to([x0 + L / 2, 2.25, 0])
            axis = Line([x0, ys[0] + 0.3, 0], [x0, ys[-1] - 0.3, 0], color=INK, stroke_width=1.5)
            bars, nums = VGroup(), VGroup()
            for k, ((v, star), y) in enumerate(zip(vals, ys)):
                b = Rectangle(width=max(v / 100 * L, 0.02), height=0.36, stroke_width=0).set_fill(DEPTH_COLS[k], 1)
                b.move_to([x0, y, 0], aligned_edge=LEFT)
                s = (f"{v:.0f}" if float(v).is_integer() and v >= 1 else f"{v:.1f}") + ("*" if star else "")
                nums.add(txt(s, 18, INK if k == 0 else "#9C4221").next_to(b, RIGHT, buff=0.08))
                bars.add(b)
            panels.append((head, axis, bars, nums))
        self.say("Which ingredient does the work? The paper varies the maximum recursion depth. Depth zero has a REPL "
                 "but no sub-calls; at depths two and three, the sub-calls are RLMs themselves.",
                 anims=[FadeIn(legend), FadeIn(labels), *[FadeIn(VGroup(p[0], p[1])) for p in panels]], wait=0.4)
        self.play(*[GrowFromEdge(p[2][0], LEFT) for p in panels], *[FadeIn(p[3][0]) for p in panels], run_time=0.8)
        self.play(*[GrowFromEdge(p[2][1], LEFT) for p in panels], *[FadeIn(p[3][1]) for p in panels], run_time=0.8)
        bc = SurroundingRectangle(VGroup(panels[1][2][:2], panels[1][3][:2]), color=C_RLM, buff=0.1,
                                  corner_radius=0.08)
        self.say("The REPL alone does most of the work on search-like tasks: BrowseComp-Plus goes from zero to 88 "
                 "percent.", anims=[Create(bc)])
        self.hold()
        for k in (2, 3, 4):
            self.play(*[GrowFromEdge(p[2][k], LEFT) for p in panels], *[FadeIn(p[3][k]) for p in panels],
                      run_time=0.6)
        dense = SurroundingRectangle(VGroup(*[VGroup(p[2], p[3]) for p in panels[2:]]), color=C_RLM, buff=0.12,
                                     corner_radius=0.08)
        self.say("On dense tasks, recursion matters. OOLONG rises from 36 to 56 with sub-calls, and on OOLONG-Pairs "
                 "each extra level helps, up to 76 F1.", anims=[ReplacementTransform(bc, dense)])
        self.hold()

        q = VGroup(
            txt("With Qwen3-Coder-480B as the root, deeper was not better:", 22),
            txt("OOLONG-Pairs F1 at depth 0, 1, 2, 3:  17.3,  23.1,  19.0,  21.1", 22, SOFT),
            txt("Its code had more syntax errors, and sub-RLMs inherit them (Section 5).", 22, C_BAD),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        qb = rbox(q.width + 0.5, q.height + 0.35, C_BAD, fill=BG, fill_op=1).move_to(q)
        qg = VGroup(qb, q).move_to([0, -1.85, 0])
        self.say("Depth isn't free, though. With Qwen3-Coder, deeper recursion often hurt: its code had more syntax "
                 "errors, and those propagate into the sub-calls.", anims=[FadeOut(dense), FadeIn(qg, shift=0.1 * UP)])
        self.clear_all()


# --------------------------------------------------------------------------
# R10: scaling the input (Fig. 1 right, Fig. 16, Appendix E.1)
# --------------------------------------------------------------------------
class R10_Scaling(Explainer):
    TITLE = "Scaling the input"

    def construct(self):
        plot = LenPlot(w=9.6, h=4.0).move_to([0.25, 0.5, 0])
        note = tag("redrawn from the paper's Fig. 1; values approximate").to_corner(UR, buff=0.3)
        gpt = {k: plot.curve(v, C_LM, MARK[k], WIDTH[k] * 0.8) for k, v in GPT5_CURVES.items()}
        for c in gpt.values():
            c[0].set_stroke(opacity=0.35)
            c[1].set_opacity(0.35)
        rlm = {k: plot.curve(v, C_RLM, MARK[k], WIDTH[k]) for k, v in RLM_CURVES.items()}
        red = plot.region(5.06, 7, C_BAD, 0.06)
        leg = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=C_LM, stroke_width=4).set_opacity(0.4), txt("GPT-5", 22, C_LM)),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=C_RLM, stroke_width=4), txt("RLM(GPT-5), depth 1", 22, C_RLM)),
        )
        for g in leg:
            g.arrange(RIGHT, buff=0.12)
        leg.arrange(RIGHT, buff=0.6).next_to(plot.pt(0, 100), UP, buff=0.3).align_to(plot.pt(0, 100), LEFT)
        self.say("Back to the opening plot, now with GPT-5 wrapped as an RLM at depth one.",
                 anims=[FadeIn(plot), FadeIn(note), FadeIn(red), *[FadeIn(c) for c in gpt.values()], FadeIn(leg)],
                 wait=0.3)
        labs = {k: VGroup(marker(MARK[k], C_RLM, 0.13), txt(k, 21, C_RLM)).arrange(RIGHT, buff=0.1)
                for k in RLM_CURVES}
        labs["S-NIAH"].move_to(plot.pt(2.5, 90))
        labs["OOLONG"].move_to(plot.pt(1.0, 90))
        labs["OOLONG-Pairs"].move_to(plot.pt(4.0, 77))
        part = {k: plot.curve(v[:6], C_RLM, MARK[k], WIDTH[k]) for k, v in RLM_CURVES.items()}
        self.say("Needle search stays perfect. The dense tasks still decline, but far more slowly, and beyond 16 "
                 "thousand tokens the RLM is consistently ahead.",
                 anims=[*[Create(c[0], run_time=2.4) for c in part.values()],
                        *[LaggedStart(*[FadeIn(m) for m in c[1]], run_time=2.4) for c in part.values()],
                        *[FadeIn(t) for t in labs.values()]])
        self.hold()
        green = plot.region(5.06, 7, C_GOOD, 0.10)
        gt = txt("beyond GPT-5's window", 20, C_GOOD).move_to(plot.pt(6.0, 17))
        self.remove(*part.values())
        self.add(*[VGroup(c[0], c[1][:6]) for c in rlm.values()])
        self.say("And past 272 thousand tokens, where GPT-5 can't even take the input, the RLM keeps going, out to a "
                 "million.", anims=[FadeOut(red), FadeIn(green), FadeIn(gt),
                                    *[FadeIn(c[1][6:]) for c in rlm.values()]], wait=0.3)
        for c in rlm.values():  # extend each line past 262K
            ext = VMobject(color=C_RLM, stroke_width=c[0].get_stroke_width()).set_points_as_corners(
                [m.get_center() for m in c[1][5:]])
            self.add(ext)
            self.play(Create(ext), run_time=0.5)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # Cost per query at 1M tokens (Fig. 16).
        rows = [("S-NIAH", 0.30, "o"), ("OOLONG", 1.30, "^"), ("OOLONG-Pairs", 2.40, "s")]
        title = txt("RLM(GPT-5): average cost per query at 1M tokens", 26).move_to([0, 2.7, 0])
        fig = tag("read off the paper's Fig. 16; approximate").next_to(title, DOWN, buff=0.12)
        bars = VGroup()
        for k, (nm, v, mk) in enumerate(rows):
            y = 1.35 - 0.8 * k
            lab = VGroup(marker(mk, C_RLM, 0.18), txt(nm, 24)).arrange(RIGHT, buff=0.15)
            lab.move_to([-2.3, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=v * 2.2, height=0.45, stroke_width=0).set_fill(C_RLM, 0.85)
            b.move_to([-2.0, y, 0], aligned_edge=LEFT)
            t = txt(f"≈ ${v:.2f}", 24, C_RLM, weight=BOLD).next_to(b, RIGHT, buff=0.15)
            bars.add(VGroup(lab, b, t))
        self.say("Cost follows the task's density. At a million tokens, a query costs about 30 cents for needle "
                 "search, but about $2.40 for pairs.", anims=[FadeIn(title), FadeIn(fig)], wait=0)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2]))
                                for r in bars], lag_ratio=0.4), run_time=2.0)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # One cheap 8.3M-token run (Appendix E.1).
        docs = VGroup(*[Rectangle(width=0.16, height=0.2, stroke_width=0).set_fill(FAINT, 1) for _ in range(400)])
        docs.arrange_in_grid(10, 40, buff=(0.06, 0.07)).move_to([-0.6, 1.2, 0])
        dl = txt("1,000 documents, 8.3M tokens (400 drawn)", 20, SOFT).next_to(docs, UP, buff=0.15)
        hd = txt("BrowseComp-Plus, query 74 · RLM(GPT-5)", 24, weight=BOLD).next_to(dl, UP, buff=0.2)
        hits = [docs[k] for k in (6, 57, 133, 250, 318)]
        steps = VGroup(
            VGroup(mono("1", 20, C_RLM, weight=BOLD), txt("regex search for keywords from the question", 22)),
            VGroup(mono("2", 20, C_RLM, weight=BOLD), txt("one sub-call reads the promising document", 22)),
            VGroup(mono("3", 20, C_RLM, weight=BOLD), txt("two more sub-calls double-check the answer", 22)),
        )
        for s in steps:
            s.arrange(RIGHT, buff=0.25)
        steps.arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([-1.4, -1.35, 0])
        total = VGroup(txt("correct answer", 24, C_GOOD), txt("total cost $0.079", 28, C_GOOD, weight=BOLD))
        total.arrange(DOWN, buff=0.1).move_to([5.0, -1.35, 0])
        self.say("And one BrowseComp-Plus query, over 8.3 million tokens, cost under 8 cents: a regex search, one "
                 "sub-call on the promising document, and two more to double-check.",
                 anims=[FadeIn(hd), FadeIn(dl), FadeIn(docs, lag_ratio=0.002)], wait=0)
        sweep = Rectangle(width=0.3, height=docs.height + 0.2, stroke_width=0).set_fill(C_ENV, 0.25)
        sweep.move_to(docs.get_left() + LEFT * 0.2)
        self.play(FadeIn(steps[0]), sweep.animate.move_to(docs.get_right() + RIGHT * 0.2), run_time=1.4)
        self.play(FadeOut(sweep), *[h.animate.set_fill(C_ENV, 1) for h in hits], run_time=0.5)
        sc = lm_box("sub-call", C_RLM, w=1.7, h=0.6, size=20).move_to([5.0, 1.2, 0])
        self.play(FadeIn(steps[1]), docs[6].animate.set_fill(C_RLM, 1).scale(1.6), FadeIn(sc), run_time=0.8)
        self.play(ShowPassingFlash(Line(docs[6].get_center(), sc.get_left(), color=C_RLM, stroke_width=5),
                                   time_width=0.6), run_time=0.8)
        self.play(FadeIn(steps[2]), Indicate(sc, color=C_RLM), run_time=0.8)
        self.play(FadeIn(total, shift=0.1 * UP))
        self.clear_all()


# --------------------------------------------------------------------------
# R11: long reasoning (Table 2, Table 3)
# --------------------------------------------------------------------------
class R11_Reasoning(Explainer):
    TITLE = "Beyond long inputs"

    def construct(self):
        title = txt("LongCoT-mini: long chains of interdependent sub-problems", 26).move_to([0, 3.3, 0])
        sub = txt("math, chemistry, computer science, logic, chess", 21, SOFT).next_to(title, DOWN, buff=0.12)
        rows = [(["GPT-5.2"], 38.7, "#9AA3AD"), (["GPT-5.2", "+ hints,", "no REPL"], 28.6, "#C3C8CE"),
                (["RLM(GPT-5.2)"], 50.6, "#EE9A57"), (["RLM(GPT-5.2)", "+ hints"], 65.6, C_RLM)]
        base = -1.45
        H = 3.6
        bars = []
        for k, (lab, v, col) in enumerate(rows):
            x = -5.85 + k * 1.8
            b = Rectangle(width=0.9, height=v / 100 * H, stroke_width=0).set_fill(col, 1)
            b.move_to([x, base, 0], aligned_edge=DOWN)
            t = txt(f"{v:.1f}", 22, INK if k < 2 else "#9C4221", weight=BOLD).next_to(b, UP, buff=0.08)
            lt = VGroup(*[txt(w, 17, SOFT) for w in lab]).arrange(DOWN, buff=0.04)
            lt.next_to([x, base, 0], DOWN, buff=0.12)
            bars.append(VGroup(b, t, lt))
        axis = Line([-6.6, base, 0], [0.3, base, 0], color=INK, stroke_width=2)
        ylab = txt("overall solve rate (%)", 18, SOFT).next_to(axis, UP, buff=3.7).align_to(axis, LEFT)

        # A graph of sub-problems, later solved layer by layer by sub-calls.
        root = lm_box("root: orchestrate", C_RLM, w=2.6, h=0.62, size=20).move_to([3.8, 2.15, 0])
        layers = [[(2.3, 0.9), (3.8, 0.9), (5.3, 0.9)], [(3.05, -0.2), (4.55, -0.2)], [(3.8, -1.3)]]
        nodes, edges = [], VGroup()
        for L in layers:
            row = []
            for (x, y) in L:
                c = Circle(radius=0.27, color=SOFT, stroke_width=2).set_fill(BG, 1).move_to([x, y, 0])
                row.append(c)
            nodes.append(row)
        for a in nodes[0]:
            for b in nodes[1]:
                if abs(a.get_x() - b.get_x()) < 1.6:
                    edges.add(Line(a.get_center(), b.get_center(), color=FAINT, stroke_width=2, buff=0.28))
        for a in nodes[1]:
            edges.add(Line(a.get_center(), nodes[2][0].get_center(), color=FAINT, stroke_width=2, buff=0.28))
        dict_t = mono("answers = {}", 17, C_VAR).move_to([6.0, -1.3, 0]).align_to([6.9, 0, 0], RIGHT)

        self.say("The same machinery also helps with long reasoning, not just long inputs.",
                 anims=[FadeIn(title), FadeIn(sub), Create(edges), *[FadeIn(n) for row in nodes for n in row]])
        self.say("LongCoT-mini chains many interdependent sub-problems. GPT-5.2 on its own solves 38.7 percent.",
                 anims=[Create(axis), FadeIn(ylab), GrowFromEdge(bars[0][0], DOWN), FadeIn(bars[0][1:])], wait=0.5)
        self.say("As an RLM it reaches 50.6. Told to orchestrate rather than solve, it extracts a graph of "
                 "sub-problems, sends each node to a sub-call, layer by layer, and reaches 65.6.",
                 anims=[GrowFromEdge(bars[2][0], DOWN), FadeIn(bars[2][1:]), FadeIn(root)], wait=0.2)
        self.play(FadeIn(dict_t), *[Indicate(n, color=C_RLM, scale_factor=1.15) for n in nodes[0]], run_time=1.0)
        for row in nodes:
            self.play(*[n.animate.set_fill(C_RLM, 0.85).set_stroke(C_RLM) for n in row], run_time=0.6)
        self.play(GrowFromEdge(bars[3][0], DOWN), FadeIn(bars[3][1:]), run_time=0.8)
        self.hold()
        self.say("The same hints given to plain GPT-5.2, without a REPL, lower its score to 28.6. The structure has to "
                 "live in code.", anims=[GrowFromEdge(bars[1][0], DOWN), FadeIn(bars[1][1:])])
        self.clear_all()


# --------------------------------------------------------------------------
# R12: training a native RLM (Section 3.2, Appendix A, Fig. 3, Fig. 6)
# --------------------------------------------------------------------------
QWEN = [  # (benchmark, base Qwen3-8B, RLM(Qwen3-8B), RLM-Qwen3-8B, speed-up)
    ("CodeQA", 4.0, 26.0, 32.0, "3.2×"),
    ("BrowseComp+", 0.0, 2.0, 14.0, "3.4×"),
    ("OOLONG", 0.0, 24.0, 32.04, "7.5×"),
    ("OOLONG-Pairs", 0.07, 4.26, 5.17, "9.6×"),
]


class R12_Training(Explainer):
    TITLE = "Training a native RLM"

    def construct(self):
        used = VGroup(*[lm_box(n, C_LM, w=w, h=0.7, size=22)
                        for n, w in (("GPT-5", 1.8), ("Qwen3-Coder-480B", 3.2), ("GPT-5.2", 1.9))])
        used.arrange(RIGHT, buff=0.5).move_to([0, 1.6, 0])
        ul = txt("used as RLMs off the shelf: prompted, never trained for it", 21, SOFT).next_to(used, DOWN, buff=0.3)
        self.say("So far, every RLM used a model never trained for the job. What if we train for it?",
                 anims=[LaggedStart(*[FadeIn(u, shift=0.1 * UP) for u in used], lag_ratio=0.3), FadeIn(ul)])
        self.hold()
        self.play(FadeOut(used), FadeOut(ul), run_time=0.4)
        sub = lm_box("sub-call", C_LM, w=2.0, h=0.7, size=22).move_to([3.2, 1.6, 0])
        st = txt("an ordinary model request", 21, SOFT).next_to(sub, DOWN, buff=0.12)
        root = lm_box("root", C_RLM, w=2.0, h=0.7, size=22).move_to([-3.2, 1.6, 0])
        rt = VGroup(txt("work the REPL,", 21, C_RLM), txt("decide when to recurse", 21, C_RLM)).arrange(DOWN, buff=0.06)
        rt.next_to(root, DOWN, buff=0.12)
        ar = arrow(root.get_right(), sub.get_left(), C_RLM, buff=0.15)
        self.say("A sub-call is just an ordinary model request. The new skill is being a good root: working the REPL, "
                 "and knowing when to recurse.", anims=[FadeIn(root), FadeIn(rt), GrowArrow(ar), FadeIn(sub),
                                                        FadeIn(st)])
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.5)

        stages = [
            ("Qwen3-Coder-480B", ["runs as an RLM"], C_RLM),
            ("2,250 runs", ["on 750 unrelated", "LongBenchPro tasks"], SOFT),
            ("≈1,000 kept", ["each root turn →", "one training example"], SOFT),
            ("Qwen3-8B", ["fine-tuned on them,", "48 H100-hours"], C_LM),
        ]
        boxes = VGroup()
        for name, desc, col in stages:
            t = VGroup(txt(name, 22, col, weight=BOLD), *[txt(d, 18, SOFT) for d in desc]).arrange(DOWN, buff=0.06)
            b = rbox(max(t.width + 0.35, 2.5), 1.25, col, fill_op=0.06)
            boxes.add(VGroup(b, t.move_to(b)))
        boxes.arrange(RIGHT, buff=0.5)
        if boxes.width > 12.8:
            boxes.scale_to_fit_width(12.8)
        boxes.move_to([0, 1.3, 0])
        arrows_ = VGroup(*[arrow(boxes[i].get_right(), boxes[i + 1].get_left(), SOFT, buff=0.06)
                           for i in range(3)])
        self.say("So the authors ran Qwen3-Coder 480B as an RLM on unrelated tasks, kept about a thousand useful "
                 "trajectories, and fine-tuned Qwen3-8B on its root turns, for 48 H100-hours.",
                 anims=[LaggedStart(*[FadeIn(b, shift=0.1 * RIGHT) for b in boxes], lag_ratio=0.5, run_time=3.0),
                        LaggedStart(*[GrowArrow(a) for a in arrows_], lag_ratio=0.5, run_time=3.0)])
        self.hold()
        self.play(FadeOut(boxes), FadeOut(arrows_), run_time=0.5)

        # Fig. 3a and Fig. 6.
        base_y, H = -2.0, 0.08
        cols = ["#9AA3AD", C_LM, C_RLM]
        names = ["Qwen3-8B", "RLM(Qwen3-8B)", "RLM-Qwen3-8B (trained)"]
        head = txt("Qwen3-8B as an RLM, before and after fine-tuning", 26).move_to([0, 3.3, 0])
        fig = tag("scores: Fig. 3a; speed-ups in runtime: Fig. 6").to_corner(UR, buff=0.3)
        leg = VGroup(*[VGroup(Square(0.2, stroke_width=0).set_fill(c, 1), txt(n, 19)).arrange(RIGHT, buff=0.1)
                       for c, n in zip(cols, names)]).arrange(RIGHT, buff=0.5).move_to([0, 2.55, 0])
        axis = Line([-6.4, base_y, 0], [6.4, base_y, 0], color=INK, stroke_width=2)
        groups = VGroup()
        speed = VGroup()
        for g, (name, *vals, sp) in enumerate(QWEN):
            cx = -4.8 + g * 3.2
            grp = VGroup()
            for m, v in enumerate(vals):
                b = Rectangle(width=0.55, height=max(v * H, 0.02), stroke_width=0).set_fill(cols[m], 1)
                b.move_to([cx + (m - 1) * 0.62, base_y, 0], aligned_edge=DOWN)
                t = txt(f"{v:g}", 16, INK if m < 2 else "#9C4221", weight=BOLD if m == 2 else NORMAL)
                grp.add(VGroup(b, t.next_to(b, UP, buff=0.05)))
            grp.add(txt(name, 19, SOFT).next_to([cx, base_y, 0], DOWN, buff=0.12))
            groups.add(grp)
            speed.add(txt(sp + " faster", 20, C_GOOD, weight=BOLD).move_to([cx, 1.55, 0]))
        self.say("The result, RLM-Qwen3-8B, beats the untrained 8B RLM on all four benchmarks, by a median of 28 "
                 "percent, and runs over three times faster on each.",
                 anims=[FadeIn(head), FadeIn(fig), FadeIn(leg), Create(axis), *[FadeIn(g[-1]) for g in groups]],
                 wait=0)
        for m in range(3):
            self.play(*[GrowFromEdge(g[m][0], DOWN) for g in groups], *[FadeIn(g[m][1]) for g in groups],
                      run_time=0.6)
        self.play(LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in speed], lag_ratio=0.3), run_time=1.2)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.5)

        # Fig. 3b: RL on short inputs, evaluated on long ones (approximate).
        ox, oy, W, Hh = -5.0, -1.85, 7.0, 4.0
        ax = VGroup(Line([ox, oy, 0], [ox + W, oy, 0], color=INK, stroke_width=2),
                    Line([ox, oy, 0], [ox, oy + Hh, 0], color=INK, stroke_width=2))

        def P(step, s):
            return np.array([ox + step / 150 * W, oy + s * Hh, 0])

        ticks = VGroup(*[txt(str(s), 18, SOFT).next_to(P(s, 0), DOWN, buff=0.12) for s in (0, 50, 100, 150)],
                       *[txt(f"{s:.1f}", 18, SOFT).next_to(P(0, s), LEFT, buff=0.12) for s in (0, 0.5, 1.0)])
        xl = txt("RL training step", 20, SOFT).next_to(ax[0], DOWN, buff=0.45)
        yl = txt("score on the 1M-token, 8-needle MRCRv2 split", 20, SOFT).next_to(P(0, 1.0), UP, buff=0.25)
        yl.align_to(ax[1], LEFT)
        gem = DashedLine(P(0, 0.26), P(150, 0.26), color=C_LM, stroke_width=2.5, dash_length=0.12)
        gem_t = txt("Gemini 3.1 Pro, 1M-token window", 19, C_LM).next_to(P(150, 0.26), UP, buff=0.08)
        gem_t.align_to(P(150, 0), RIGHT)
        pts = [(0, 0.03), (50, 0.25), (100, 0.88), (150, 0.98)]
        curve = VMobject(color=C_RLM, stroke_width=5).set_points_as_corners([P(*p) for p in pts])
        dots = VGroup(*[marker("s", C_RLM, 0.17).move_to(P(*p)) for p in pts])
        note = VGroup(txt("Qwen3-4B as an RLM,", 20, C_RLM),
                      txt("RL-trained only on", 20, SOFT),
                      txt("32K–64K-token, 2-needle problems", 20, SOFT)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        note.next_to(P(150, 0.7), RIGHT, buff=0.5)
        apx = tag("read off the paper's Fig. 3b; approximate").to_corner(UR, buff=0.3)
        self.say("Trained with reinforcement learning only on problems up to 64 thousand tokens, a 4B model as an RLM "
                 "learned to solve million-token ones, well above a frontier model with a million-token window.",
                 anims=[FadeIn(ax), FadeIn(ticks), FadeIn(xl), FadeIn(yl), FadeIn(note), FadeIn(apx)], wait=0)
        self.play(Create(gem), FadeIn(gem_t), run_time=0.8)
        self.play(Create(curve), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.3), run_time=2.0)
        self.clear_all()


# --------------------------------------------------------------------------
# R13: limitations (Section 7, Appendix B, Section 5, Appendix F)
# --------------------------------------------------------------------------
class R13_Limits(Explainer):
    TITLE = "Rough edges"

    def card(self, head, lines, col, center, vis, w=6.65, h=2.35):
        b = rbox(w, h, col, fill_op=0.05).move_to(center)
        t = txt(head, 25, col, weight=BOLD)
        body = VGroup(*[txt(s, 19, INK) for s in lines]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        g = VGroup(t, body).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        g.move_to(b).align_to(b, LEFT).shift(RIGHT * 0.3)
        vis.move_to([b.get_right()[0] - 0.3 - vis.width / 2, b.get_y(), 0])
        if vis.get_left()[0] < t.get_right()[0] + 0.2:  # keep clear of a long heading
            vis.align_to(b, DOWN).shift(UP * 0.22)
        return VGroup(b, g, vis)

    @staticmethod
    def slow_vis():
        def blocks(col):
            return VGroup(*[Rectangle(width=0.4, height=0.17, stroke_width=0).set_fill(col, 0.8) for _ in range(4)])
        seq = blocks(C_LM).arrange(RIGHT, buff=0.04)
        par = blocks(C_GOOD).arrange(DOWN, buff=0.04)
        l1 = txt("one at a time", 15, C_LM)
        l2 = txt("in parallel", 15, C_GOOD)
        top = VGroup(l1, seq).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        bot = VGroup(par, l2).arrange(RIGHT, buff=0.15)
        ax = Arrow(ORIGIN, RIGHT * 1.72, color=SOFT, stroke_width=2, buff=0, max_tip_length_to_length_ratio=0.08)
        t = txt("time", 15, SOFT).next_to(ax, RIGHT, buff=0.08)
        g = VGroup(top, bot, VGroup(ax, t)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        return g

    @staticmethod
    def cost_vis():
        hs = [0.5, 0.92, 1.0, 0.72, 0.45, 0.28, 0.17, 0.1, 0.07, 0.05, 0.04]
        bars = VGroup(*[Rectangle(width=0.11, height=h, stroke_width=0).set_fill(C_RLM, 0.75) for h in hs])
        bars.arrange(RIGHT, buff=0.02, aligned_edge=DOWN)
        out = VGroup(*[Rectangle(width=0.11, height=0.04, stroke_width=0).set_fill(C_BAD, 1) for _ in range(2)])
        out[0].next_to(bars, RIGHT, buff=0.18, aligned_edge=DOWN)
        out[1].next_to(out[0], RIGHT, buff=0.12, aligned_edge=DOWN)
        axis = Line(bars.get_corner(DL) + LEFT * 0.05, out.get_corner(DR) + RIGHT * 0.08, color=INK, stroke_width=1.5)
        x = bars[2].get_x()
        med = DashedLine([x, axis.get_y(), 0], [x, axis.get_y() + 1.15, 0], color=INK, stroke_width=1.5,
                         dash_length=0.06)
        mt = txt("median", 14, INK).next_to(med, UP, buff=0.04)
        tt = txt("rare, costly", 14, C_BAD).next_to(out, UP, buff=0.12)
        xl = txt("cost per query", 14, SOFT).next_to(axis, DOWN, buff=0.06)
        return VGroup(bars, out, axis, med, mt, tt, xl)

    @staticmethod
    def brittle_vis():
        rows = VGroup()
        for code, ok in (('FINAL("Plan: …")', False), ("FINAL(pairs)", False), ("FINAL_VAR(pairs)", True)):
            m = mono(code, 15, INK, t2c={"FINAL_VAR": C_GOOD} if ok else {"FINAL": C_BAD})
            rows.add(m)
        rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        marks = VGroup(*[(check if k == 2 else cross)(r.get_right() + RIGHT * 0.3, s=0.11, sw=4)
                         for k, r in enumerate(rows)])
        x = max(m.get_x() for m in marks)
        for m in marks:
            m.set_x(x)
        return VGroup(rows, marks)

    @staticmethod
    def coder_vis():
        code = mono("res = llm_query(c", 15, INK, t2c={"llm_query": C_RLM})
        wig = FunctionGraph(lambda t: 0.035 * np.sin(t * 40), x_range=[0, code.width, 0.01], color=C_BAD,
                            stroke_width=2).next_to(code, DOWN, buff=0.04).align_to(code, LEFT)
        err = mono("SyntaxError", 15, C_BAD).next_to(wig, DOWN, buff=0.12).align_to(code, LEFT)
        sub = VGroup(*[rbox(0.42, 0.26, C_BAD, fill=C_BAD, fill_op=0.12, r=0.05, sw=1.5) for _ in range(3)])
        sub.arrange(RIGHT, buff=0.12).next_to(err, DOWN, buff=0.22).align_to(code, LEFT)
        st = txt("…and in sub-calls", 14, C_BAD).next_to(sub, DOWN, buff=0.06).align_to(sub, LEFT)
        return VGroup(code, wig, err, sub, st)

    def construct(self):
        cards = [
            self.card("Slow", ["Sub-calls run one at a time,", "so the slowest runs take very", "long. Async calls should help."],
                      C_LM, [-3.42, 1.7, 0], self.slow_vis()),
            self.card("Cost tails", ["The median run is cheap, but", "a few explode: hundreds of", "sub-calls for one query."],
                      C_RLM, [3.42, 1.7, 0], self.cost_vis()),
            self.card("Brittle hand-offs", ["Telling an answer from a", "thought: plans returned as", "answers, FINAL mix-ups."],
                      C_BAD, [-3.42, -0.8, 0], self.brittle_vis()),
            self.card("Needs a capable coder", ["Weak coders struggle; syntax", "errors spread to sub-calls;", "first decompositions matter."],
                      C_VAR, [3.42, -0.8, 0], self.coder_vis()),
        ]
        head = txt("Limitations and negative results (Section 7, Appendix B)", 24, SOFT).move_to([0, 3.45, 0])
        self.say("The authors are candid about the rough edges.", anims=[FadeIn(head)])
        self.say("Sub-calls run one after another, so RLMs can be slow, with a long tail of very long runs. "
                 "Asynchronous calls should help.", anims=[FadeIn(cards[0], shift=0.1 * UP)])
        self.say("Costs have a tail too. The median RLM run is cheaper than the median base-model call, but some runs "
                 "explode: Qwen3-Coder sometimes made a sub-call per line, hundreds or thousands per query.",
                 anims=[FadeIn(cards[1], shift=0.1 * UP)])
        self.say("And the scaffold leans on skills today's models only partly have: writing correct code, choosing a "
                 "good first decomposition, and knowing when they're done.",
                 anims=[FadeIn(cards[2], shift=0.1 * UP), FadeIn(cards[3], shift=0.1 * UP)])
        self.clear_all()


# --------------------------------------------------------------------------
# R14: recap
# --------------------------------------------------------------------------
class R14_Recap(Explainer):
    TITLE = "Recap"

    def pillar(self, head, sub, icon, x):
        b = rbox(3.9, 3.6, C_RLM, fill_op=0.04).move_to([x, 0.75, 0])
        h = txt(head, 26, weight=BOLD).move_to(b.get_top() + DOWN * 0.45)
        s = VGroup(*[txt(t, 20, SOFT) for t in sub]).arrange(DOWN, buff=0.06).move_to(b.get_bottom() + UP * 0.65)
        icon.move_to(b.get_center() + DOWN * 0.05)
        return VGroup(b, h, icon, s)

    def construct(self):
        i1 = VGroup(chip("context", C_VAR, 22), txt("a handle, not the text", 18, SOFT)).arrange(DOWN, buff=0.15)
        i2 = VGroup(chip("final", C_VAR, 22), txt("built in variables", 18, SOFT)).arrange(DOWN, buff=0.15)
        grid = VGroup(*[RoundedRectangle(width=0.2, height=0.13, corner_radius=0.03, stroke_width=1, color=C_RLM)
                        .set_fill(C_RLM, 0.35) for _ in range(24)]).arrange_in_grid(4, 6, buff=0.08)
        i3 = VGroup(mono("for c in chunks: llm_query(c)", 15, INK), grid).arrange(DOWN, buff=0.15)
        p1 = self.pillar("prompt → variable", ["input length is not", "bound by the window"], i1, -4.45)
        p2 = self.pillar("answer → variable", ["output length is not", "bound by the window"], i2, 0)
        p3 = self.pillar("recursion in code", ["work can grow like", "N or N² with the task"], i3, 4.45)
        self.say("To recap. An RLM keeps the prompt outside the network, as a variable it can program against, so "
                 "input length isn't bound by the window.", anims=[FadeIn(p1, shift=0.1 * UP)])
        self.say("It builds its answer in variables, so output length isn't either.", anims=[FadeIn(p2, shift=0.1 * UP)])
        self.say("And it calls itself from inside code, so the amount of reading can grow with the task, linearly or "
                 "quadratically.", anims=[FadeIn(p3, shift=0.1 * UP)])
        tl = VGroup(txt("reasoning models: think longer", 26, SOFT),
                    txt("RLMs: read recursively", 26, C_RLM, weight=BOLD)).arrange(RIGHT, buff=0.8)
        tl.move_to([0, -1.75, 0])
        self.say("Reasoning models scaled inference by thinking longer. RLMs scale it by reading recursively, and "
                 "training models to be native RLMs may become a new axis of scale.", anims=[FadeIn(tl, shift=0.1 * UP)])
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        end = VGroup(txt("Recursive Language Models", 44),
                     txt("A. L. Zhang, T. Kraska, O. Khattab  ·  arXiv:2512.24601", 24, SOFT),
                     txt("code: github.com/alexzhang13/rlm", 24, SOFT)).arrange(DOWN, buff=0.25)
        self.play(FadeIn(end, shift=0.1 * UP))
        self.wait(3.0)
        self.play(FadeOut(end))
