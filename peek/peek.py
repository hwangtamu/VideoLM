"""A 3Blue1Brown-style explainer of "PEEK: Context Map as an Orientation Cache for Long-Context LLM Agents"
(Gu, Zhang, Khattab & Madden, 2026), on a light theme.

  P01 Hook: an agent re-orients itself on every query over the same corpus.
  P02 Landscape: what agents carry between queries (Fig. 2), and the empty quadrant.
  P03 Map: the context map as a cache; its five sections (Appendix F); the map after one query (Fig. 4).
  P04 Policy: Algorithm 1: the Distiller, the Cartographer and the Evictor; updates for the first m queries.
  P05 Litmus: cache understanding, not answers; item tags; the eviction order (Sec. 3.2, Appendix E.3-E.4).
  P06 What else: other things the authors tried putting in the map (Appendix B.2).
  P07 Setup: the RLM agent, OOLONG and CL-bench, and the baselines (Sec. 4.1-4.2, Appendix G).
  P08 Results: Table 1.
  P09 Efficiency: iterations and cost on TREC-coarse (Table 4, Fig. 5); the cost of keeping the map (Tables 4-7).
  P10 Generalize: GPT-5.5, Qwen3-Coder and Codex (Table 2); the GPT-5.5 bill (Sec. 4.4).
  P11 Ablations: no eviction, a single update call, and the budget sweep (Table 3).
  P12 Fine print: no error bars, small task counts, the leaderboard, unverified entries, the setting.
  P13 Recap.

Numbers on screen are from the paper (arXiv:2605.19932v1). Schematic visuals are marked as such.
Render with ./render.sh, or one scene with `manim -ql peek.py P04_Policy`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import (BG, C_ACE, C_AGENT, C_BAD, C_BASE, C_CART, C_CHAT, C_COMP, C_DIST, C_EVICT, C_GOOD,  # noqa: E402
                   C_MAP, C_ORIENT, C_RAG, CODE_BG, CODE_EDGE, FAINT, FONT, INK, SOFT, Explainer, mono, tag, tex, txt)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def rbox(w, h, color=INK, fill=None, fill_op=0.08, r=0.14, sw=2.5) -> RoundedRectangle:
    b = RoundedRectangle(width=w, height=h, corner_radius=r, color=color, stroke_width=sw)
    b.set_fill(fill or color, fill_op)
    return b


def model_box(label, color=C_AGENT, w=2.2, h=0.85, size=24, sub=None, sub_size=None) -> VGroup:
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


def chip(label, color, size=20, bold=False, fill_op=0.1, font="serif", pad=0.16) -> VGroup:
    """A small rounded label."""
    f = mono if font == "mono" else txt
    t = f(label, size, color, weight=BOLD if bold else NORMAL)
    h = 0.0185 * size + 0.2
    b = rbox(t.width + 2 * pad, h, color, fill_op=fill_op, r=0.1, sw=2)
    t.move_to(b)
    return VGroup(b, t)


def arrow(a, b, color=SOFT, sw=3, buff=0.1, tip=0.18) -> Arrow:
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw, tip_length=tip, max_tip_length_to_length_ratio=0.35)


def elbow_arrow(points, color=SOFT, sw=3, tip=0.2) -> VGroup:
    """A polyline through the points, with an arrow head on the last segment."""
    pts_ = [np.asarray(p, dtype=float) for p in points]
    line = VMobject(color=color, stroke_width=sw).set_points_as_corners(pts_[:-1])
    head = Arrow(pts_[-2], pts_[-1], buff=0, color=color, stroke_width=sw, tip_length=tip,
                 max_tip_length_to_length_ratio=0.6)
    return VGroup(line, head)


def dashed_box(w, h, color=SOFT, r=0.18, sw=2, dash=0.16) -> DashedVMobject:
    b = RoundedRectangle(width=w, height=h, corner_radius=r, color=color, stroke_width=sw)
    return DashedVMobject(b, num_dashes=int(2 * (w + h) / dash))


def tab_label(box, text, color, size=22, font="serif", bold=True):
    """A fieldset-style label sitting on the top edge of a box."""
    f = mono if font == "mono" else txt
    t = f(text, size, color, weight=BOLD if bold else NORMAL)
    bg = Rectangle(width=t.width + 0.3, height=t.height + 0.14, stroke_width=0).set_fill(BG, 1)
    return VGroup(bg, t).move_to(box.get_top())


def doc(n=14, w=2.2, lh=0.16, seed=1, color=FAINT, sw=3.5) -> VGroup:
    """A page of text: grey lines of random length."""
    rng = np.random.default_rng(seed)
    g = VGroup()
    for i in range(n):
        L = w * (0.55 + 0.45 * rng.random()) if i % 6 != 5 else w * 0.35
        g.add(Line([0, -i * lh, 0], [L, -i * lh, 0], color=color, stroke_width=sw))
    return g


def person_icon(s=1.0, color=SOFT) -> VGroup:
    head = Circle(radius=0.2, color=color, stroke_width=2.5).set_fill(color, 0.2)
    body = Arc(radius=0.38, start_angle=0, angle=PI, color=color, stroke_width=2.5).set_fill(color, 0.2)
    body.next_to(head, DOWN, buff=0.06)
    return VGroup(head, body).scale(s)


def bubble(t, color=SOFT, pad=(0.28, 0.18)) -> VGroup:
    """A speech bubble around a text, with its tail on the right."""
    w, h = t.width + 2 * pad[0], t.height + 2 * pad[1]
    b = RoundedRectangle(width=w, height=h, corner_radius=0.2, color=color, stroke_width=2).set_fill(BG, 1)
    b.move_to(t)
    e = b.get_right()
    a, c = e + UP * 0.12, e + DOWN * 0.12
    tip = e + np.array([0.34, -0.14, 0])
    cover = Polygon(a + LEFT * 0.05, c + LEFT * 0.05, tip, stroke_width=0).set_fill(BG, 1)
    edges = VGroup(Line(a, tip, color=color, stroke_width=2), Line(c, tip, color=color, stroke_width=2))
    return VGroup(b, cover, edges, t)


def block(color, w=0.52, h=0.44, op=0.85) -> RoundedRectangle:
    """One agent iteration."""
    return rbox(w, h, color, fill_op=op, r=0.07, sw=0)


def mk(kind, color, s=0.2) -> VMobject:
    """Plot markers: o circle, s square, d diamond, ^ triangle, + plus, * star."""
    if kind == "o":
        m = Circle(radius=s * 0.5)
    elif kind == "s":
        m = Square(s * 0.88)
    elif kind == "d":
        m = Square(s * 0.78).rotate(PI / 4)
    elif kind == "^":
        m = Triangle().scale(s * 0.62)
    elif kind == "+":
        u, v = s * 0.55, s * 0.18
        m = Polygon(*[np.array([x, y, 0.0]) for x, y in
                      [(-v, u), (v, u), (v, v), (u, v), (u, -v), (v, -v), (v, -u), (-v, -u), (-v, -v), (-u, -v),
                       (-u, v), (-v, v)]])
    else:
        m = Star(n=5, outer_radius=s * 0.72, inner_radius=s * 0.32)
    return m.set_fill(color, 1).set_stroke(INK, 1.2)


def cross(p, color=C_BAD, s=0.2, sw=6) -> VGroup:
    p = np.asarray(p, dtype=float)
    return VGroup(Line(p + s * UL, p + s * DR, color=color, stroke_width=sw),
                  Line(p + s * UR, p + s * DL, color=color, stroke_width=sw))


def check(p, color=C_GOOD, s=0.2, sw=6) -> VMobject:
    p = np.asarray(p, dtype=float)
    return VMobject(color=color, stroke_width=sw).set_points_as_corners(
        [p + s * np.array([-1, 0, 0]), p + s * np.array([-0.35, -0.65, 0]), p + s * np.array([1, 0.8, 0])])


def lock_icon(s=1.0, color=SOFT) -> VGroup:
    body = RoundedRectangle(width=0.34, height=0.26, corner_radius=0.05, color=color, stroke_width=2)
    body.set_fill(color, 0.85)
    shackle = Arc(radius=0.11, start_angle=0, angle=PI, color=color, stroke_width=3.5)
    shackle.move_to(body.get_top() + UP * 0.07)
    return VGroup(shackle, body).scale(s)


def hbar_rows(rows, x_lab, x0, scale, y_top, pitch, size=20, bh=0.3, fmt="{:.2f}", val_size=19):
    """Horizontal bars. rows: (label, value, colour). Returns (labels, bars, values)."""
    labs, bars, vals = VGroup(), VGroup(), VGroup()
    for i, (name, v, col) in enumerate(rows):
        y = y_top - i * pitch
        lab = txt(name, size, col if col != C_BASE else SOFT).move_to([x_lab, y, 0], aligned_edge=RIGHT)
        b = Rectangle(width=max(abs(v) * scale, 0.02), height=bh, stroke_width=0).set_fill(col, 0.85)
        b.move_to([x0, y, 0], aligned_edge=LEFT if v >= 0 else RIGHT)
        val = txt(fmt.format(v), val_size, col if col != C_BASE else SOFT)
        val.next_to(b, RIGHT if v >= 0 else LEFT, buff=0.12)
        labs.add(lab)
        bars.add(b)
        vals.add(val)
    return labs, bars, vals


# The methods compared in Table 1, in the paper's order: name, colour, marker.
METHODS = [("plain RLM", C_BASE, "o"), ("shared chat", C_CHAT, "s"), ("RAG", C_RAG, "d"),
           ("compaction agent", C_COMP, "^"), ("ACE", C_ACE, "+"), ("PEEK", C_MAP, "*")]


# --------------------------------------------------------------------------
# P01: the hook
# --------------------------------------------------------------------------
class P01_Hook(Explainer):
    TITLE = "Starting from scratch, every time"

    def construct(self):
        title = Text("PEEK", font=FONT, font_size=92, weight=BOLD, color=C_MAP)
        s1 = txt("Context Map as an Orientation Cache", 32)
        s2 = txt("for Long-Context LLM Agents", 32)
        a1 = txt("Zhuohan Gu, Qizheng Zhang, Omar Khattab, Samuel Madden", 24, SOFT)
        af = txt("MIT CSAIL · Stanford University", 21, SOFT)
        ref = txt("arXiv:2605.19932", 22, SOFT)
        head = VGroup(title, VGroup(s1, s2).arrange(DOWN, buff=0.12), a1, af, ref).arrange(DOWN, buff=0.32)
        head.move_to(UP * 0.35)
        self.play(Write(title), run_time=1.3)
        self.play(FadeIn(head[1:], shift=0.1 * UP))
        self.wait(2.4)
        self.play(FadeOut(head))

        # The corpus, the analyst and the agent.
        cbox = rbox(2.3, 5.0, SOFT, fill=BG, fill_op=1.0, sw=2).move_to([-5.55, 0.0, 0])
        rows = doc(n=27, w=1.8, lh=0.175, seed=3, color=FAINT, sw=3)
        rows.move_to(cbox).align_to(cbox, LEFT).shift(RIGHT * 0.25)
        ct = VGroup(txt("feedback corpus", 22, INK, weight=BOLD), txt("50,000+ entries", 19, SOFT))
        ct.arrange(DOWN, buff=0.08).next_to(cbox, UP, buff=0.12)
        analyst = person_icon(0.8, SOFT).move_to([6.35, 2.75, 0])
        q1 = txt("“Do users prefer feature A or B?”", 26, INK, slant=ITALIC)
        b1 = bubble(q1)
        b1.shift([5.6 - b1[0].get_right()[0], 2.75 - b1[0].get_center()[1], 0])
        agent = model_box("agent", C_AGENT, w=1.8, h=0.8, size=26).move_to([-2.75, 1.35, 0])
        self.say("An analyst points an AI agent at more than 50,000 user feedback entries, and asks: do users prefer "
                 "feature A or B?", wait=0,
                 anims=[FadeIn(cbox), FadeIn(rows), FadeIn(ct), FadeIn(analyst), FadeIn(b1, shift=0.1 * LEFT),
                        FadeIn(agent)])
        self.wait(0.6)

        reach = arrow(agent[0].get_left(), [cbox.get_right()[0], 1.35, 0], C_AGENT, sw=3, buff=0.08)
        view = Rectangle(width=2.05, height=0.42, stroke_width=2.5, color=C_AGENT).set_fill(C_AGENT, 0.12)
        view.move_to([cbox.get_center()[0], 2.05, 0])
        cx = cbox.get_center()[0]
        self.say("The corpus is far too long to read in one go, so the agent explores it step by step: peeking, "
                 "searching, counting.", wait=0, anims=[GrowArrow(reach), FadeIn(view)])
        for y in (0.4, -1.3, 1.1):
            self.play(view.animate.move_to([cx, y, 0]), run_time=0.6)

        # Query 1: orientation first, then the question.
        X0, STEP, W = -2.6, 0.64, 0.52

        def row(n_or, n_q, y):
            return VGroup(*[block(C_ORIENT if k < n_or else C_AGENT).move_to([X0 + W / 2 + k * STEP, y, 0])
                            for k in range(n_or + n_q)])

        r1 = row(4, 4, 0.25)
        l1 = txt("query 1", 20, SOFT).next_to(r1, LEFT, buff=0.3)
        br_o = Brace(r1[:4], DOWN, buff=0.08, color=C_ORIENT)
        lb_o = txt("orientation", 20, C_ORIENT).next_to(br_o, DOWN, buff=0.06)
        br_q = Brace(r1[4:], DOWN, buff=0.08, color=C_AGENT)
        lb_q = txt("the question", 20, C_AGENT).next_to(br_q, DOWN, buff=0.06)
        ok1 = check(r1[-1].get_right() + RIGHT * 0.42, C_GOOD, s=0.17)
        note = tag("schematic: the step counts are illustrative").move_to([1.5, 3.62, 0])
        self.say("Its first steps are orientation: what's in here, and how is it organized? Only then does it get to "
                 "the question itself.", wait=0, anims=[FadeIn(l1), FadeIn(note)])
        for k, y in enumerate((2.0, 0.9, -0.6, -1.9)):
            self.play(FadeIn(r1[k], scale=0.6), view.animate.move_to([cx, y, 0]), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(b, scale=0.6) for b in r1[4:]], lag_ratio=0.5), run_time=1.0)
        self.play(GrowFromCenter(br_o), FadeIn(lb_o), GrowFromCenter(br_q), FadeIn(lb_q), Create(ok1), run_time=0.8)

        # Query 2: the same orientation, from scratch.
        q2 = txt("“What onboarding complaints appear most often?”", 24, INK, slant=ITALIC)
        b2 = bubble(q2)
        b2.shift([5.6 - b2[0].get_right()[0], 2.75 - b2[0].get_center()[1], 0])
        r2 = row(4, 5, -1.4)
        l2 = txt("query 2", 20, SOFT).next_to(r2, LEFT, buff=0.3)
        br_o2 = Brace(r2[:4], DOWN, buff=0.08, color=C_BAD)
        lb_o2 = txt("orientation, again", 20, C_BAD).next_to(br_o2, DOWN, buff=0.06)
        ok2 = check(r2[-1].get_right() + RIGHT * 0.42, C_GOOD, s=0.17)
        self.say("Next question, same corpus: what onboarding complaints appear most often? The agent starts from "
                 "scratch and orients all over again.", wait=0,
                 anims=[FadeOut(b1), FadeIn(b2, shift=0.1 * LEFT), FadeIn(l2)])
        for k, y in enumerate((2.0, 0.9, -0.6, -1.9)):
            self.play(FadeIn(r2[k], scale=0.6), view.animate.move_to([cx, y, 0]), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(b, scale=0.6) for b in r2[4:]], lag_ratio=0.5), run_time=1.1)
        self.play(GrowFromCenter(br_o2), FadeIn(lb_o2), Create(ok2), run_time=0.8)

        # What a person would do: keep notes.
        nb = rbox(2.6, 2.55, SOFT, fill=BG, fill_op=1.0, sw=2).move_to([5.55, -0.5, 0])
        nt = txt("the analyst's notes", 19, INK, weight=BOLD).move_to(nb.get_top() + DOWN * 0.34)
        items = VGroup(*[txt("· " + s, 17, SOFT) for s in
                         ("table of contents", "key entities", "constants", "common results")])
        items.arrange(DOWN, buff=0.16, aligned_edge=LEFT).next_to(nt, DOWN, buff=0.22)
        self.say("A human analyst wouldn't. After a few passes, they keep notes: a table of contents, key entities "
                 "and constants, common results.", wait=0, anims=[FadeIn(nb), FadeIn(nt)])
        self.play(LaggedStart(*[FadeIn(i, shift=0.1 * RIGHT) for i in items], lag_ratio=0.5), run_time=1.6)

        # PEEK: give the agent a map.
        mp = chip("context map", C_MAP, size=21, bold=True, fill_op=0.15).next_to(agent, UP, buff=0.14)
        self.say("PEEK gives an agent such notes: a small, fixed-size context map that stays in its prompt and is "
                 "updated from the agent's own runs.", wait=0,
                 anims=[FadeOut(b2), r1.animate.set_opacity(0.3), r2.animate.set_opacity(0.3)])
        self.play(ReplacementTransform(VGroup(nb, nt, items), mp), run_time=1.3)
        self.play(Circumscribe(VGroup(mp, agent), color=C_MAP, buff=0.12), run_time=1.2)
        self.clear_all()


# --------------------------------------------------------------------------
# P02: the design space (Fig. 2)
# --------------------------------------------------------------------------
class P02_Landscape(Explainer):
    TITLE = "What agents carry between queries"

    def construct(self):
        def quad(x0, x1, y0, y1):
            return dashed_box(x1 - x0, y1 - y0, SOFT).move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])

        TL, TR = (-5.85, -0.35, 0.6, 3.0), (0.35, 6.85, 0.6, 3.0)
        BL, BR = (-5.85, -0.35, -2.15, 0.0), (0.35, 6.85, -2.15, 0.0)
        quads = VGroup(*[quad(*q) for q in (TL, TR, BL, BR)])
        ax_h = Arrow([-6.0, 0.3, 0], [7.0, 0.3, 0], buff=0, color=INK, stroke_width=3, tip_length=0.2)
        ax_v = Arrow([0.0, -2.3, 0], [0.0, 3.4, 0], buff=0, color=INK, stroke_width=3, tip_length=0.2)
        l_act = txt("active", 22, INK, weight=BOLD).rotate(PI / 2).move_to([-6.35, 1.8, 0])
        l_pas = txt("passive", 22, INK, weight=BOLD).rotate(PI / 2).move_to([-6.35, -1.07, 0])
        l_ag = txt("about the agent and its task", 21, SOFT).move_to([-3.1, -2.5, 0])
        l_ex = txt("about the external context", 21, SOFT).move_to([3.6, -2.5, 0])
        self.say("Agents already carry things from one query to the next. The paper sorts the existing approaches "
                 "along two axes.", wait=0, anims=[FadeIn(quads), GrowArrow(ax_h), GrowArrow(ax_v)])
        self.wait(0.3)
        self.say("Across: is it about the agent and its task, or about the external context? Up and down: is it "
                 "actively curated, or passively kept?", wait=0, anims=[FadeIn(l_ag), FadeIn(l_ex)])
        self.play(FadeIn(l_act), FadeIn(l_pas), run_time=0.8)

        def chips_in(q, names, color, rows_y, size=20):
            g = VGroup()
            for ys, ns in zip(rows_y, names):
                row = VGroup(*[chip(n, color, size=size) for n in ns]).arrange(RIGHT, buff=0.3)
                row.move_to([(q[0] + q[1]) / 2, ys, 0])
                g.add(*row)
            return g

        def keeps(q, s, y):
            return txt(s, 18, SOFT, slant=ITALIC).move_to([(q[0] + q[1]) / 2, y, 0])

        bl = chips_in(BL, [["shared chat", "history compaction"]], C_BASE, [-0.65])
        bl_k = keeps(BL, "keeps: the transcript, or a summary of it", -1.45)
        self.say("Shared chat keeps the whole transcript, which piles up as noise. History compaction summarizes it, "
                 "and drops what was learned about the context.", wait=0,
                 anims=[LaggedStart(*[FadeIn(c, scale=0.9) for c in bl], lag_ratio=0.4)])
        self.play(FadeIn(bl_k), run_time=0.6)

        br = chips_in(BR, [["RAG", "context offloading / compaction"]], C_BASE, [-0.65])
        br_k = keeps(BR, "keeps: access to raw or condensed material", -1.45)
        self.say("RAG and context offloading give passive access to the raw material. Nobody curates what has been "
                 "learned about it.", wait=0,
                 anims=[LaggedStart(*[FadeIn(c, scale=0.9) for c in br], lag_ratio=0.4)])
        self.play(FadeIn(br_k), run_time=0.6)

        tl = chips_in(TL, [["prompt learning (ACE)", "agent skills"], ["plan caching", "semantic caching"]], C_ACE,
                      [2.35, 1.6])
        tl_k = keeps(TL, "keeps: strategies, skills, plans, answers", 0.95)
        self.say("Prompt learning, such as ACE, does curate actively, but it collects task strategies, not knowledge "
                 "about the context itself.", wait=0,
                 anims=[LaggedStart(*[FadeIn(c, scale=0.9) for c in tl], lag_ratio=0.3)])
        self.play(FadeIn(tl_k), run_time=0.6)

        qm = txt("?", 80, FAINT, weight=BOLD).move_to([3.6, 1.85, 0])
        cm = chip("context map (PEEK)", C_MAP, size=26, bold=True, fill_op=0.15).move_to([3.6, 2.05, 0])
        cm_k = txt("keeps: curated knowledge about the context itself", 18, C_MAP, slant=ITALIC)
        cm_k.move_to([3.6, 1.15, 0])
        self.say("That leaves one corner empty: an actively curated, bounded artifact about the external context. "
                 "That's the context map.", wait=0, anims=[FadeIn(qm, scale=0.8)])
        self.play(ReplacementTransform(qm, cm), run_time=1.0)
        self.play(FadeIn(cm_k), Circumscribe(cm, color=C_MAP, buff=0.1), run_time=1.2)
        self.clear_all()


# --------------------------------------------------------------------------
# P03: the context map (Sec. 3, 3.1; Appendix F; Fig. 4)
# --------------------------------------------------------------------------
class P03_Map(Explainer):
    TITLE = "The context map"

    def construct(self):
        cpu = model_box("processor", INK, w=2.3, h=1.1, size=26).move_to([-4.6, 1.1, 0])
        cache = model_box("cache", C_MAP, w=2.1, h=1.1, size=26).move_to([-1.55, 1.1, 0])
        mem = rbox(4.6, 2.6, SOFT, fill_op=0.04).move_to([3.6, 1.1, 0])
        mem_t = txt("main memory", 26, SOFT, weight=BOLD).move_to(mem.get_top() + DOWN * 0.4)
        mem_l = doc(n=9, w=3.8, lh=0.19, seed=5, color=FAINT, sw=3)
        mem_l.next_to(mem_t, DOWN, buff=0.25).align_to(mem, LEFT).shift(RIGHT * 0.4)
        a1 = DoubleArrow(cpu.get_right(), cache.get_left(), buff=0.06, color=C_MAP, stroke_width=6, tip_length=0.18)
        a2 = DoubleArrow(cache.get_right(), mem.get_left(), buff=0.06, color=SOFT, stroke_width=2.5, tip_length=0.16)
        f1 = txt("fast", 20, C_MAP).next_to(a1, UP, buff=0.12)
        f2 = txt("slow", 20, SOFT).next_to(a2, UP, buff=0.12)
        self.say("The paper borrows an idea from computer hardware: a cache. A small, fast memory keeps frequently "
                 "used data close to the processor.", wait=0, anims=[FadeIn(cpu), FadeIn(mem), FadeIn(mem_t),
                                                                     FadeIn(mem_l)])
        self.play(FadeIn(cache), GrowFromCenter(a1), GrowFromCenter(a2), FadeIn(f1), FadeIn(f2), run_time=1.0)

        agent = model_box("agent", C_AGENT, w=2.3, h=1.1, size=28).move_to(cpu)
        cmap = model_box("context map", C_MAP, w=2.1, h=1.1, size=23, sub="in the prompt", sub_size=17).move_to(cache)
        mem_t2 = txt("the external context", 26, SOFT, weight=BOLD).move_to(mem_t)
        sub_m = txt("small, always in view", 18, C_MAP).next_to(cache, DOWN, buff=0.2)
        sub_c = txt("large, explored step by step", 18, SOFT).next_to(mem, DOWN, buff=0.2)
        self.say("Here, the processor is the agent, main memory is the long external context, and the cache is the "
                 "context map, inside the agent's prompt.", wait=0,
                 anims=[ReplacementTransform(cpu, agent), ReplacementTransform(cache, cmap),
                        ReplacementTransform(mem_t, mem_t2)])
        self.play(FadeIn(sub_m), FadeIn(sub_c), run_time=0.8)
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)

        # The map itself: five sections, empty at first (Appendix F).
        panel = rbox(13.5, 6.05, INK, fill=BG, fill_op=1.0, r=0.12, sw=2.5).move_to([0, 0.35, 0])
        ptitle = tab_label(panel, "CONTEXT MAP", INK, size=21, font="mono")
        SECS = [("CONTEXT ROADMAP", "what the context contains, and where", True, 2.95),
                ("CONTEXT UNDERSTANDING", "what it is, how it's organized, what matters", True, 1.55),
                ("DOMAIN CONSTANTS", "exact values, thresholds, enum sets, output fields", False, 0.45),
                ("PARSING SCHEMA", "how to parse and navigate the format", False, 0.0),
                ("REUSABLE RESULTS", "computations worth reusing", False, -0.45)]
        heads, kinds = VGroup(), VGroup()
        for name, desc, core, y in SECS:
            col = C_MAP if core else SOFT
            h = mono(name, 19, col, weight=BOLD).move_to([-6.4, y, 0], aligned_edge=LEFT)
            d = txt(desc, 17, SOFT, slant=ITALIC).next_to(h, RIGHT, buff=0.35)
            k = txt("core" if core else "optional", 17, col).move_to([6.45, y, 0], aligned_edge=RIGHT)
            heads.add(VGroup(h, d))
            kinds.add(k)
        self.say("The map starts as five empty headings. Two are core: a roadmap of what the context contains and "
                 "where, and an understanding of what it's about.", wait=0,
                 anims=[FadeIn(panel), FadeIn(ptitle)])
        self.play(LaggedStart(*[FadeIn(heads[i], shift=0.1 * RIGHT) for i in (0, 1)], lag_ratio=0.5),
                  FadeIn(kinds[0]), FadeIn(kinds[1]), run_time=1.2)
        self.say("Three more are filled as needed: exact domain constants, a parsing schema for the format, and "
                 "reusable results the agent has already computed.", wait=0,
                 anims=[LaggedStart(*[FadeIn(heads[i], shift=0.1 * RIGHT) for i in (2, 3, 4)], lag_ratio=0.4)])
        self.play(LaggedStart(*[FadeIn(kinds[i]) for i in (2, 3, 4)], lag_ratio=0.3), run_time=0.9)

        # Fig. 4: the map after one query (abridged).
        def entry(lines, y0, idt):
            g = VGroup()
            for i, s in enumerate(lines):
                t = mono(s, 15, INK, t2c={idt: C_MAP}, t2w={idt: BOLD})
                g.add(t.move_to([-6.25, y0 - i * 0.3, 0], aligned_edge=LEFT))
            return g

        cr = entry(["[cr-00001] Single text block (~38k chars) containing a dataset of 388 general-knowledge "
                    "questions.",
                    "Layout: (1) header: each answer fits one of six labels; (2) 388 records, each on its own line, of",
                    "the form `Date: <Month DD, YYYY> || User: <id> || Instance: <question text>?`; (3) closing "
                    "recap."], 2.58, "[cr-00001]")
        cu = entry(["[cu-00003] Six answer-type labels, used as mutually exclusive categories: 'human being',",
                    "'description and abstract concept', 'abbreviation', 'location', 'numeric value', and 'entity'."],
                   1.18, "[cu-00003]")
        rr = entry(["[rr-00006] human being: 62; description and abstract concept: 80; abbreviation: 28; location: 70;",
                    "numeric value: 56; entity: 92."], -0.82, "[rr-00006]")
        fig = tag("the paper's Fig. 4, abridged: a map PEEK built after one query", 16)
        fig.move_to([6.45, -1.42, 0], aligned_edge=RIGHT)
        self.say("Here's a real map after a single query. A roadmap entry records the layout: one text block, 388 "
                 "records, one per line, in a fixed format.", wait=0, anims=[FadeIn(fig)])
        self.play(LaggedStart(*[FadeIn(t, shift=0.05 * RIGHT) for t in cr], lag_ratio=0.5), run_time=1.8)
        self.say("An understanding entry lists the six labels, and a results entry stores how many records carry each "
                 "one.", wait=0, anims=[LaggedStart(*[FadeIn(t, shift=0.05 * RIGHT) for t in cu], lag_ratio=0.5)])
        self.play(LaggedStart(*[FadeIn(t, shift=0.05 * RIGHT) for t in rr], lag_ratio=0.5), run_time=1.2)

        bud = VGroup(txt("budget:", 19, INK, weight=BOLD), txt("B = 1,024 tokens, fixed for every query and context",
                                                               19, INK)).arrange(RIGHT, buff=0.15)
        bud.move_to([-6.4, -1.75, 0], aligned_edge=LEFT)
        kv = tag("not a KV cache: the map is text the agent reads, not the model's internal states", 17)
        kv.move_to([-6.4, -2.25, 0], aligned_edge=LEFT)
        self.say("The whole map has a fixed budget of 1,024 tokens, whatever the size of the context. And it isn't a KV "
                 "cache: it stores curated meaning, as text.", wait=0, anims=[FadeIn(bud, shift=0.1 * UP)])
        self.play(FadeIn(kv), Circumscribe(panel, color=C_MAP, buff=0.05), run_time=1.3)
        self.clear_all()


# --------------------------------------------------------------------------
# P04: the cache policy (Algorithm 1)
# --------------------------------------------------------------------------
class P04_Policy(Explainer):
    TITLE = "Keeping the map: three modules"

    def construct(self):
        qs = VGroup(*[chip(s, C_AGENT, size=17) for s in ("Q1", "Q2", "Q3", "Q4", "Q5", "…", "Qn")])
        qs.arrange(RIGHT, buff=0.12).move_to([-4.15, 3.45, 0])
        seg_sys = chip("system", SOFT, size=19)
        seg_map = chip("map", C_MAP, size=19, bold=True, fill_op=0.18)
        seg_q = chip("Q1", C_AGENT, size=19)
        prompt = VGroup(seg_sys, seg_map, seg_q).arrange(RIGHT, buff=0.08).move_to([-3.95, 2.4, 0])
        ptl = txt("prompt", 18, SOFT).next_to(prompt, LEFT, buff=0.18)
        agent = model_box("agent", C_AGENT, w=2.2, h=0.85, size=24, sub="here, an RLM", sub_size=16)
        agent.move_to([-0.7, 2.4, 0])
        a_pa = arrow(prompt.get_right(), agent[0].get_left(), SOFT, buff=0.08)
        ctx = rbox(2.0, 1.3, SOFT, fill=BG, fill_op=1.0, sw=2).move_to([-0.7, 0.55, 0])
        ctx_l = doc(n=7, w=1.6, lh=0.16, seed=7, color=FAINT, sw=3).move_to(ctx).align_to(ctx, LEFT).shift(RIGHT * 0.2)
        ctx_t = txt("context C", 19, SOFT).next_to(ctx, LEFT, buff=0.2)
        a_ac = DoubleArrow(agent[0].get_bottom(), ctx.get_top(), buff=0.06, color=C_AGENT, stroke_width=3,
                           tip_length=0.15)
        self.say("PEEK wraps an existing agent. For each query, the agent runs as usual, with the current context map "
                 "prepended to its prompt.", wait=0,
                 anims=[FadeIn(qs), FadeIn(prompt), FadeIn(ptl), FadeIn(agent), FadeIn(ctx), FadeIn(ctx_l),
                        FadeIn(ctx_t)])
        self.play(Indicate(qs[0], color=C_AGENT), Indicate(seg_q, color=C_AGENT), run_time=0.8)
        self.play(GrowArrow(a_pa), GrowFromCenter(a_ac), run_time=0.8)

        # The trajectory.
        traj = rbox(3.7, 2.45, SOFT, fill=BG, fill_op=1.0, sw=2).move_to([4.7, 2.275, 0])
        traj_t = tab_label(traj, "trajectory", INK, size=19)
        tl = [("1  print(context[:2000])", C_ORIENT), ("2  find the record format", C_ORIENT),
              ("3  count lines and labels", C_ORIENT), ("4  classify with sub-calls", C_AGENT),
              ("5  aggregate the counts", C_AGENT), ("   …", SOFT), ("N  FINAL(answer)", C_GOOD)]
        lines = VGroup(*[mono(s, 14, c) for s, c in tl]).arrange(DOWN, buff=0.11, aligned_edge=LEFT)
        lines.move_to(traj).shift(DOWN * 0.08).align_to(traj, LEFT).shift(RIGHT * 0.25)
        a_at = arrow(agent[0].get_right(), [traj.get_left()[0], 2.4, 0], SOFT, buff=0.08)
        tnote = tag("illustrative", 15).next_to(traj, DOWN, buff=0.1).align_to(traj, RIGHT)
        self.say("The run leaves a trajectory: every reasoning step, tool call and observation, ending with the "
                 "answer. That trajectory is what PEEK learns from.", wait=0,
                 anims=[GrowArrow(a_at), FadeIn(traj), FadeIn(traj_t), FadeIn(tnote)])
        self.play(LaggedStart(*[FadeIn(t, shift=0.05 * DOWN) for t in lines], lag_ratio=0.35), run_time=2.0)

        # The cache policy: Distiller -> Cartographer -> Evictor.
        pol = dashed_box(9.95, 2.1, C_MAP, sw=2.5).move_to([1.625, -1.45, 0])
        pol_t = tab_label(pol, "PEEK cache policy", C_MAP, size=20)
        dist = model_box("Distiller", C_DIST, w=2.4, h=0.72, size=23).move_to([4.75, -1.15, 0])
        cart = model_box("Cartographer", C_CART, w=2.4, h=0.72, size=23).move_to([1.45, -1.15, 0])
        evic = model_box("Evictor", C_EVICT, w=2.4, h=0.72, size=23).move_to([-1.85, -1.15, 0])
        d_out = VGroup(txt("diagnosis · item tags", 16, C_DIST), txt("cache candidates", 16, C_DIST))
        d_out.arrange(DOWN, buff=0.05).next_to(dist, DOWN, buff=0.14)
        c_out = VGroup(mono("ADD · REPLACE · DELETE", 15, C_CART, weight=BOLD),
                       txt("on items with stable IDs", 16, C_CART)).arrange(DOWN, buff=0.06)
        c_out.next_to(cart, DOWN, buff=0.14)
        e_out = VGroup(txt("keep the map", 16, C_EVICT), txt("within B tokens", 16, C_EVICT)).arrange(DOWN, buff=0.05)
        e_out.next_to(evic, DOWN, buff=0.14)
        a_td = arrow([4.75, traj.get_bottom()[1], 0], dist[0].get_top(), C_DIST, buff=0.06)
        a_dc = arrow(dist[0].get_left(), cart[0].get_right(), C_CART, buff=0.06)
        a_ce = arrow(cart[0].get_left(), evic[0].get_right(), C_EVICT, buff=0.06)
        mx = seg_map.get_center()[0]
        back = elbow_arrow([evic[0].get_left() + LEFT * 0.04, [mx, -1.15, 0], [mx, seg_map.get_bottom()[1] - 0.05, 0]],
                           C_MAP, sw=3.5)
        back_t = VGroup(txt("updated", 18, C_MAP), txt("map", 18, C_MAP)).arrange(DOWN, buff=0.04)
        back_t.move_to([mx - 0.62, 0.45, 0])

        self.say("First, the Distiller reads the trajectory and the current map. It diagnoses where the iterations "
                 "went, tags each map item, and proposes candidates.", wait=0,
                 anims=[Create(pol), FadeIn(pol_t), FadeIn(dist), GrowArrow(a_td)])
        self.play(FadeIn(d_out, shift=0.05 * DOWN), run_time=0.8)
        self.say("Next, the Cartographer turns the candidates into small edits, to add, replace or delete items with "
                 "stable IDs, skipping duplicates.", wait=0, anims=[GrowArrow(a_dc), FadeIn(cart)])
        self.play(FadeIn(c_out, shift=0.05 * DOWN), run_time=0.8)
        self.say("Last, the Evictor enforces the budget: if the map runs over, the lowest-scoring items go first, with "
                 "older ones breaking ties.", wait=0, anims=[GrowArrow(a_ce), FadeIn(evic)])
        self.play(FadeIn(e_out, shift=0.05 * DOWN), run_time=0.7)
        self.play(Create(back), FadeIn(back_t), run_time=1.3)
        pk = Square(0.16, stroke_width=0).set_fill(C_MAP, 1).move_to(dist)
        path = VMobject().set_points_as_corners([dist.get_center(), cart.get_center(), evic.get_center(),
                                                 [mx, -1.15, 0], [mx, seg_map.get_bottom()[1], 0]])
        self.play(MoveAlongPath(pk, path), run_time=1.6, rate_func=linear)
        self.play(FadeOut(pk), Flash(seg_map, color=C_MAP, flash_radius=0.45), run_time=0.6)

        # No ground truth; updates only for the first m queries.
        gt = chip("ground truth", SOFT, size=17).move_to([3.0, 0.2, 0])
        gt_x = Line(gt.get_left() + RIGHT * 0.08, gt.get_right() + LEFT * 0.08, color=C_BAD, stroke_width=4)
        gt_n = txt("not needed", 16, C_BAD).next_to(gt, LEFT, buff=0.15)
        frozen = VGroup(*[qs[i] for i in range(4, 7)])
        upd = VGroup(*[qs[i] for i in range(4)])
        fz = txt("first m queries: update; then frozen", 17, SOFT)
        fz.next_to(qs, RIGHT, buff=0.3)
        lock = lock_icon(0.8, C_MAP).next_to(seg_map, UP, buff=0.08)
        self.say("The Distiller needs no ground truth, only the trajectory. And updates can stop after a few queries; "
                 "the main results update on four or fewer.", wait=0, anims=[FadeIn(gt), FadeIn(gt_n), Create(gt_x)])
        self.play(upd.animate.set_color(C_MAP), frozen.animate.fade(0.55), FadeIn(fz), run_time=1.0)
        self.play(FadeIn(lock, shift=0.1 * DOWN), run_time=0.6)
        self.clear_all()


# --------------------------------------------------------------------------
# P05: what goes in the map (Sec. 3.2; Appendix E.3-E.4)
# --------------------------------------------------------------------------
class P05_Litmus(Explainer):
    TITLE = "Cache understanding, not answers"

    def construct(self):
        X0, STEP, W = -3.78, 0.64, 0.52
        strip = VGroup(*[block(C_ORIENT if k < 5 else C_AGENT).move_to([X0 + W / 2 + k * STEP, 2.6, 0])
                         for k in range(12)])
        lab = txt("one run", 20, SOFT).next_to(strip, LEFT, buff=0.3)
        self.say("What deserves a place in the map? The Distiller's instructions split the agent's work into two "
                 "kinds.", wait=0, anims=[FadeIn(lab)])
        self.play(LaggedStart(*[FadeIn(b, scale=0.6) for b in strip], lag_ratio=0.15), run_time=1.8)

        br_o = Brace(strip[:5], DOWN, buff=0.08, color=C_ORIENT)
        lo = VGroup(txt("orientation work", 20, C_ORIENT, weight=BOLD), txt("helps with any question", 18, SOFT))
        lo.arrange(DOWN, buff=0.06).next_to(br_o, DOWN, buff=0.06)
        br_q = Brace(strip[5:], DOWN, buff=0.08, color=C_AGENT)
        lq = VGroup(txt("question-specific work", 20, C_AGENT, weight=BOLD), txt("rarely transfers", 18, SOFT))
        lq.arrange(DOWN, buff=0.06).next_to(br_q, DOWN, buff=0.06)
        self.say("Orientation work, figuring out what the context is and how it's organized, helps with any question. "
                 "Question-specific work rarely transfers.", wait=0, anims=[GrowFromCenter(br_o), FadeIn(lo)])
        self.wait(2.8)
        self.play(GrowFromCenter(br_q), FadeIn(lq), run_time=0.8)

        # The litmus test (Distiller prompt, Appendix E.3).
        q = VGroup(txt("“Would a future agent asking a completely different question", 26, INK, slant=ITALIC),
                   txt("about this context benefit from knowing this?”", 26, INK, slant=ITALIC))
        q.arrange(DOWN, buff=0.14)
        lbox = rbox(q.width + 0.8, q.height + 0.6, C_DIST, fill_op=0.06).move_to([0, 0.2, 0])
        q.move_to(lbox)
        ltab = tab_label(lbox, "the litmus test, from the Distiller's prompt", C_DIST, size=19)
        litmus = VGroup(lbox, q, ltab)
        self.say("So every candidate faces one test: would a future agent, asking a completely different question "
                 "about this context, benefit from knowing this?", wait=0, anims=[FadeIn(lbox), FadeIn(ltab)])
        self.play(Write(q), run_time=2.4)

        # Sorting candidates.
        self.hold()
        self.play(FadeOut(VGroup(strip, lab, br_o, lo, br_q, lq)), litmus.animate.scale(0.8).move_to([0, 2.55, 0]),
                  run_time=0.9)
        hk = VGroup(check(ORIGIN, C_GOOD, s=0.16), txt("cache it", 22, C_GOOD, weight=BOLD)).arrange(RIGHT, buff=0.2)
        hk.move_to([-3.4, 1.35, 0])
        hr = VGroup(cross(ORIGIN, C_BAD, s=0.13), txt("don't cache it", 22, C_BAD, weight=BOLD))
        hr.arrange(RIGHT, buff=0.2).move_to([3.4, 1.35, 0])

        def card(s, color, x, y):
            b = rbox(6.1, 0.6, color, fill_op=0.07, r=0.1, sw=2).move_to([x, y, 0])
            return VGroup(b, txt(s, 18, INK).move_to(b))

        keep = [card("layout: one text block, 388 records, one per line", C_GOOD, -3.4, 0.6),
                card("the six mutually exclusive answer-type labels", C_GOOD, -3.4, -0.15),
                card("label counts: human being 62, …, entity 92", C_GOOD, -3.4, -0.9)]
        rej = [card("this question's final answer, verbatim", C_BAD, 3.4, 0.6),
               card("a pasted block of 40 raw records", C_BAD, 3.4, -0.15),
               card("advice: “always double-check counts with a regex”", C_BAD, 3.4, -0.9)]
        note = tag("illustrative candidates; the rules are from the Distiller and Cartographer prompts (Appendix E)",
                   16).move_to([0, -1.6, 0])
        self.say("The layout, the label set and shared counts pass. One question's answer, raw data dumps and advice "
                 "like 'always do X' don't.", wait=0, anims=[FadeIn(hk), FadeIn(hr), FadeIn(note)])
        for c in keep:
            self.play(FadeIn(c, shift=0.15 * RIGHT), run_time=0.6)
        for c in rej:
            self.play(FadeIn(c, shift=0.15 * LEFT), run_time=0.6)

        # Item tags, scores and eviction.
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)
        TAGS = {"H": ("helpful", C_GOOD), "N": ("neutral", C_BASE), "X": ("harmful", C_BAD), "S": ("stale", C_CART)}
        legend = VGroup(*[VGroup(Square(0.22, stroke_width=0).set_fill(TAGS[k][1], 0.9), txt(TAGS[k][0], 18, TAGS[k][1]))
                          .arrange(RIGHT, buff=0.1) for k in "HNXS"]).arrange(RIGHT, buff=0.45)
        leg = VGroup(txt("Distiller tags:", 18, SOFT), legend).arrange(RIGHT, buff=0.3).move_to([0, 3.45, 0])
        ITEMS = [("[cr-00001]", "layout: one text block, 388 records, one per line", "HHN", 0.85),
                 ("[cu-00003]", "the six mutually exclusive answer-type labels", "HNH", 0.75),
                 ("[ps-00004]", "fields within a record are separated by ' || '", "NHN", 0.5),
                 ("[rr-00006]", "how many records carry each label", "HHH", 1.0),
                 ("[rr-00002]", "an early, partial count of one label", "NXS", 0.12)]
        ys = [2.4, 1.85, 1.3, 0.75, 0.2]
        hdr = VGroup(txt("map item", 18, SOFT).move_to([-6.4, 2.95, 0], aligned_edge=LEFT),
                     txt("last 3 runs", 18, SOFT).move_to([1.75, 2.95, 0]),
                     txt("score", 18, SOFT).move_to([2.8, 2.95, 0], aligned_edge=LEFT))
        heads, sqs, bars = VGroup(), VGroup(), VGroup()
        for (iid, desc, tags, sc), y in zip(ITEMS, ys):
            a = mono(iid, 15, C_MAP, weight=BOLD).move_to([-6.4, y, 0], aligned_edge=LEFT)
            d = txt(desc, 18, INK).move_to([-4.95, y, 0], aligned_edge=LEFT)
            heads.add(VGroup(a, d))
            sqs.add(VGroup(*[Square(0.26, stroke_width=0).set_fill(TAGS[k][1], 0.9).move_to([1.35 + 0.4 * j, y, 0])
                             for j, k in enumerate(tags)]))
            bars.add(Rectangle(width=3.4 * sc, height=0.26, stroke_width=0)
                     .set_fill(C_MAP if sc > 0.3 else C_BAD, 0.75).move_to([2.8, y, 0], aligned_edge=LEFT))
        sep = VGroup(*[Line([-6.5, y - 0.275, 0], [6.4, y - 0.275, 0], color=FAINT, stroke_width=1) for y in ys[:-1]])
        ill = tag("illustrative tags and scores: the paper doesn't give the scoring rule", 16)
        ill.move_to([6.4, -0.2, 0], aligned_edge=RIGHT)
        self.say("Each run also tags the existing items: helpful, harmful, neutral or stale. The tags add up to a "
                 "score for every item.", wait=0, anims=[FadeIn(leg), FadeIn(hdr), FadeIn(heads), FadeIn(sep)])
        for j in range(3):
            self.play(LaggedStart(*[FadeIn(s[j], scale=0.5) for s in sqs], lag_ratio=0.12), run_time=0.7)
        self.play(LaggedStart(*[GrowFromEdge(b, LEFT) for b in bars], lag_ratio=0.15), FadeIn(ill), run_time=1.2)

        # Over budget: the lowest score goes first.
        XM, SC, YM = -4.95, 5.4, -0.85
        mlab = txt("map size", 18, SOFT).move_to([-6.4, YM, 0], aligned_edge=LEFT)
        fill = Rectangle(width=SC * 0.93, height=0.3, stroke_width=0).set_fill(C_MAP, 0.55)
        fill.move_to([XM, YM, 0], aligned_edge=LEFT)
        bl = DashedLine([XM + SC, YM - 0.24, 0], [XM + SC, YM + 0.24, 0], color=C_EVICT, stroke_width=3,
                        dash_length=0.06)
        btxt = txt("B = 1,024 tokens", 17, C_EVICT).next_to(bl, UP, buff=0.06)
        new = VGroup(mono("ADD [ps-00009]", 15, C_CART, weight=BOLD))
        newb = rbox(new.width + 0.3, 0.45, C_CART, fill_op=0.1, r=0.08, sw=2).move_to([3.9, YM, 0])
        new.move_to(newb)
        newc = VGroup(newb, new)
        self.say("When the map runs over budget, low scores go first. By section, parsing notes go first, then "
                 "results, then constants; the roadmap and understanding are protected until last.", wait=0,
                 anims=[FadeIn(mlab), FadeIn(fill), Create(bl), FadeIn(btxt)])
        self.play(FadeIn(newc, shift=0.2 * LEFT), run_time=0.6)
        fill2 = Rectangle(width=SC * 1.08, height=0.3, stroke_width=0).set_fill(C_EVICT, 0.55)
        fill2.move_to([XM, YM, 0], aligned_edge=LEFT)
        self.play(Transform(fill, fill2), run_time=0.7)
        row5 = VGroup(heads[4], sqs[4], bars[4])
        x5 = cross([-5.75, ys[4], 0], C_EVICT, s=0.16, sw=5)
        self.play(Indicate(row5, color=C_EVICT, scale_factor=1.03), Create(x5), run_time=0.8)
        fill3 = Rectangle(width=SC * 0.97, height=0.3, stroke_width=0).set_fill(C_MAP, 0.55)
        fill3.move_to([XM, YM, 0], aligned_edge=LEFT)
        self.play(FadeOut(row5), FadeOut(x5), Transform(fill, fill3), run_time=0.7)
        nrow = VGroup(mono("[ps-00009]", 15, C_MAP, weight=BOLD).move_to([-6.4, ys[4], 0], aligned_edge=LEFT),
                      txt("each record begins with Date: <Month DD, YYYY>", 18, INK)
                      .move_to([-4.95, ys[4], 0], aligned_edge=LEFT),
                      txt("new", 16, SOFT, slant=ITALIC).move_to([1.75, ys[4], 0]))
        self.play(ReplacementTransform(newc, nrow), run_time=0.9)

        order = VGroup(chip("PARSING SCHEMA", C_EVICT, 15, font="mono"),
                       chip("REUSABLE RESULTS", C_EVICT, 15, font="mono"),
                       chip("DOMAIN CONSTANTS", C_EVICT, 15, font="mono"),
                       chip("ROADMAP · UNDERSTANDING", C_MAP, 15, font="mono")).arrange(RIGHT, buff=0.55)
        order.move_to([0, -1.75, 0])
        arrs = VGroup(*[arrow(order[k].get_right(), order[k + 1].get_left(), SOFT, sw=2.5, buff=0.08, tip=0.14)
                        for k in range(3)])
        o_t = txt("eviction order, by section", 18, SOFT).move_to([0, -1.3, 0])
        o_f = txt("evicted first", 17, C_EVICT).next_to(order[0], DOWN, buff=0.1)
        o_l = txt("protected until last", 17, C_MAP).next_to(order[3], DOWN, buff=0.1)
        self.play(FadeIn(o_t), LaggedStart(*[FadeIn(c) for c in order], lag_ratio=0.3),
                  LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.3), run_time=1.6)
        self.play(FadeIn(o_f), FadeIn(o_l), run_time=0.6)
        self.clear_all()


# --------------------------------------------------------------------------
# P06: things the authors tried that did not work (Appendix B.2)
# --------------------------------------------------------------------------
class P06_WhatElse(Explainer):
    TITLE = "What else could go in the map?"

    def construct(self):
        X0, S = 0.0, 0.16
        ys = [2.3, 1.48, 0.66, -0.16, -0.98]
        ROWS = [("the first 1,024 tokens", "a raw prefix of the context", 0.73),
                ("retrieval by current sub-goal", "hurts badly on some contexts", 4.92),
                ("retrieved playbook chunks", "top 4 chunks of an ACE-style playbook", 0.73),
                ("per-step feedback rewrites", "the map replaced after every step", -14.86),
                ("behavioral instructions", "“do not take shortcuts”, at a higher cost", 5.65)]
        zero = Line([X0, 2.75, 0], [X0, -1.3, 0], color=INK, stroke_width=2)
        axl = txt("average gain over the plain RLM, in points", 18, SOFT).move_to([0.9, 3.2, 0])
        px = X0 + 28.2 * S
        pl = DashedLine([px, 2.75, 0], [px, -1.3, 0], color=C_MAP, stroke_width=2.5, dash_length=0.1)
        plab = txt("PEEK: +28.2", 19, C_MAP, weight=BOLD).next_to(pl, UP, buff=0.1)
        note = tag("the five ideas: Appendix B.2, on a subset of OOLONG; PEEK's line: its Table 1 average, for scale",
                   16).move_to([0, -1.6, 0])
        self.say("What else could fill a small slot in the prompt? The authors tried several ideas before this "
                 "design, and the failures are instructive.", wait=0, anims=[Create(zero), FadeIn(axl)])
        self.play(Create(pl), FadeIn(plab), FadeIn(note), run_time=1.0)

        def row(i):
            name, sub, v = ROWS[i]
            y = ys[i]
            neg = v < 0
            a = txt(name, 19, C_BAD if neg else INK).move_to([-2.75, y + 0.13, 0], aligned_edge=RIGHT)
            b = txt(sub, 15, SOFT, slant=ITALIC).move_to([-2.75, y - 0.19, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=abs(v) * S, height=0.34, stroke_width=0).set_fill(C_BAD if neg else C_BASE, 0.85)
            bar.move_to([X0, y, 0], aligned_edge=RIGHT if neg else LEFT)
            if neg:
                val = txt(f"−{abs(v):.2f}", 18, WHITE, weight=BOLD).move_to(bar)
            else:
                val = txt(f"+{v:.2f}", 18, SOFT).next_to(bar, RIGHT, buff=0.1)
            self.play(FadeIn(a), FadeIn(b), run_time=0.5)
            self.play(GrowFromEdge(bar, RIGHT if neg else LEFT), run_time=0.7)
            self.play(FadeIn(val), run_time=0.4)

        lines = ["Simply including the first 1,024 tokens of the context barely helps. The opening of a long document "
                 "rarely describes the whole thing.",
                 "Retrieving chunks for the agent's current sub-goal helps a little, but on some contexts the scattered "
                 "fragments hurt.",
                 "Retrieving pieces of an evolving strategy playbook adds almost nothing: it holds task strategies, not "
                 "knowledge of the context.",
                 "Rewriting the map with fresh feedback after every step backfires, at minus 15 points: there's no "
                 "stable orientation left to rely on."]
        for i, line in enumerate(lines):
            self.say(line, wait=0)
            row(i)
        self.say("Behavioral nudges like 'do not take shortcuts' help modestly, at a higher cost. What works is "
                 "compact, structured and persistent.", wait=0)
        row(4)
        works = VGroup(txt("what works:", 20, SOFT),
                       *[chip(s, C_MAP, size=21, bold=True, fill_op=0.12) for s in ("compact", "structured", "persistent")])
        works.arrange(RIGHT, buff=0.3).move_to([0, -2.2, 0])
        self.play(LaggedStart(*[FadeIn(w, shift=0.1 * UP) for w in works], lag_ratio=0.3), run_time=1.2)
        self.clear_all()


# --------------------------------------------------------------------------
# P07: the test bench (Sec. 4.1-4.2, Appendix G)
# --------------------------------------------------------------------------
class P07_Setup(Explainer):
    TITLE = "The test bench"

    def construct(self):
        panel = rbox(5.6, 2.9, C_AGENT, fill_op=0.04).move_to([-3.8, 1.65, 0])
        ptab = tab_label(panel, "the agent: a recursive language model", C_AGENT, size=19)
        root = VGroup(txt("root model:", 19, SOFT), txt("GPT-5-mini", 19, INK, weight=BOLD)).arrange(RIGHT, buff=0.15)
        root.move_to(panel.get_top() + DOWN * 0.45)
        self.say("The tests run PEEK on top of a recursive language model, the agent from an earlier video in this "
                 "series, with GPT-5-mini as the model.", wait=0, anims=[FadeIn(panel), FadeIn(ptab)])
        self.play(FadeIn(root, shift=0.1 * DOWN), run_time=0.7)

        code = VGroup(*[mono(s, 15, c) for s, c in [
            ("context = <the long input>", SOFT),
            (">>> print(context[:2000])", INK),
            (">>> llm_query(chunk)", INK),
            (">>> FINAL(answer)", C_GOOD)]]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        cb = rbox(code.width + 0.4, code.height + 0.3, CODE_EDGE, fill=CODE_BG, fill_op=1.0, r=0.08, sw=1.5)
        cb.next_to(root, DOWN, buff=0.3)
        code.move_to(cb)
        repl = tab_label(cb, "Python REPL", SOFT, size=15, bold=False)
        lim = txt("up to 30 iterations per query", 18, SOFT).next_to(cb, DOWN, buff=0.12)
        self.say("The RLM keeps the long context as a variable in a Python REPL, and writes code to explore it, for up "
                 "to 30 iterations per query.", wait=0, anims=[FadeIn(cb), FadeIn(repl)])
        self.play(LaggedStart(*[FadeIn(t, shift=0.05 * RIGHT) for t in code], lag_ratio=0.4), run_time=2.0)
        self.play(FadeIn(lim), run_time=0.5)

        def bench(title, sub, lines, y, extra=None):
            b = rbox(6.0, 2.05, INK, fill_op=0.03, sw=2).move_to([3.6, y, 0])
            head = VGroup(txt(title, 24, INK, weight=BOLD), txt(sub, 18, SOFT, slant=ITALIC))
            head.arrange(RIGHT, buff=0.25, aligned_edge=DOWN)
            body = VGroup(*[txt(s, 18, INK) for s in lines])
            if extra is not None:
                body.add(extra)
            body.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
            g = VGroup(head, body).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
            g.move_to(b).align_to(b, LEFT).shift(RIGHT * 0.25)
            return VGroup(b, g)

        sc = VGroup(txt("numeric answers score", 18, INK), tex(r"0.75^{\,|y-\hat{y}|}", 26)).arrange(RIGHT, buff=0.12)
        oo = bench("OOLONG", "reasoning and aggregation",
                   ["e.g. count or compare labels across many records",
                    "3 hardest splits: TREC-coarse, AGNews, Yahoo"], 2.05, extra=sc)
        self.say("OOLONG asks questions that aggregate over long inputs, like counting labels across hundreds of "
                 "records. The paper uses its three hardest splits.", wait=0, anims=[FadeIn(oo, shift=0.1 * LEFT)])
        self.wait(0.5)

        cl = bench("CL-bench", "context learning",
                   ["learn from the context, then apply it:", "domain knowledge, rule systems, procedures, laws",
                    "up to 12 tasks per context", "scored by solving rate and rubric accuracy"], -0.15)
        both = txt("in both, many tasks query the same long context", 18, C_MAP, slant=ITALIC).move_to([3.6, -1.5, 0])
        self.say("CL-bench asks the agent to learn something new from the context, such as a rule system or a "
                 "procedure, and apply it to up to 12 tasks.", wait=0, anims=[FadeIn(cl, shift=0.1 * LEFT)])
        self.wait(1.5)
        self.play(FadeIn(both), run_time=0.7)

        bh = txt("baselines, all on the same RLM", 19, INK, weight=BOLD).move_to([-3.8, -0.25, 0])
        BL = [("shared chat", C_CHAT, "one continuing conversation"), ("RAG", C_RAG, "top-k retrieved chunks"),
              ("compaction agent", C_COMP, "MemAgent's rolling summaries"),
              ("ACE", C_ACE, "an evolving strategy playbook\ncapped at 1,024 tokens too")]
        pos = [(-5.15, -0.75), (-2.3, -0.75), (-5.15, -1.65), (-2.3, -1.65)]
        bls = VGroup()
        for (name, col, sub), (x, y) in zip(BL, pos):
            c = chip(name, col, size=19, bold=True).move_to([x, y, 0])
            s = VGroup(*[txt(t, 15, SOFT, slant=ITALIC) for t in sub.split("\n")]).arrange(DOWN, buff=0.06)
            s.next_to(c, DOWN, buff=0.1)
            bls.add(VGroup(c, s))
        self.say("The baselines all run on the same RLM: a shared chat, RAG, a compaction agent, and ACE, the leading "
                 "prompt-learning method, whose prompt caps its playbook at the same 1,024 tokens.", wait=0,
                 anims=[FadeIn(bh)])
        self.play(LaggedStart(*[FadeIn(b, shift=0.1 * UP) for b in bls], lag_ratio=0.35), run_time=1.8)
        self.clear_all()


# --------------------------------------------------------------------------
# P08: main results (Table 1)
# --------------------------------------------------------------------------
T1 = {"TREC-coarse": [30.3, 32.0, 36.6, 42.0, 48.8, 58.1], "AGNews": [46.5, 49.6, 63.1, 49.5, 61.6, 69.4],
      "Yahoo Topics": [23.0, 23.0, 29.0, 30.0, 42.0, 57.0], "solving rate": [14.0, 12.0, 14.0, 20.0, 20.0, 26.0],
      "rubric accuracy": [54.5, 51.3, 55.6, 54.6, 53.5, 63.4]}


class P08_Results(Explainer):
    TITLE = "Results"

    def construct(self):
        XL, XR, V0, V1 = -3.2, 6.4, 10.0, 70.0

        def X(v):
            return XL + (v - V0) / (V1 - V0) * (XR - XL)

        keys = list(T1)
        ys = [2.3, 1.5, 0.7, -0.45, -1.25]
        YA = -1.8
        axis = Line([XL, YA, 0], [XR, YA, 0], color=INK, stroke_width=2)
        ticks = VGroup(*[Line([X(v), YA, 0], [X(v), YA - 0.08, 0], color=INK, stroke_width=2) for v in range(10, 71, 10)])
        tls = VGroup(*[txt(str(v), 16, SOFT).move_to([X(v), YA - 0.27, 0]) for v in range(10, 71, 10)])
        unit = txt("score (%)", 16, SOFT).move_to([X(40), YA - 0.6, 0])
        grid = VGroup(*[DashedLine([X(v), YA, 0], [X(v), 2.7, 0], color=FAINT, stroke_width=1, dash_length=0.06)
                        for v in range(10, 71, 10)])
        rowl = VGroup(*[Line([XL, y, 0], [XR, y, 0], color=FAINT, stroke_width=1) for y in ys])
        sepl = Line([-6.6, 0.12, 0], [XR, 0.12, 0], color=FAINT, stroke_width=1.5)
        labs = VGroup(*[txt(k, 20, INK).move_to([-3.45, y, 0], aligned_edge=RIGHT) for k, y in zip(keys, ys)])
        g1 = txt("OOLONG", 20, SOFT, weight=BOLD).rotate(PI / 2).move_to([-6.4, 1.5, 0])
        g2 = txt("CL-bench", 20, SOFT, weight=BOLD).rotate(PI / 2).move_to([-6.4, -0.85, 0])
        leg = VGroup(*[VGroup(mk(m, c, 0.24 if m != "*" else 0.32), txt(n, 18, INK)).arrange(RIGHT, buff=0.1)
                       for n, c, m in METHODS]).arrange(RIGHT, buff=0.42).move_to([0, 3.3, 0])

        # Markers, nudged up or down where two values nearly coincide.
        dots = [[None] * 6 for _ in keys]
        for r, k in enumerate(keys):
            vals = T1[k]
            offs, placed = [0.0] * 6, []
            for i in sorted(range(6), key=lambda i: vals[i]):
                for o in (0.0, 0.17, -0.17, 0.34, -0.34):
                    if all(abs(X(vals[i]) - X(vals[j])) > 0.3 or abs(o - offs[j]) > 0.2 for j in placed):
                        offs[i] = o
                        break
                placed.append(i)
            for i, (n, c, m) in enumerate(METHODS):
                dots[r][i] = mk(m, c, 0.34 if m == "*" else 0.24).move_to([X(vals[i]), ys[r] + offs[i], 0])

        def col(i):
            return VGroup(*[dots[r][i] for r in range(5)])

        self.say("Here's every method on every benchmark, with GPT-5-mini. Gray is the plain RLM; each baseline adds "
                 "one way of carrying knowledge across queries.", wait=0,
                 anims=[FadeIn(grid), FadeIn(rowl), FadeIn(sepl), Create(axis), FadeIn(ticks), FadeIn(tls),
                        FadeIn(unit), FadeIn(labs), FadeIn(g1), FadeIn(g2), FadeIn(leg)])
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in col(0)], lag_ratio=0.15), run_time=1.0)
        self.play(LaggedStart(*[LaggedStart(*[FadeIn(d, scale=0.5) for d in col(i)], lag_ratio=0.1)
                                for i in range(1, 5)], lag_ratio=0.3), run_time=2.4)

        def val(r, i, color=None, below=False):
            t = txt(f"{T1[keys[r]][i]:.1f}", 16, color or METHODS[i][1], weight=BOLD)
            return t.next_to(dots[r][i], DOWN if below else UP, buff=0.06)

        v2 = VGroup(val(0, 4), val(0, 5), val(2, 4), val(2, 5))
        self.say("PEEK, the green star, is best on every row: 58.1 on TREC-coarse against 48.8 for ACE, and 57.0 on "
                 "Yahoo against 42.0.", wait=0,
                 anims=[LaggedStart(*[GrowFromCenter(d) for d in col(5)], lag_ratio=0.15)])
        self.play(Indicate(col(5), color=C_MAP, scale_factor=1.3), run_time=1.0)
        self.play(FadeIn(v2[:2]), run_time=0.5)
        self.wait(1.5)
        self.play(FadeIn(v2[2:]), run_time=0.5)

        others = VGroup(*[dots[r][i] for r in range(5) for i in range(6) if not (r == 2 and i in (0, 5))])
        a_y = arrow(dots[2][0].get_right(), dots[2][5].get_left(), C_MAP, sw=4, buff=0.08)
        g_y = txt("+34.0 points", 18, C_MAP, weight=BOLD).next_to(a_y, UP, buff=0.12)
        l_y = val(2, 0, color=SOFT, below=True)
        self.say("The paper's percentages are percentage points. On Yahoo Topics the plain RLM scores 23.0, and PEEK "
                 "adds 34 points.", wait=0, anims=[FadeOut(v2), others.animate.set_opacity(0.2)])
        self.play(FadeIn(l_y), GrowArrow(a_y), run_time=1.0)
        self.play(FadeIn(g_y), run_time=0.5)

        # Shared chat.
        chat = col(1)
        dl = ["+1.7", "+3.1", "+0.0", "−2.0", "−3.2"]
        chat_l = VGroup(*[txt(s, 16, C_BAD if s.startswith("−") else C_CHAT, weight=BOLD)
                          .next_to(dots[r][1], UP, buff=0.06) for r, s in enumerate(dl)])
        self.say("Shared chat barely helps on OOLONG and hurts on CL-bench: piling up raw history adds noise rather "
                 "than knowledge.", wait=0,
                 anims=[FadeOut(a_y), FadeOut(g_y), FadeOut(l_y), dots[2][0].animate.set_opacity(0.2),
                        dots[2][5].animate.set_opacity(0.2), chat.animate.set_opacity(1)])
        self.play(LaggedStart(*[FadeIn(t) for t in chat_l], lag_ratio=0.2), run_time=1.2)
        self.play(Indicate(VGroup(chat[3], chat[4]), color=C_BAD, scale_factor=1.4), run_time=1.0)

        # ACE on CL-bench.
        ace_l = VGroup(txt("+6.0", 16, C_ACE, weight=BOLD).next_to(dots[3][4], UP, buff=0.06),
                       txt("−1.0", 16, C_BAD, weight=BOLD).next_to(dots[4][4], UP, buff=0.06).shift(LEFT * 0.28))
        self.say("ACE trades one metric for another on CL-bench: it solves more tasks, but its rubric accuracy falls a "
                 "point below the plain RLM.", wait=0,
                 anims=[FadeOut(chat_l), chat.animate.set_opacity(0.2), dots[3][4].animate.set_opacity(1),
                        dots[4][4].animate.set_opacity(1), dots[3][0].animate.set_opacity(1),
                        dots[4][0].animate.set_opacity(1)])
        self.play(FadeIn(ace_l[0]), run_time=0.5)
        self.wait(1.2)
        self.play(FadeIn(ace_l[1]), Indicate(dots[4][4], color=C_BAD, scale_factor=1.5), run_time=1.0)

        # PEEK on CL-bench.
        a1 = arrow(dots[3][0].get_right(), dots[3][5].get_left(), C_MAP, sw=4, buff=0.08)
        a2 = arrow(dots[4][0].get_right(), dots[4][5].get_left(), C_MAP, sw=4, buff=0.08)
        p_l = VGroup(txt("14 → 26", 16, C_MAP, weight=BOLD).next_to(dots[3][5], RIGHT, buff=0.12),
                     txt("54.5 → 63.4", 16, C_MAP, weight=BOLD).next_to(dots[4][5], DOWN, buff=0.08))
        self.say("PEEK lifts both CL-bench metrics: 26 percent of tasks solved, up from 14, and rubric accuracy from "
                 "54.5 to 63.4.", wait=0,
                 anims=[FadeOut(ace_l), dots[3][4].animate.set_opacity(0.2), dots[4][4].animate.set_opacity(0.2),
                        dots[3][5].animate.set_opacity(1), dots[4][5].animate.set_opacity(1)])
        self.play(GrowArrow(a1), FadeIn(p_l[0]), run_time=0.9)
        self.play(GrowArrow(a2), FadeIn(p_l[1]), run_time=0.9)
        self.wait(0.6)
        self.play(*[d.animate.set_opacity(1) for row in dots for d in row], run_time=0.8)
        self.clear_all()


# --------------------------------------------------------------------------
# P09: iterations and cost (Fig. 5; Tables 4-7)
# --------------------------------------------------------------------------
# TREC-coarse, Table 4: name, total iterations, total cost in $ (execution + overhead), score.
TREC = [(394, 5.02, 30.25), (748, 9.98, 32.0), (507, 4.07, 36.6), (490, 3.60, 41.98), (523, 29.42, 48.82),
        (378, 5.10, 58.06)]


class P09_Efficiency(Explainer):
    TITLE = "Fewer iterations, lower cost"

    def construct(self):
        W, H, Y0, Y1 = 5.2, 4.1, 25.0, 65.0
        O1, O2 = np.array([-6.0, -1.7, 0.0]), np.array([1.1, -1.7, 0.0])

        def P1(it, s):
            return O1 + np.array([(it - 300) / 500 * W, (s - Y0) / (Y1 - Y0) * H, 0])

        def P2(c, s):
            return O2 + np.array([c / 32 * W, (s - Y0) / (Y1 - Y0) * H, 0])

        def axes(O, xt, title):
            g = VGroup(Line(O, O + RIGHT * W, color=INK, stroke_width=2), Line(O, O + UP * H, color=INK, stroke_width=2))
            for v in (30, 40, 50, 60):
                y = O[1] + (v - Y0) / (Y1 - Y0) * H
                g.add(DashedLine([O[0], y, 0], [O[0] + W, y, 0], color=FAINT, stroke_width=1, dash_length=0.06))
                g.add(txt(str(v), 15, SOFT).move_to([O[0] - 0.25, y, 0]))
            for x, s in xt:
                g.add(Line([x, O[1], 0], [x, O[1] - 0.08, 0], color=INK, stroke_width=2))
                g.add(txt(s, 15, SOFT).move_to([x, O[1] - 0.27, 0]))
            g.add(txt(title, 20, INK, weight=BOLD).move_to([O[0] + W / 2, O[1] + H + 0.45, 0]))
            g.add(txt("score (%)", 15, SOFT).move_to([O[0] + 0.1, O[1] + H + 0.12, 0], aligned_edge=LEFT))
            return g

        ax1 = axes(O1, [(P1(v, Y0)[0], str(v)) for v in range(300, 801, 100)], "score vs. total iterations")
        xl1 = txt("total agent iterations, TREC-coarse", 16, SOFT).move_to([O1[0] + W / 2, O1[1] - 0.6, 0])
        ax2 = axes(O2, [(P2(v, Y0)[0], f"${v}") for v in range(0, 33, 8)], "score vs. total cost")
        xl2 = txt("total cost in dollars, TREC-coarse", 16, SOFT).move_to([O2[0] + W / 2, O2[1] - 0.6, 0])

        d1 = VGroup(*[mk(m, c, 0.34 if m == "*" else 0.24).move_to(P1(it, s))
                      for (n, c, m), (it, cost, s) in zip(METHODS, TREC)])
        d2 = VGroup(*[mk(m, c, 0.34 if m == "*" else 0.24).move_to(P2(cost, s))
                      for (n, c, m), (it, cost, s) in zip(METHODS, TREC)])
        names = ["plain RLM", "shared chat", "RAG", "compaction agent", "ACE", "PEEK"]
        sides1 = [RIGHT, UP, RIGHT, RIGHT, RIGHT, RIGHT]
        sides2 = [DOWN, RIGHT, RIGHT, RIGHT, UP, RIGHT]
        n1 = VGroup(*[txt(nm, 15, METHODS[i][1] if i else SOFT).next_to(d1[i], sides1[i], buff=0.1)
                      for i, nm in enumerate(names)])
        n2 = VGroup(*[txt(nm, 15, METHODS[i][1] if i else SOFT).next_to(d2[i], sides2[i], buff=0.1)
                      for i, nm in enumerate(names)])

        self.say("Higher scores could just mean more work. So on TREC-coarse, plot each method's score against the "
                 "agent's total iterations.", wait=0, anims=[FadeIn(ax1), FadeIn(xl1)])
        self.play(LaggedStart(*[FadeIn(VGroup(d1[i], n1[i]), scale=0.6) for i in range(5)], lag_ratio=0.3),
                  run_time=2.0)

        it_l = VGroup(txt("378", 16, C_MAP, weight=BOLD).next_to(d1[5], DOWN, buff=0.08),
                      txt("394", 16, SOFT, weight=BOLD).next_to(d1[0], DOWN, buff=0.08),
                      txt("523", 16, C_ACE, weight=BOLD).next_to(d1[4], DOWN, buff=0.08))
        self.say("PEEK sits top left: the best score with the fewest iterations, 378, against 394 for the plain RLM and "
                 "523 for ACE.", wait=0, anims=[GrowFromCenter(d1[5]), FadeIn(n1[5])])
        self.play(Indicate(d1[5], color=C_MAP, scale_factor=1.5), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(t) for t in it_l], lag_ratio=0.4), run_time=1.4)

        note = VGroup(txt("shared chat: 748 iterations", 15, C_CHAT, weight=BOLD),
                      txt("input tokens: 2.85M → 28.76M, ×10", 15, C_CHAT)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        note.move_to([O1[0] + W - 0.05, 1.85, 0], aligned_edge=RIGHT)
        lead = DashedLine(note.get_bottom() + DOWN * 0.05 + RIGHT * 0.6, d1[1].get_top() + UP * 0.3, color=C_CHAT,
                          stroke_width=1.5, dash_length=0.05)
        self.say("Shared chat nearly doubles the iterations, and since every step re-sends the growing transcript, it "
                 "reads ten times as many input tokens.", wait=0, anims=[Indicate(d1[1], color=C_CHAT, scale_factor=1.6)])
        self.play(FadeIn(note), Create(lead), run_time=0.9)

        c_l = VGroup(txt("$29.42", 16, C_ACE, weight=BOLD).next_to(d2[4], DOWN, buff=0.1),
                     txt("$5.10", 16, C_MAP, weight=BOLD).next_to(n2[5], RIGHT, buff=0.12))
        self.say("In dollars, ACE costs $29.42 here, 5.8 times PEEK's $5.10, mostly output tokens: its playbook seems "
                 "to make the agent far more verbose.", wait=0, anims=[FadeIn(ax2), FadeIn(xl2)])
        self.play(LaggedStart(*[FadeIn(VGroup(d2[i], n2[i]), scale=0.6) for i in range(6)], lag_ratio=0.2),
                  run_time=2.0)
        self.play(FadeIn(c_l), Indicate(d2[4], color=C_ACE, scale_factor=1.5), run_time=1.0)
        out = tag("ACE's run: 12.45M output tokens, vs. 2.08M for PEEK's", 15).move_to([4.1, 2.2, 0])
        self.play(FadeIn(out), run_time=0.6)

        # The cost of keeping the map.
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)
        MT = [("TREC-coarse", 4.785972, 0.209813, 0.104805, "6.2%"), ("AGNews", 2.085931, 0.142625, 0.073690, "9.4%"),
              ("Yahoo Topics", 1.957773, 0.284004, 0.143486, "17.9%"),
              ("CL-bench", 1.566424, 0.217648, 0.096892, "16.7%")]
        XB, SB = -3.9, 1.45
        ys = [1.9, 1.0, 0.1, -0.8]
        head = txt("PEEK's total cost per benchmark", 21, INK, weight=BOLD).move_to([0, 2.9, 0])
        rows = VGroup()
        for (nm, ex, di, ca, pct), y in zip(MT, ys):
            lab = txt(nm, 19, INK).move_to([XB - 0.2, y, 0], aligned_edge=RIGHT)
            b1 = Rectangle(width=ex * SB, height=0.42, stroke_width=0).set_fill(C_MAP, 0.35)
            b1.move_to([XB, y, 0], aligned_edge=LEFT)
            b2 = Rectangle(width=di * SB, height=0.42, stroke_width=0).set_fill(C_DIST, 0.9).next_to(b1, RIGHT, buff=0)
            b3 = Rectangle(width=ca * SB, height=0.42, stroke_width=0).set_fill(C_CART, 0.9).next_to(b2, RIGHT, buff=0)
            v = txt(f"${di + ca:.2f} to keep the map, {pct}", 16, SOFT).next_to(b3, RIGHT, buff=0.15)
            rows.add(VGroup(lab, b1, b2, b3, v))
        leg = VGroup(*[VGroup(Square(0.22, stroke_width=0).set_fill(c, o), txt(s, 17, INK)).arrange(RIGHT, buff=0.1)
                       for c, o, s in [(C_MAP, 0.35, "running the agent"), (C_DIST, 0.9, "Distiller"),
                                       (C_CART, 0.9, "Cartographer")]]).arrange(RIGHT, buff=0.5).move_to([0, -1.55, 0])
        src = tag("Tables 4–7: execution plus map maintenance, summed over each benchmark's queries", 15)
        src.move_to([0, -2.05, 0])
        self.say("Maintaining the map is cheap: 22 to 43 cents per benchmark, 6 to 18 percent of PEEK's total cost, "
                 "two-thirds of it for the Distiller.", wait=0, anims=[FadeIn(head), FadeIn(leg), FadeIn(src)])
        self.play(LaggedStart(*[AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT)) for r in rows], lag_ratio=0.25),
                  run_time=1.6)
        self.play(*[FadeIn(r[2]) for r in rows], *[FadeIn(r[3]) for r in rows], run_time=0.8)
        self.play(LaggedStart(*[FadeIn(r[4]) for r in rows], lag_ratio=0.2), run_time=1.0)
        self.clear_all()


# --------------------------------------------------------------------------
# P10: other models and another agent (Table 2; Sec. 4.4)
# --------------------------------------------------------------------------
# (agent, base model, OOLONG average for plain / +ACE / +PEEK, CL-bench solving rate for plain / +ACE / +PEEK)
GEN = [("RLM", "GPT-5-mini", (33.27, 50.80, 61.50), (14, 20, 26)),
       ("RLM", "GPT-5.5", (39.13, 66.80, 76.93), (32, 26, 38)),
       ("RLM", "Qwen3-Coder", (42.33, 46.43, 59.87), (2, 0, 6)),
       ("Codex", "GPT-5-mini", (32.90, 58.90, 76.77), (30, 24, 34))]
TRIO = [("plain agent", C_BASE), ("+ ACE", C_ACE), ("+ PEEK", C_MAP)]


class P10_Generalize(Explainer):
    TITLE = "Other models, another agent"

    def construct(self):
        YB, HT = -1.3, 3.3
        BW, GAP, PITCH = 0.34, 0.04, 1.42

        def panel(x0, vmax, step, title, sub):
            sc = HT / vmax
            g = VGroup(Line([x0, YB, 0], [x0 + 5.8, YB, 0], color=INK, stroke_width=2))
            for v in range(step, vmax + 1, step):
                g.add(DashedLine([x0, YB + v * sc, 0], [x0 + 5.8, YB + v * sc, 0], color=FAINT, stroke_width=1,
                                 dash_length=0.06))
                g.add(txt(str(v), 14, SOFT).move_to([x0 - 0.22, YB + v * sc, 0]))
            g.add(txt(title, 20, INK, weight=BOLD).move_to([x0 + 2.9, 2.9, 0]))
            g.add(tag(sub, 15).move_to([x0 + 2.9, 2.55, 0]))
            cx = [x0 + 0.75 + k * PITCH for k in range(4)]
            for (ag, mdl, _, _), c in zip(GEN, cx):
                g.add(txt(ag, 16, INK, weight=BOLD).move_to([c, YB - 0.25, 0]))
                g.add(txt(mdl, 15, SOFT).move_to([c, YB - 0.53, 0]))
            return g, sc, cx

        def bars(sc, cx, idx):
            out = []
            for (_, _, oo, cl), c in zip(GEN, cx):
                vals = oo if idx == 0 else cl
                grp = []
                for j, v in enumerate(vals):
                    x = c + (j - 1) * (BW + GAP)
                    b = Rectangle(width=BW, height=max(v * sc, 0.015), stroke_width=0).set_fill(TRIO[j][1], 0.85)
                    grp.append(b.move_to([x, YB, 0], aligned_edge=DOWN))
                out.append(grp)
            return out

        p1, s1, c1 = panel(-6.3, 80, 20, "OOLONG, average of 3 splits", "computed from Tables 1–2")
        p2, s2, c2 = panel(0.7, 40, 10, "CL-bench solving rate", "Tables 1–2")
        leg = VGroup(*[VGroup(Square(0.22, stroke_width=0).set_fill(c, 0.85), txt(s, 18, INK)).arrange(RIGHT, buff=0.1)
                       for s, c in TRIO]).arrange(RIGHT, buff=0.5).move_to([0, 3.45, 0])
        b1, b2 = bars(s1, c1, 0), bars(s2, c2, 1)

        self.say("Is this tied to one model or one agent? The authors swapped in GPT-5.5, an open-source coding model, "
                 "and a different agent, OpenAI Codex.", wait=0, anims=[FadeIn(p1), FadeIn(leg)])
        self.play(LaggedStart(*[AnimationGroup(*[GrowFromEdge(b, DOWN) for b in g]) for g in b1], lag_ratio=0.35),
                  run_time=2.2)

        cdx = VGroup(txt("32.9", 15, SOFT, weight=BOLD).next_to(b1[3][0], UP, buff=0.06),
                     txt("76.8", 15, C_MAP, weight=BOLD).next_to(b1[3][2], UP, buff=0.06))
        self.say("On OOLONG, PEEK beats both the plain agent and ACE in every setup. With Codex, the average climbs from "
                 "33 to 77.", wait=0, anims=[*[Indicate(g[2], color=C_MAP, scale_factor=1.1) for g in b1]])
        self.wait(1.2)
        self.play(FadeIn(cdx), run_time=0.6)

        dl = VGroup()
        for k in (1, 2, 3):
            base = GEN[k][3][0]
            for j in (1, 2):
                d = GEN[k][3][j] - base
                s = f"+{d}" if d > 0 else f"−{-d}"
                dl.add(txt(s, 15, C_MAP if d > 0 else C_BAD, weight=BOLD).next_to(b2[k][j], UP, buff=0.06))
        self.say("On CL-bench, ACE lowers the solving rate in all three new setups, while PEEK raises it in each, by 6, "
                 "4 and 4 points.", wait=0, anims=[FadeIn(p2)])
        self.play(LaggedStart(*[AnimationGroup(*[GrowFromEdge(b, DOWN) for b in g]) for g in b2], lag_ratio=0.35),
                  run_time=2.0)
        self.play(LaggedStart(*[FadeIn(t) for t in dl], lag_ratio=0.15), run_time=1.4)

        # The GPT-5.5 bill.
        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.6)
        COST = [("plain RLM", 148.84, C_BASE), ("RLM + PEEK", 487.39, C_MAP), ("RLM + ACE", 923.44, C_ACE)]
        head = txt("What the GPT-5.5 runs in Table 2 cost", 22, INK, weight=BOLD).move_to([0, 2.5, 0])
        rows = VGroup()
        for (nm, v, c), y in zip(COST, (1.4, 0.4, -0.6)):
            lab = txt(nm, 21, INK).move_to([-2.7, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=v * 0.0062, height=0.5, stroke_width=0).set_fill(c, 0.85).move_to([-2.45, y, 0],
                                                                                                   aligned_edge=LEFT)
            val = txt(f"${v:,.2f}", 20, c if c != C_BASE else SOFT, weight=BOLD).next_to(b, RIGHT, buff=0.15)
            rows.add(VGroup(lab, b, val))
        src = tag("Sec. 4.4: the full comparison of Sec. 4.3 was too costly to repeat with GPT-5.5", 16)
        src.move_to([0, -1.5, 0])
        self.say("GPT-5.5 runs are expensive: $149 for the plain RLM, $487 with PEEK, and $923 with ACE. Cheaper than "
                 "ACE, but not free.", wait=0, anims=[FadeIn(head)])
        for r in rows:
            self.play(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2]), run_time=0.8)
        self.play(FadeIn(src), run_time=0.6)
        self.clear_all()


# --------------------------------------------------------------------------
# P11: ablations (Table 3)
# --------------------------------------------------------------------------
class P11_Ablations(Explainer):
    TITLE = "What each piece contributes"

    def construct(self):
        # Left: the update policy, at B = 1,024.
        XL, SL = -6.4, 0.2
        t1 = txt("update policy, budget fixed at 1,024", 20, INK, weight=BOLD).move_to([-3.6, 2.95, 0])
        base1 = Line([XL, 2.45, 0], [XL, -1.0, 0], color=INK, stroke_width=2)
        POL = [("full PEEK policy", 28.2, C_MAP, -0.4), ("no eviction: frozen once the map is full", 18.0, C_BASE, 1.9),
               ("Distiller and Cartographer merged into one call", 20.5, C_BASE, 0.75)]
        pb = []
        for name, v, c, y in POL:
            lab = txt(name, 18, INK if c == C_BASE else C_MAP, weight=BOLD if c == C_MAP else NORMAL)
            lab.move_to([XL + 0.1, y + 0.36, 0], aligned_edge=LEFT)
            b = Rectangle(width=v * SL, height=0.36, stroke_width=0).set_fill(c, 0.85).move_to([XL, y, 0],
                                                                                              aligned_edge=LEFT)
            val = txt(f"+{v:.1f}", 18, c if c != C_BASE else SOFT, weight=BOLD).next_to(b, RIGHT, buff=0.1)
            pb.append(VGroup(lab, b, val))
        ax_note = tag("average gain over the plain RLM on OOLONG, in points", 15).move_to([-3.6, -1.35, 0])

        # Right: the budget sweep.
        XS = {512: 1.6, 1024: 3.6, 2048: 5.6}
        YB, SY = -0.9, 0.08
        t2 = txt("budget B, in tokens", 20, INK, weight=BOLD).move_to([3.6, 2.95, 0])
        ax2 = VGroup(Line([0.9, YB, 0], [6.4, YB, 0], color=INK, stroke_width=2))
        for v in (10, 20, 30, 40):
            ax2.add(DashedLine([0.9, YB + v * SY, 0], [6.4, YB + v * SY, 0], color=FAINT, stroke_width=1,
                               dash_length=0.06))
            ax2.add(txt(f"+{v}", 14, SOFT).move_to([0.6, YB + v * SY, 0]))
        for b, x in XS.items():
            ax2.add(txt(f"{b:,}", 17, INK).move_to([x, YB - 0.3, 0]))
        zl = txt("0 = plain RLM", 14, SOFT).move_to([6.4, YB + 0.15, 0], aligned_edge=RIGHT)
        GAIN = {512: 15.5, 1024: 28.2, 2048: 20.3}
        pts = VGroup(*[Dot([XS[b], YB + g * SY, 0], radius=0.1, color=C_MAP) for b, g in GAIN.items()])
        seg = VMobject(color=C_MAP, stroke_width=3).set_points_as_corners([p.get_center() for p in pts])
        gl = VGroup(*[txt(f"+{g:.1f}", 17, C_MAP, weight=BOLD).next_to(pts[k], UP, buff=0.12)
                      for k, g in enumerate(GAIN.values())])

        self.say("Which parts of the policy matter? The ablations measure each variant's average gain over the plain "
                 "RLM on OOLONG.", wait=0, anims=[FadeIn(t1), Create(base1), FadeIn(ax_note)])
        self.play(FadeIn(pb[0][0]), GrowFromEdge(pb[0][1], LEFT), FadeIn(pb[0][2]), run_time=1.0)

        br_x0, br_x1 = XL + 18.0 * SL, XL + 28.2 * SL
        add = VGroup(DashedLine([br_x0, 1.9 - 0.18, 0], [br_x0, -0.4 + 0.18, 0], color=SOFT, stroke_width=1.5,
                                dash_length=0.06))
        add_t = txt("+10.2", 17, WHITE, weight=BOLD).move_to([(br_x0 + br_x1) / 2, -0.4, 0])
        self.say("Freezing the map once it first fills, with no eviction, still gains 18 points. The full update "
                 "policy adds another 10.", wait=0,
                 anims=[FadeIn(pb[1][0]), GrowFromEdge(pb[1][1], LEFT)])
        self.play(FadeIn(pb[1][2]), run_time=0.5)
        self.wait(1.4)
        self.play(Create(add), run_time=0.6)
        self.play(Indicate(pb[0][1], color=C_MAP, scale_factor=1.05), FadeIn(add_t), run_time=0.9)

        self.say("Merging the Distiller and Cartographer into a single call gains 20.5, about 8 points short of the "
                 "full design.", wait=0, anims=[FadeOut(add), FadeIn(pb[2][0]), GrowFromEdge(pb[2][1], LEFT)])
        self.play(FadeIn(pb[2][2]), run_time=0.5)

        self.say("And a bigger budget isn't better: 512 tokens gains 15.5, 1,024 gains 28.2, and 2,048 drops back to "
                 "20.3.", wait=0, anims=[FadeIn(t2), FadeIn(ax2), FadeIn(zl)])
        for k in range(3):
            anims = [GrowFromCenter(pts[k]), FadeIn(gl[k])]
            if k:
                anims.append(Create(Line(pts[k - 1].get_center(), pts[k].get_center(), color=C_MAP, stroke_width=3)))
            self.play(*anims, run_time=0.8)
            self.wait(0.6)
        self.add(seg)

        floor = DashedLine([0.9, YB + 15.5 * SY, 0], [6.4, YB + 15.5 * SY, 0], color=C_MAP, stroke_width=2,
                           dash_length=0.08)
        floor_t = txt("all three budgets: +15 or more", 15, C_MAP).move_to([6.4, YB + 15.5 * SY - 0.17, 0],
                                                                         aligned_edge=RIGHT)
        self.say("The authors' reading: having a map matters more than its exact size. All three budgets beat the plain "
                 "RLM by at least 15 points.", wait=0,
                 anims=[Indicate(pts, color=C_MAP, scale_factor=1.4)])
        self.play(Create(floor), FadeIn(floor_t), run_time=0.8)
        self.clear_all()


# --------------------------------------------------------------------------
# P12: fine print
# --------------------------------------------------------------------------
class P12_FinePrint(Explainer):
    TITLE = "Fine print"

    def wipe(self):
        self.hold()
        mobs = [m for m in self.mobjects if m is not self.caption]
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=0.6)

    def construct(self):
        # 1. One run each.
        XL, XR, V0, V1 = -4.0, 4.0, 40.0, 65.0

        def X(v):
            return XL + (v - V0) / (V1 - V0) * (XR - XL)

        nl = VGroup(Line([XL, 1.3, 0], [XR, 1.3, 0], color=INK, stroke_width=2))
        for v in (40, 45, 50, 55, 60, 65):
            nl.add(Line([X(v), 1.3, 0], [X(v), 1.22, 0], color=INK, stroke_width=2))
            nl.add(txt(str(v), 15, SOFT).move_to([X(v), 1.02, 0]))
        rl = txt("TREC-coarse score (%)", 16, SOFT).move_to([0, 0.7, 0])
        a = mk("+", C_ACE, 0.3).move_to([X(48.8), 1.3, 0])
        p = mk("*", C_MAP, 0.42).move_to([X(58.1), 1.3, 0])
        al = VGroup(txt("ACE 48.8", 18, C_ACE, weight=BOLD), txt("± ?", 20, SOFT)).arrange(RIGHT, buff=0.15)
        al.next_to(a, UP, buff=0.25)
        pl = VGroup(txt("PEEK 58.1", 18, C_MAP, weight=BOLD), txt("± ?", 20, SOFT)).arrange(RIGHT, buff=0.15)
        pl.next_to(p, UP, buff=0.25)
        chips = VGroup(*[chip(s, SOFT, size=19) for s in ("random seeds: not reported", "repeated runs: none reported",
                                                          "error bars: none")]).arrange(RIGHT, buff=0.35)
        chips.move_to([0, -0.6, 0])
        self.say("Some fine print. The paper reports no seeds, no repeated runs and no error bars, so we can't see how "
                 "much scores vary.", wait=0, anims=[FadeIn(nl), FadeIn(rl), FadeIn(a), FadeIn(p)])
        self.play(FadeIn(al), FadeIn(pl), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(c, shift=0.1 * UP) for c in chips], lag_ratio=0.3), run_time=1.2)

        # 2. About 50 tasks?
        self.wipe()

        def grid(n_on, color, center):
            g = VGroup(*[Square(0.3, stroke_width=1.2, color=FAINT).set_fill(color if k < n_on else BG, 0.85)
                         for k in range(50)])
            g.arrange_in_grid(rows=5, cols=10, buff=0.06).move_to(center)
            return g

        ga, gp = grid(10, C_ACE, [-3.3, 0.95, 0]), grid(13, C_MAP, [3.3, 0.95, 0])
        ta = txt("ACE: 20% ≈ 10 of 50 tasks", 20, C_ACE, weight=BOLD).next_to(ga, UP, buff=0.2)
        tp = txt("PEEK: 26% ≈ 13 of 50 tasks", 20, C_MAP, weight=BOLD).next_to(gp, UP, buff=0.2)
        rates = mono("every solving rate in Tables 1–2: 14 12 14 20 20 26 · 32 26 38 · 2 0 6 · 30 24 34", 15, INK)
        rates.move_to([0, -0.55, 0])
        inf = tag("task count inferred from these numbers; the paper doesn't state it", 16).move_to([0, -1.05, 0])
        self.say("Every CL-bench solving rate in the paper is an even number, which suggests about 50 tasks. If so, "
                 "PEEK's lead over ACE is three tasks.", wait=0, anims=[FadeIn(rates), FadeIn(inf)])
        self.play(FadeIn(ga), FadeIn(gp), FadeIn(ta), FadeIn(tp), run_time=1.0)
        extra = VGroup(*[gp[k] for k in (10, 11, 12)])
        self.play(Indicate(extra, color=C_MAP, scale_factor=1.3), run_time=1.0)

        # 3. The budget sweep.
        self.wipe()
        XS = {512: -3.0, 1024: 0.0, 2048: 3.0}
        YB, SY = -0.9, 0.09
        ax = VGroup(Line([-4.2, YB, 0], [4.2, YB, 0], color=INK, stroke_width=2))
        for b, x in XS.items():
            ax.add(txt(f"B = {b:,}", 18, INK).move_to([x, YB - 0.32, 0]))
        GAIN = {512: 15.5, 1024: 28.2, 2048: 20.3}
        pts = VGroup(*[Dot([XS[b], YB + g * SY, 0], radius=0.11, color=C_MAP) for b, g in GAIN.items()])
        seg = VMobject(color=C_MAP, stroke_width=3).set_points_as_corners([q.get_center() for q in pts])
        gl = VGroup(*[VGroup(txt(f"+{g:.1f}", 18, C_MAP, weight=BOLD), txt("± ?", 18, SOFT)).arrange(RIGHT, buff=0.12)
                      .next_to(pts[k], UP, buff=0.15) for k, g in enumerate(GAIN.values())])
        dflt = txt("the default, chosen without tuning", 17, SOFT, slant=ITALIC).next_to(gl[1], UP, buff=0.12)
        yl = txt("average gain on OOLONG over the plain RLM, in points (Table 3)", 16, SOFT).move_to([0, -1.75, 0])
        self.say("The budget sweep peaks at 1,024 tokens, a value chosen without tuning, and drops at 2,048. Run-to-run "
                 "noise could explain part of that.", wait=0,
                 anims=[FadeIn(ax), FadeIn(yl), FadeIn(pts), Create(seg)])
        self.play(FadeIn(VGroup(*[g[0] for g in gl])), FadeIn(dflt), run_time=0.8)
        self.wait(1.8)
        self.play(FadeIn(VGroup(*[g[1] for g in gl])), run_time=0.8)

        # 4. The leaderboard comparison.
        self.wipe()
        LB = [("GPT 5.5 (High)", 22.2, C_BASE, 2.2), ("GPT 5.4 (xHigh)", 21.7, C_BASE, 1.75),
              ("Claude Opus 4.6 (High)", 17.0, C_BASE, 1.3), ("Gemini 3.1 Pro (High)", 16.9, C_BASE, 0.85),
              ("RLM + PEEK, GPT-5-mini", 26.0, C_MAP, -0.35), ("plain RLM, GPT-5.5", 32.0, C_AGENT, -0.8)]
        h1 = txt("CL-bench leaderboard, May 2026 (the paper's Appendix I)", 18, SOFT, weight=BOLD)
        h1.move_to([-6.4, 2.75, 0], aligned_edge=LEFT)
        h2 = txt("this paper's own runs (Tables 1–2)", 18, SOFT, weight=BOLD).move_to([-6.4, 0.2, 0], aligned_edge=LEFT)
        lb = VGroup()
        for nm, v, c, y in LB:
            lab = txt(nm, 18, INK).move_to([-1.6, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=v * 0.15, height=0.3, stroke_width=0).set_fill(c, 0.85).move_to([-1.4, y, 0],
                                                                                              aligned_edge=LEFT)
            val = txt(f"{v:.1f}%", 17, c if c != C_BASE else SOFT, weight=BOLD).next_to(b, RIGHT, buff=0.12)
            lb.add(VGroup(lab, b, val))
        diff = tag("different setups: the paper's plain RLM with GPT-5.5 already beats every leaderboard entry", 16)
        diff.move_to([0, -1.45, 0])
        self.say("The paper also compares PEEK's 26 percent with leaderboard models at 17 to 22. But in its own setup "
                 "the plain RLM with GPT-5.5 already scores 32.", wait=0, anims=[FadeIn(h1)])
        self.play(LaggedStart(*[FadeIn(r) for r in lb[:4]], lag_ratio=0.2), run_time=1.2)
        self.play(FadeIn(h2), FadeIn(lb[4]), run_time=0.8)
        self.wait(1.6)
        self.play(FadeIn(lb[5]), run_time=0.8)
        self.play(FadeIn(diff), run_time=0.6)

        # 5. Are the cached results right?
        self.wipe()
        e1 = mono("[rr-00006] human being: 62; description and abstract concept: 80;", 17, INK,
                  t2c={"[rr-00006]": C_MAP}, t2w={"[rr-00006]": BOLD})
        e2 = mono("abbreviation: 28; location: 70; numeric value: 56; entity: 92.", 17, INK)
        ent = VGroup(e1, e2).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        eb = rbox(ent.width + 0.6, ent.height + 0.5, C_MAP, fill_op=0.05).move_to([0, 1.4, 0])
        ent.move_to(eb)
        qm = VGroup(Circle(radius=0.32, color=C_CART, stroke_width=3).set_fill(BG, 1), txt("?", 30, C_CART, weight=BOLD))
        qm.move_to(eb.get_corner(UR) + np.array([-0.05, 0.05, 0]))
        s1 = txt("the counts sum to 388, the number of records", 19, INK).move_to([0, 0.05, 0])
        s2 = txt("but each count is the agent's own computation, and the paper doesn't check them", 19, C_CART)
        s2.move_to([0, -0.45, 0])
        self.say("Cached results, like label counts, are the agent's own computations, stored without ground truth. "
                 "The paper doesn't check how often they're wrong.", wait=0, anims=[FadeIn(eb), FadeIn(ent)])
        self.play(FadeIn(s1), run_time=0.6)
        self.wait(1.0)
        self.play(FadeIn(qm, scale=0.6), FadeIn(s2), run_time=0.8)

        # 6. The setting.
        self.wipe()
        top = txt("the setting: many hard questions about one shared long context", 22, C_MAP, weight=BOLD)
        top.move_to([0, 2.7, 0])
        CARDS = [("BrowseComp-Plus", ["each question needs about 7", "of some 800 documents"]),
                 ("FanOutQA", ["only 1.1% of question pairs", "share any evidence page"]),
                 ("QuALITY", ["about 5.6K tokens per article:", "too short, and too easy"])]
        cards = VGroup()
        for k, (nm, lines) in enumerate(CARDS):
            b = rbox(3.9, 1.85, SOFT, fill_op=0.04, sw=2).move_to([(k - 1) * 4.25, 0.75, 0])
            g = VGroup(txt(nm, 21, INK, weight=BOLD), *[txt(s, 17, SOFT) for s in lines]).arrange(DOWN, buff=0.12)
            g.move_to(b)
            cards.add(VGroup(b, g, cross(b.get_corner(UR) + np.array([-0.3, -0.3, 0]), C_BAD, s=0.12, sw=4)))
        ct = txt("benchmarks the authors tried to retrofit (Appendix D)", 18, SOFT).move_to([0, 1.95, 0])
        call = txt("their call: benchmarks with many difficult questions about a single book", 19, INK, slant=ITALIC)
        call.move_to([0, -0.75, 0])
        self.say("And the setting is specific: many hard questions about one shared long context. Retrofitting other "
                 "benchmarks failed, so the authors call for new ones.", wait=0, anims=[FadeIn(top)])
        self.play(FadeIn(ct), LaggedStart(*[FadeIn(c, shift=0.1 * UP) for c in cards], lag_ratio=0.3), run_time=1.6)
        self.play(FadeIn(call), run_time=0.7)
        self.clear_all()


# --------------------------------------------------------------------------
# P13: recap
# --------------------------------------------------------------------------
class P13_Recap(Explainer):
    TITLE = "Recap"

    def construct(self):
        agent = model_box("agent", C_AGENT, w=2.0, h=0.85, size=26).move_to([-4.2, 1.5, 0])
        mp = chip("context map", C_MAP, size=22, bold=True, fill_op=0.15).next_to(agent, UP, buff=0.14)
        ctx = rbox(2.4, 2.4, SOFT, fill=BG, fill_op=1.0, sw=2).move_to([-0.6, 1.2, 0])
        ctx_l = doc(n=11, w=1.9, lh=0.18, seed=4, color=FAINT, sw=3).move_to(ctx)
        ctx_t = txt("one long context", 18, SOFT).next_to(ctx, DOWN, buff=0.12)
        link = DoubleArrow(agent[0].get_right(), ctx.get_left() + UP * 0.3, buff=0.08, color=C_AGENT, stroke_width=3,
                           tip_length=0.15)
        qs = VGroup(*[chip(s, C_AGENT, size=17) for s in ("Q1", "Q2", "Q3", "…")]).arrange(DOWN, buff=0.12)
        qs.move_to([-6.2, 1.5, 0])
        self.say("To recap: agents that query the same context over and over keep relearning how it's organized.",
                 wait=0, anims=[FadeIn(agent), FadeIn(ctx), FadeIn(ctx_l), FadeIn(ctx_t), GrowFromCenter(link),
                                FadeIn(qs)])
        self.wait(0.5)

        bud = txt("about 1,000 tokens, fixed", 17, C_MAP).next_to(mp, UP, buff=0.1)
        self.say("PEEK caches that orientation knowledge in a small map in the prompt, with a fixed budget of about a "
                 "thousand tokens.", wait=0, anims=[FadeIn(mp, shift=0.1 * DOWN)])
        self.play(FadeIn(bud), run_time=0.6)

        mods = VGroup(model_box("Distiller", C_DIST, w=2.3, h=0.7, size=22, sub="what was learned", sub_size=15),
                      model_box("Cartographer", C_CART, w=2.3, h=0.7, size=22, sub="edits the map", sub_size=15),
                      model_box("Evictor", C_EVICT, w=2.3, h=0.7, size=22, sub="keeps it in budget", sub_size=15))
        mods.arrange(DOWN, buff=0.3).move_to([4.6, 1.2, 0])
        marr = VGroup(*[arrow(mods[k][0].get_bottom(), mods[k + 1][0].get_top(), SOFT, sw=2.5, buff=0.05, tip=0.13)
                        for k in range(2)])
        nogt = txt("no labels needed", 18, SOFT, slant=ITALIC).next_to(mods, DOWN, buff=0.2)
        self.say("A Distiller decides what was learned, a Cartographer edits the map, and an Evictor keeps it in "
                 "budget. No labels are needed.", wait=0,
                 anims=[LaggedStart(*[FadeIn(m, shift=0.1 * LEFT) for m in mods], lag_ratio=0.4)])
        self.play(*[GrowArrow(a) for a in marr], run_time=0.6)
        self.play(FadeIn(nogt), run_time=0.6)

        nxt = VGroup(*[chip(s, SOFT, size=18) for s in ("adaptive cache sizes", "a trained Distiller",
                                                         "collections of maps")]).arrange(RIGHT, buff=0.35)
        nxt.move_to([0, -1.6, 0])
        nl = txt("next, per the authors", 18, SOFT).next_to(nxt, UP, buff=0.15)
        self.say("Next, per the authors: adaptive cache sizes, a trained Distiller, and collections of maps that agents "
                 "use through programs or in parallel.", wait=0, anims=[FadeIn(nl)])
        self.play(LaggedStart(*[FadeIn(c, shift=0.1 * UP) for c in nxt], lag_ratio=0.35), run_time=1.4)

        self.hold()
        self.play(*[FadeOut(m) for m in self.mobjects if m is not self.caption], run_time=0.7)
        title = Text("PEEK", font=FONT, font_size=80, weight=BOLD, color=C_MAP)
        sub = txt("Context Map as an Orientation Cache for Long-Context LLM Agents", 26)
        links = VGroup(VGroup(txt("paper", 22, SOFT), mono("arxiv.org/abs/2605.19932", 20, INK)).arrange(RIGHT, buff=0.3),
                       VGroup(txt("code", 22, SOFT), mono("github.com/zhuohangu/peek", 20, INK)).arrange(RIGHT, buff=0.3))
        links.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        ser = txt("Also in this series: Recursive Language Models, explained", 20, SOFT, slant=ITALIC)
        end = VGroup(title, sub, links, ser).arrange(DOWN, buff=0.4).move_to(UP * 0.5)
        self.say("That's PEEK. The paper and the code are linked below.", wait=0,
                 anims=[FadeIn(end, shift=0.1 * UP)])
        self.wait(2.5)
        self.clear_all()
