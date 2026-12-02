"""A 3Blue1Brown-style explainer about frame sampling for video-language models.

Is a higher frame rate always better? The video argues from first principles:

  S01 A dive, and why its label is a description of motion.
  S02 Frames, tokens and a fixed budget:  N = f x T x n <= B.
  S03 What a higher frame rate buys: below ~2 frames per turn, spin aliases.
  S04 Why maximising it everywhere is wasteful: information is uneven in time.
  S05 The compute bill, and a roadmap of three lenses.
  S06 Lens 1 (acquisition), redundancy: a frame adds only what changed.
  S07 Lens 2 (preservation), the bottleneck: information depends on the question.
  S08 Lens 2, continued: the data-processing and Fano inequalities cap accuracy.
  S09 Lens 3 (utilization), attention dilution: share = f(p, Delta), context rot.
  S10 The fix: importance = change x relevance; water-filling is the ideal.
  S11 Adaptive sampling: a cheap way to pour (inverse CDF).
  S12 Guardrails: keep a floor, take clips, stamp the time, score cheaply.
  S13 What would test this: four experiments, and hypothesis curves (not data).
  S14 Recap: acquisition, preservation, utilization.

The diving example is synthetic (see diver.py): a Diving48-style dive class,
"Back, 3½ somersaults, tuck", from a 10 m platform. No numbers from papers
are shown; every quantity comes from the toy model or from basic physics.

Render everything with ./render.sh, or one scene with
    manim -qh fps_explainer.py S03_Aliasing
"""

from __future__ import annotations

import glob
import os
import subprocess
import tempfile

import numpy as np
from manim import *

import diver as D

# Optional: path to a real Diving48 clip, shown at the start of S1.
REAL_CLIP = os.environ.get("DIVING48_CLIP")

FONT = "CMU Serif"
C_FPS = YELLOW
C_TIME = BLUE
C_TOK = TEAL
C_INFO = GREEN
C_WASTE = RED
C_MISS = ORANGE
C_DIM = GREY_B
C_FAINT = GREY_D
SPIN = 3.0  # turns per second while tucked (diver.OMEGA_TUCK is ~3.0)
TUCK = D.POSES["tuck"]
PHASES = [
    ("ready", 0.0, 1.0),
    ("take-off", 1.0, D.T_TAKEOFF),
    ("flight", D.T_TAKEOFF, D.T_ENTRY),
    ("entry", D.T_ENTRY, 4.25),
    ("ripples", 4.25, D.CLIP_LEN),
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def txt(s: str, size: float = 30, color=WHITE, **kw) -> Text:
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def tag(text: str, size: float = 18) -> Text:
    """A small italic note that marks model-based (not measured) content."""
    return Text(text, font=FONT, font_size=size, color=C_DIM, slant=ITALIC)


def window(t, a, b, e=0.05):
    t = np.asarray(t, dtype=float)
    return 1.0 / (1.0 + np.exp(-(t - a) / e)) / (1.0 + np.exp(-(b - t) / e))


def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def sample_times(f: float, a: float, b: float) -> list[float]:
    n = int(round(f * (b - a)))
    return [a + (k + 0.5) / f for k in range(n)]


def ticks_at(point, ts, color=C_FPS, h=0.2, width=4.0) -> VGroup:
    return VGroup(*[Line(point(t) + h * UP, point(t) + h * DOWN, color=color,
                         stroke_width=width) for t in ts])


def row_of(mobs, gap: float, y: float) -> VGroup:
    return VGroup(*mobs).arrange(RIGHT, buff=gap).move_to([0, y, 0])


def flight_band(line: NumberLine, y_off: float = 0.38, label: bool = True) -> VGroup:
    a, b = line.n2p(D.T_TAKEOFF), line.n2p(D.T_ENTRY)
    band = Rectangle(width=b[0] - a[0], height=0.09, stroke_width=0).set_fill(C_INFO, 0.85)
    band.move_to((a + b) / 2 + y_off * UP)
    g = VGroup(band)
    if label:
        g.add(txt("flight", 22, C_INFO).next_to(band, UP, buff=0.08))
    return g


def clock_readout(clock: ValueTracker) -> VGroup:
    lab = MathTex("t=", font_size=34, color=C_DIM)
    num = DecimalNumber(0.0, num_decimal_places=2, font_size=34, color=C_DIM)
    unit = MathTex(r"\mathrm{s}", font_size=34, color=C_DIM)
    g = VGroup(lab, num, unit).arrange(RIGHT, buff=0.1)
    g.to_corner(UR, buff=0.45)
    num.add_updater(lambda m: m.set_value(clock.get_value()))
    return g


def extract_frames(path: str, fps: int = 15, seconds: float = 8.0, height: int = 540) -> list[str]:
    out = tempfile.mkdtemp(prefix="diving48_")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-t", str(seconds),
                    "-vf", f"fps={fps},scale=-2:{height}", os.path.join(out, "f_%04d.png")], check=True)
    return sorted(glob.glob(os.path.join(out, "f_*.png")))


def importance(t, floor=0.15):
    """Importance for "How many somersaults?": change rate x relevance."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    need = np.array([D.needed_fps_smooth(x) for x in t])
    return need * window(t, D.T_TAKEOFF, D.T_ENTRY) + floor


GRID = np.linspace(0.0, D.CLIP_LEN, 1201)


def cdf_of(q: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(GRID))])
    return c / c[-1]


def inverse_cdf_samples(cdf: np.ndarray, n: int) -> np.ndarray:
    return np.interp((np.arange(n) + 0.5) / n, cdf, GRID)


Q_IMP = importance(GRID)
F_IMP = cdf_of(Q_IMP)
N_SAMPLES = 16
ADAPTIVE = inverse_cdf_samples(F_IMP, N_SAMPLES)
UNIFORM = np.array(sample_times(N_SAMPLES / D.CLIP_LEN, 0.0, D.CLIP_LEN))


def in_flight(ts) -> list[float]:
    return [t for t in ts if D.T_TAKEOFF <= t <= D.T_ENTRY]


class Explainer(Scene):
    """Shared caption handling. Captions sit at the bottom of the frame."""

    TITLE = ""

    def setup(self):
        self.caption = None

    def narrate(self, text: str):
        """Record a line for narration.md (make_narration.sh sets NARRATION_LOG)."""
        log = os.environ.get("NARRATION_LOG")
        if log:
            with open(log, "a") as fh:
                fh.write(f"{type(self).__name__}\t{self.TITLE}\t{' '.join(text.split())}\n")

    def say(self, text: str, wait: float | None = None, t2c=None, anims=(), run_time=0.5):
        self.narrate(text)
        new = txt(text, 30, GREY_A, t2c=t2c or {})
        if new.width > 13.0:
            new.scale_to_fit_width(13.0)
        new.to_edge(DOWN, buff=0.38)
        group = [FadeIn(new, shift=0.08 * UP), *anims]
        if self.caption is not None:
            group.append(FadeOut(self.caption, shift=0.08 * UP))
        self.play(*group, run_time=run_time)
        self.caption = new
        if wait is None:
            wait = max(1.4, 0.3 * len(text.split()))
        if wait > 0:
            self.wait(wait)

    def unsay(self, run_time=0.4):
        if self.caption is not None:
            self.play(FadeOut(self.caption), run_time=run_time)
            self.caption = None

    def clear_all(self, run_time=0.7):
        mobs = list(self.mobjects)
        for m in mobs:
            m.clear_updaters()
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)
        self.remove(*self.mobjects)
        self.caption = None


# --------------------------------------------------------------------------
# S01: the hook
# --------------------------------------------------------------------------
class S01_Hook(Explainer):
    TITLE = "A dive"

    def construct(self):
        title = txt("Is a higher frame rate always better?", 54)
        sub = txt("Frame sampling for video-language models, from first principles", 28, C_DIM)
        VGroup(title, sub).arrange(DOWN, buff=0.45)
        self.play(Write(title), run_time=2.0)
        self.play(FadeIn(sub, shift=0.15 * UP))
        self.wait(2.0)
        self.play(FadeOut(title), FadeOut(sub))
        if REAL_CLIP:
            self.real_clip(REAL_CLIP)

        clock = ValueTracker(0.0)
        back, front = D.world_back(), D.world_front()
        diver = always_redraw(lambda: D.diver_at(clock.get_value()))
        splash = always_redraw(lambda: D.splash_at(clock.get_value()))
        readout = clock_readout(clock)
        self.play(FadeIn(back), FadeIn(front), FadeIn(readout))
        self.add(back, diver, front, splash)
        self.say("Here is a dive, in real time.", wait=0.4)
        self.play(clock.animate.set_value(D.CLIP_LEN), run_time=D.CLIP_LEN, rate_func=linear)
        self.say("Blink and you miss it: the flight lasts about a second and a half.", wait=1.6)

        slow = txt("slow motion ×4", 26, C_FPS).next_to(readout, DOWN, aligned_edge=RIGHT, buff=0.2)
        clock.set_value(1.7)
        self.play(FadeIn(slow), run_time=0.4)
        card = self.label_card()
        self.say("In Diving48, a model has to name the dive: one of 48 classes.", wait=0)
        self.play(clock.animate.set_value(4.1),
                  LaggedStart(*[FadeIn(m, shift=0.1 * RIGHT) for m in card], lag_ratio=0.3),
                  run_time=9.6, rate_func=linear)
        self.say("Every part of the label describes motion.\nA single frame shows a pose, not a dive.", wait=2.8)
        self.say("So should a model simply watch at a higher frame rate?", wait=2.2)
        self.clear_all()

    def real_clip(self, path: str, fps: int = 15):
        paths = extract_frames(path, fps=fps)
        if not paths:
            return
        imgs = [ImageMobject(p).scale_to_fit_width(9.0).move_to([0, 0.35, 0]) for p in paths]
        label = txt("A real clip from Diving48", 30, C_DIM).next_to(imgs[0], UP, buff=0.25)
        self.play(FadeIn(imgs[0]), FadeIn(label))
        cur = imgs[0]
        for im in imgs[1:]:
            self.remove(cur)
            self.add(im)
            cur = im
            self.wait(1 / fps)
        self.say("Below, a stylized diver stands in for clips like this,\nso that every number is under our control.",
                 wait=1.0)
        self.play(FadeOut(cur), FadeOut(label))
        self.unsay()

    def label_card(self):
        q = txt("Which dive is this?", 36)
        spec = [("Back", "seen at take-off", BLUE_B), ("3½ somersaults", "seen in flight", C_INFO),
                ("no twist", "seen in flight", C_INFO), ("tuck", "seen in flight", C_INFO)]
        chips, notes = [], []
        for label, note, col in spec:
            t = txt(label, 30)
            chips.append(VGroup(SurroundingRectangle(t, color=col, buff=0.14, corner_radius=0.1,
                                                     stroke_width=2.5), t))
            notes.append(txt("← " + note, 24, C_DIM))
        col_chips = VGroup(*chips).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        block = VGroup(q, col_chips).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        block.to_edge(LEFT, buff=0.75).shift(0.5 * UP)
        x_note = max(c.get_right()[0] for c in chips) + 0.3
        for c, n in zip(chips, notes):
            n.move_to([x_note + n.width / 2, c.get_center()[1], 0])
        return [q, *[VGroup(c, n) for c, n in zip(chips, notes)]]


# --------------------------------------------------------------------------
# S02: frames, tokens and the budget
# --------------------------------------------------------------------------
class S02_Budget(Explainer):
    TITLE = "Frames, tokens and a budget"

    W = 11.6
    Y_LINE, Y_ROW, Y_BAR = 1.5, -0.1, -1.75

    def construct(self):
        line = NumberLine(x_range=[0, 6, 1], length=self.W, include_numbers=True, font_size=24,
                          color=GREY_B).move_to([0, self.Y_LINE, 0])
        tlab = txt("time (s)", 22, C_DIM).next_to(line, RIGHT, buff=0.2)
        band = flight_band(line)
        self.play(Create(line), FadeIn(tlab), FadeIn(band))
        self.say("A video model never watches the video itself.\nIt sees frames, sampled from it.", wait=0.2)

        ts = sample_times(1, 1.0, 5.0)
        cover = self.coverage(line, 1.0, 5.0)
        ticks = ticks_at(line.n2p, ts)
        frames = row_of([D.snapshot(t, 2.6) for t in ts], 0.3, self.Y_ROW)
        links = self.links(ticks, frames)
        self.play(FadeIn(cover), LaggedStart(*[GrowFromCenter(k) for k in ticks], lag_ratio=0.2))
        self.play(LaggedStart(*[FadeIn(f, shift=0.2 * DOWN) for f in frames], lag_ratio=0.2),
                  Create(links), run_time=1.6)
        self.wait(1.2)

        self.say("Each frame is cut into patches, called tokens.", wait=0.2)
        grids = VGroup(*[self.grid_over(f, 16, 10) for f in frames])
        self.play(Create(grids), run_time=1.4)
        pix = row_of([D.pixel_frame(t, 2.6, 16, 10) for t in ts], 0.3, self.Y_ROW)
        self.play(FadeOut(frames), FadeOut(grids), FadeIn(pix), run_time=1.0)
        self.wait(0.8)

        eq = MathTex("N", "=", "f", r"\times", "T", r"\times", "n", r"\le", "B", font_size=50)
        for i, c in ((2, C_FPS), (4, C_TIME), (6, C_TOK)):
            eq[i].set_color(c)
        eq.move_to([-3.5, 3.4, 0])
        legend = txt("f frames per second  ·  T seconds covered  ·  n tokens per frame  ·  B token budget",
                     21, C_DIM, t2c={"f frames per second": C_FPS, "T seconds covered": C_TIME,
                                     "n tokens per frame": C_TOK})
        legend.move_to([0, 2.78, 0])
        nums = self.numbers(1, 4, 160)
        bar_label = txt("token budget   B = 640", 22).move_to([0, self.Y_BAR + 0.42, 0]).align_to(line, LEFT)
        outline, segs = self.budget_bar(4)
        self.say("The model has a fixed budget of tokens, set by its context and compute.", wait=0)
        self.play(Write(eq), FadeIn(legend), run_time=1.6)
        self.play(FadeIn(bar_label), Create(outline), LaggedStart(*[GrowFromEdge(s, LEFT) for s in segs],
                                                                  lag_ratio=0.25), FadeIn(nums), run_time=1.6)
        self.wait(2.2)

        state = dict(ticks=ticks, frames=pix, links=links, segs=segs, nums=nums, cover=cover)

        def go(f, a, b, cols, rows, w, gap, n_tok, T_sec, caption, wait=2.4):
            ts = sample_times(f, a, b)
            new_ticks = ticks_at(line.n2p, ts)
            new_frames = row_of([D.pixel_frame(t, w, cols, rows) for t in ts], gap, self.Y_ROW)
            new_links = self.links(new_ticks, new_frames)
            _, new_segs = self.budget_bar(len(ts))
            new_nums = self.numbers(f, T_sec, n_tok)
            new_cover = self.coverage(line, a, b)
            self.say(caption, wait=0)
            self.play(Transform(state["ticks"], new_ticks), FadeOut(state["frames"]), FadeIn(new_frames),
                      Transform(state["links"], new_links), Transform(state["segs"], new_segs),
                      Transform(state["nums"], new_nums), Transform(state["cover"], new_cover),
                      run_time=1.6)
            state["frames"] = new_frames
            self.wait(wait)

        go(2, 1.0, 5.0, 11, 7, 1.35, 0.11, 80, 4,
           "Double the frame rate, and each frame must make do with half the tokens.")
        self.play(Indicate(state["nums"][2]), Indicate(state["nums"][6]), run_time=1.2)
        go(4, 1.0, 5.0, 8, 5, 0.68, 0.05, 40, 4,
           "Double it again, and the diver dissolves into a few blocks.")
        go(4, 2.5, 3.5, 16, 10, 2.6, 0.3, 160, 1,
           "Or keep the detail, and watch only one second of the clip.")
        self.say("A higher frame rate is never free:\nit is paid for with detail, or with coverage.", wait=0,
                 t2c={"detail": C_TOK, "coverage": C_TIME})
        self.play(Circumscribe(eq[2:7], color=C_FPS, time_width=0.6), run_time=1.6)
        self.wait(2.4)
        self.clear_all()

    def coverage(self, line, a, b):
        x0, x1 = line.n2p(a)[0], line.n2p(b)[0]
        r = Rectangle(width=x1 - x0, height=0.46, stroke_color=C_TIME, stroke_width=2)
        return r.set_fill(C_TIME, 0.16).move_to([(x0 + x1) / 2, self.Y_LINE, 0])

    def links(self, ticks, frames):
        return VGroup(*[Line(k.get_bottom(), f.get_top(), stroke_width=1.5, color=C_FAINT)
                        for k, f in zip(ticks, frames)])

    def grid_over(self, frame, cols, rows):
        w, h = frame.width, frame.height
        c = frame.get_center()
        g = VGroup()
        for i in range(1, cols):
            x = c[0] - w / 2 + i * w / cols
            g.add(Line([x, c[1] - h / 2, 0], [x, c[1] + h / 2, 0], stroke_width=1, color=C_TOK))
        for j in range(1, rows):
            y = c[1] - h / 2 + j * h / rows
            g.add(Line([c[0] - w / 2, y, 0], [c[0] + w / 2, y, 0], stroke_width=1, color=C_TOK))
        return g

    def numbers(self, f, T_sec, n):
        m = MathTex("640", "=", str(f), r"\times", str(T_sec), r"\times", str(n), font_size=50)
        m[2].set_color(C_FPS)
        m[4].set_color(C_TIME)
        m[6].set_color(C_TOK)
        return m.move_to([3.6, 3.4, 0])

    def budget_bar(self, k):
        outline = Rectangle(width=self.W, height=0.42, stroke_color=WHITE, stroke_width=2)
        outline.move_to([0, self.Y_BAR, 0])
        gap = 0.04
        w = (self.W - gap * (k + 1)) / k
        segs = VGroup()
        for i in range(k):
            s = Rectangle(width=w, height=0.3, stroke_width=0).set_fill(C_TOK, 0.9 if i % 2 == 0 else 0.55)
            s.move_to([-self.W / 2 + gap + w / 2 + i * (w + gap), self.Y_BAR, 0])
            segs.add(s)
        return outline, segs


# --------------------------------------------------------------------------
# S03: what a higher frame rate buys (aliasing)
# --------------------------------------------------------------------------
class S03_Aliasing(Explainer):
    TITLE = "What a higher frame rate buys"

    SLOWMO = 6.0

    def construct(self):
        self.part_strobe()
        self.part_wheel()
        self.part_rule()

    # -- 2 fps versus 12 fps over the flight --------------------------------
    def part_strobe(self):
        back, front = D.world_back(), D.world_front()
        path = ParametricFunction(lambda u: np.array([*D.com_at(u), 0.0]),
                                  t_range=[D.T_TAKEOFF, D.T_ENTRY], stroke_width=2, color=C_FAINT)
        path = DashedVMobject(path, num_dashes=45)
        stand = D.diver_at(0.0)
        self.play(FadeIn(back), FadeIn(front), FadeIn(stand))
        self.add(back, stand, front)
        self.say("First: what does a higher frame rate buy?\nLet's sample only the flight.", wait=0.3)
        self.play(FadeOut(stand), Create(path), run_time=1.2)

        ts2 = sample_times(2, D.T_TAKEOFF, D.T_ENTRY)
        dots2 = VGroup(*[Dot([*D.com_at(t), 0], radius=0.06, color=C_FPS) for t in ts2])
        ghosts2 = VGroup(*[D.diver_at(t) for t in ts2])
        head2 = txt("2 frames per second", 36, C_FPS).move_to([-3.7, 3.1, 0])
        strip2 = VGroup(*[D.snapshot(t, 1.9, zoom=1.9) for t in ts2]).arrange(RIGHT, buff=0.2)
        strip2.next_to(head2, DOWN, buff=0.4)
        self.say("At 2 frames per second, the whole flight is three poses.", wait=0)
        self.play(FadeIn(head2), LaggedStart(*[AnimationGroup(GrowFromCenter(d), FadeIn(g))
                                               for d, g in zip(dots2, ghosts2)], lag_ratio=0.4),
                  run_time=1.6)
        self.play(LaggedStart(*[FadeIn(s, shift=0.2 * UP) for s in strip2], lag_ratio=0.3), run_time=1.2)
        qm = txt("How many somersaults?", 32).next_to(strip2, DOWN, buff=0.45)
        self.play(Write(qm))
        self.say("Half a turn? One and a half? Two and a half?\nThese frames can't tell them apart.", wait=2.6)

        ts12 = sample_times(12, D.T_TAKEOFF, D.T_ENTRY)
        dots12 = VGroup(*[Dot([*D.com_at(t), 0], radius=0.045, color=C_FPS) for t in ts12])
        head12 = txt("12 frames per second", 36, C_FPS).move_to([-3.7, 3.1, 0])
        strip12 = VGroup(*[D.snapshot(t, 1.05, zoom=1.9) for t in ts12])
        strip12.arrange_in_grid(rows=3, cols=6, buff=(0.08, 0.12)).next_to(head12, DOWN, buff=0.35)
        self.say("At 12 frames per second, each frame is a quarter turn later.", wait=0)
        self.play(FadeOut(VGroup(head2, strip2, qm, ghosts2, dots2)), FadeIn(head12), run_time=0.8)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots12], lag_ratio=0.08),
                  LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in strip12], lag_ratio=0.08), run_time=2.6)
        self.say("Now you can follow every turn, and count three and a half.", wait=2.4)
        self.clear_all()

    # -- the wagon-wheel effect -------------------------------------------
    def part_wheel(self):
        H = 2.5
        c_true = np.array([-4.5, 0.55, 0.0])
        c_seen = np.array([-0.35, 0.55, 0.0])
        c_dial = np.array([4.35, 0.55, 0.0])
        R = 1.25
        phi = ValueTracker(0.35)
        alpha0 = np.arctan2(*(D.place(TUCK, 0.0, np.zeros(2), 1.0)["C"])[::-1])

        def alpha(ph):
            return alpha0 + ph

        def on_dial(a, r=R):
            return c_dial + r * np.array([np.cos(a), np.sin(a), 0.0])

        true_d = always_redraw(lambda: D.diver_pose(TUCK, phi.get_value(), c_true, H))
        lab_true = txt("what happens", 30, C_DIM).move_to(c_true + 2.15 * UP)
        slow = txt("slow motion ×6", 22, C_DIM).move_to(c_true + 1.65 * DOWN)
        box = RoundedRectangle(width=2.9, height=2.7, corner_radius=0.15, color=C_FPS,
                               stroke_width=2.5).move_to(c_seen)
        lab_seen = txt("what the model sees", 30, C_FPS).move_to(c_seen + 2.15 * UP)
        dial = Circle(radius=R, color=GREY_C, stroke_width=2).move_to(c_dial)
        hub = Dot(c_dial, radius=0.04, color=GREY_C)
        lab_dial = txt("head position in each frame", 26, C_DIM).move_to(c_dial + 2.15 * UP)
        tracer = always_redraw(lambda: Dot(on_dial(alpha(phi.get_value())), radius=0.07, color=GREY_A))
        spin = Arc(radius=1.45, start_angle=-0.4, angle=1.6, arc_center=c_true, color=C_INFO,
                   stroke_width=4).add_tip(tip_length=0.2)
        spin_lab = txt("backward", 24, C_INFO).next_to(spin, RIGHT, buff=0.1).shift(0.3 * UP)

        self.play(FadeIn(lab_true), FadeIn(true_d), FadeIn(slow))
        self.say("Zoom in on the tuck. The diver spins backward, about 3 turns per second.", wait=0)
        self.play(phi.animate.increment_value(2 * np.pi * SPIN / self.SLOWMO * 2.5), Create(spin),
                  FadeIn(spin_lab), run_time=2.5, rate_func=linear)
        self.play(FadeIn(lab_seen), Create(box), FadeIn(lab_dial), Create(dial), FadeIn(hub), FadeIn(tracer),
                  phi.animate.increment_value(2 * np.pi * SPIN / self.SLOWMO * 1.2), run_time=1.2,
                  rate_func=linear)

        def readout(fps, per_frame, verdict, color):
            t = txt(f"{fps} frames/s   ·   {per_frame} turn between frames   ·   looks {verdict}", 30,
                    t2c={f"{fps} frames/s": C_FPS, f"looks {verdict}": color})
            return t.move_to([0, -1.85, 0])

        def run(fps, n, per_frame, verdict, color, caption):
            step = 2 * np.pi * SPIN / fps
            disp = self.SLOWMO / fps
            info = readout(fps, per_frame, verdict, color)
            self.say(caption, wait=0)
            self.play(FadeIn(info), run_time=0.5)
            seen, prev = None, None
            marks = VGroup()
            for k in range(n):
                ph = phi.get_value()
                a = alpha(ph)
                new_seen = D.diver_pose(TUCK, ph, c_seen, H)
                mark = Dot(on_dial(a), radius=0.085, color=C_FPS)
                label = txt(str(k + 1), 20, C_FPS).move_to(on_dial(a, R + 0.3 + 0.22 * (k if fps == 3 else 0)))
                anims = [FadeIn(mark, scale=1.6), FadeIn(label)]
                if prev is not None:
                    d = wrap_angle(a - prev)
                    if abs(d) > 0.05:
                        arc = Arc(radius=R - 0.28, start_angle=prev, angle=d, arc_center=c_dial,
                                  color=color, stroke_width=5).add_tip(tip_length=0.16)
                        anims.append(Create(arc))
                        marks.add(arc)
                if seen is not None:
                    self.remove(seen)
                self.add(new_seen)
                seen = new_seen
                marks.add(mark, label)
                flash = box.copy().set_stroke(C_FPS, width=7)
                anims.append(FadeOut(flash))
                self.play(phi.animate.increment_value(step), *anims, run_time=disp, rate_func=linear)
                prev = a
            self.wait(1.4)
            self.play(FadeOut(marks), FadeOut(seen), FadeOut(info), run_time=0.6)

        run(12, 7, "¼", "backward ✓", C_INFO, "Sample at 12 frames per second: a quarter turn between frames.")
        run(4, 6, "¾", "forward ✗", C_WASTE,
            "At 4 frames per second, each step is ¾ turn backward, which looks like ¼ turn forward.")
        self.say("A backward spin now looks like a forward one, and the label would change.", wait=1.8)
        run(3, 4, "1", "frozen ✗", C_WASTE, "At 3 frames per second, it lands on the same pose every time.")
        self.say("This is the wagon-wheel effect, and it is why spinning wheels\nlook like they turn backward on film.",
                 wait=2.6)
        self.clear_all()

    # -- the sampling rule, from physics --------------------------------------
    def part_rule(self):
        rule = MathTex(r"f_{\text{sample}}", ">", "2", r"\times", r"f_{\text{spin}}", font_size=66)
        rule[0].set_color(C_FPS)
        rule[4].set_color(C_INFO)
        rule.move_to([0, 3.2, 0])
        expl = txt("With no prior knowledge, it takes more than two frames per turn\nto tell which way it spins.", 28)
        expl.next_to(rule, DOWN, buff=0.22)
        name = txt("(the Nyquist rate, for a steady periodic spin)", 24, C_DIM).next_to(expl, DOWN, buff=0.1)
        self.say("The rule behind all three cases, for a steady spin:", wait=0, anims=[Write(rule)], run_time=1.4)
        self.play(FadeIn(expl), FadeIn(name))
        self.wait(2.2)

        lines = VGroup(
            MathTex(r"t_{\text{fall}}", "=", r"\sqrt{2h/g}", "=",
                    r"\sqrt{2 \times 10\,\text{m} \,/\, 9.8\,\text{m/s}^2}", r"\approx 1.4\,\text{s}"),
            MathTex(r"f_{\text{spin}}", r"\approx", r"\frac{3.5\ \text{turns}}{1.4\ \text{s}}",
                    r"\approx 2.5\ \text{turns/s}", r"\quad (\approx 3\ \text{while tucked})"),
            MathTex(r"f_{\text{sample}}", ">", r"2 \times 3", "=", r"6\ \text{fps}",
                    r"\quad (\text{rule of thumb: } \approx 12\ \text{fps})"),
        ).arrange(DOWN, buff=0.38, aligned_edge=LEFT).scale(0.85)
        lines.move_to([0, -0.55, 0])
        lines[0][0].set_color(C_TIME)
        lines[1][0].set_color(C_INFO)
        lines[2][0].set_color(C_FPS)
        est = tag("order-of-magnitude estimate: a steady spin, a fall from rest (take-off speed ignored)", 20)
        est.move_to([0, 1.15, 0])
        self.say("How fast does a diver spin? Start with the fall from 10 meters.", wait=0, anims=[FadeIn(est)])
        self.play(Write(lines[0]), run_time=1.8)
        self.wait(1.2)
        self.say("Three and a half turns in that time: about 3 turns per second while tucked.", wait=0)
        self.play(Write(lines[1]), run_time=1.8)
        self.wait(1.2)
        self.say("So, in this model: more than 6 frames per second to see the direction,\nand about 12 to follow the spin.", wait=0)
        self.play(Write(lines[2]), run_time=1.8)
        self.wait(1.4)
        typical = txt("Common video-LLM settings sample 1 to 2 frames per second.", 30, C_WASTE)
        typical.next_to(lines, DOWN, buff=0.45)
        self.play(FadeIn(typical, shift=0.1 * UP))
        self.wait(1.6)
        self.play(FadeOut(lines), FadeOut(typical), FadeOut(est), run_time=0.6)
        self.priors()
        self.say("These are order-of-magnitude numbers. Real motion isn't band-limited:\n"
                 "read them as a guide, not as a strict minimum for real videos or models.", wait=3.2)
        self.say("Still, the point stands: where fast motion carries the evidence,\ndense sampling can be essential.",
                 wait=2.6)
        self.clear_all()

    # -- what prior knowledge buys ------------------------------------------------
    def priors(self):
        spec = [("nothing", r"f_{\text{sample}} > 2\,f_{\text{spin}}", "> 6 fps"),
                ("the spin direction", r"f_{\text{sample}} > f_{\text{spin}}", "> 3 fps"),
                ("a range of spin rates", r"f_{\text{sample}} > f_{\max} - f_{\min}", "fewer still")]
        xs = (-4.3, 0.7, 4.9)
        heads = VGroup(txt("what the observer knows", 24, C_DIM).move_to([xs[0], 0.95, 0]),
                       txt("condition", 24, C_DIM).move_to([xs[1], 0.95, 0]),
                       txt("this dive (3 turns/s)", 24, C_DIM).move_to([xs[2], 0.95, 0]))
        rows = VGroup()
        for i, (know, cond, val) in enumerate(spec):
            y = 0.25 - 0.85 * i
            rows.add(VGroup(txt(know, 28).move_to([xs[0], y, 0]),
                            MathTex(cond, font_size=38).move_to([xs[1], y, 0]),
                            txt(val, 28, C_FPS).move_to([xs[2], y, 0])))
        self.say("The factor of two is the price of not knowing the direction:\n"
                 "a ¾-turn step backward looks exactly like a ¼-turn step forward.", wait=0)
        self.play(FadeIn(heads), FadeIn(rows[0], shift=0.1 * RIGHT), run_time=1.0)
        self.wait(2.4)
        self.say("Know the direction, and more than one frame per turn is enough:\n"
                 "at 4 fps, a model that knows it's a back dive reads the ¾ step correctly.", wait=0)
        self.play(FadeIn(rows[1], shift=0.1 * RIGHT), run_time=0.8)
        self.wait(3.2)
        self.say("Know a range of plausible spin rates, and fewer frames still:\n"
                 "two rates are confused only if they differ by a multiple of the frame rate.", wait=0)
        self.play(FadeIn(rows[2], shift=0.1 * RIGHT), run_time=0.8)
        self.wait(3.0)
        self.say("Physics supplies such priors. In the air, angular momentum is conserved:\n"
                 "the spin cannot reverse, and its rate changes only with the body's shape.", wait=3.2)
        self.play(FadeOut(heads), FadeOut(rows), run_time=0.6)

        def stance(x, theta, sign, label, col):
            c = np.array([x, -0.35, 0.0])
            body = D.diver_pose(D.POSES["arms_up"], theta, c, 1.9)
            start = PI / 2 - 0.25 * sign
            arc = Arc(radius=1.25, start_angle=start, angle=1.5 * sign, arc_center=c, color=col,
                      stroke_width=4).add_tip(tip_length=0.2)
            lab = txt(label, 26, col).move_to(c + 1.55 * DOWN)
            return VGroup(body, arc, lab)

        back = stance(-2.6, 0.15, 1, "Back: spins backward", C_INFO)
        inward = stance(2.6, -0.15, -1, "Inward: spins forward", BLUE_B)
        same = txt("same stance, facing the board", 22, C_DIM).move_to([0, 0.95, 0])
        self.say("But the direction must be seen somewhere. Back and inward dives share a stance\n"
                 "and spin opposite ways: the evidence is in the take-off.", wait=0)
        self.play(FadeIn(same), FadeIn(back[0]), FadeIn(inward[0]), run_time=0.8)
        self.play(Create(back[1]), Create(inward[1]), FadeIn(back[2]), FadeIn(inward[2]), run_time=1.2)
        self.wait(3.0)
        self.say("So priors don't remove the need for frames; they move it toward the take-off.\n"
                 "One more reason to place frames where the evidence is.", wait=3.2)
        self.play(FadeOut(back), FadeOut(inward), FadeOut(same), run_time=0.6)


# --------------------------------------------------------------------------
# S04: information is uneven in time
# --------------------------------------------------------------------------
class S04_Uneven(Explainer):
    TITLE = "Information is uneven in time"

    def construct(self):
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 14, 2], x_length=11.4, y_length=3.0, tips=False,
                  axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22,
                               "stroke_width": 2})
        ax.move_to([0.35, -0.1, 0])
        xl = txt("time (s)", 22, C_DIM).next_to(ax.x_axis, DOWN, buff=0.38).align_to(ax.x_axis, RIGHT)
        yl = txt("frames per second needed", 22, C_INFO).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.45)
        ts = [0.25 + 0.5 * k for k in range(12)]
        strip = VGroup(*[D.snapshot(t, 0.86).move_to([ax.c2p(t, 0)[0], 2.8, 0]) for t in ts])
        bands, labels = VGroup(), VGroup()
        for name, a, b in PHASES:
            x0, x1 = ax.c2p(a, 0)[0], ax.c2p(b, 0)[0]
            col = C_INFO if name == "flight" else C_DIM
            r = Rectangle(width=x1 - x0, height=ax.y_length, stroke_width=0)
            r.set_fill(C_INFO if name == "flight" else BLACK, 0.12 if name == "flight" else 0.0)
            r.move_to([(x0 + x1) / 2, ax.c2p(0, 7)[1], 0])
            bands.add(r)
            if b < D.CLIP_LEN:
                bands.add(DashedLine([x1, ax.c2p(0, 0)[1], 0], [x1, ax.c2p(0, 14)[1], 0],
                                     color=C_FAINT, stroke_width=1.5))
            labels.add(txt(name, 22, col).move_to([(x0 + x1) / 2, 1.95, 0]))

        self.say("But a clip is not all flight.", wait=0)
        self.play(LaggedStart(*[FadeIn(s) for s in strip], lag_ratio=0.08), run_time=1.6)
        self.play(FadeIn(labels), FadeIn(bands), run_time=0.8)
        self.wait(1.0)
        self.say("How many frames per second does each moment need? Enough that nothing\n"
                 "moves more than about a quarter turn between frames.", wait=0)
        m_tag = tag("illustrative model: a frame per quarter turn")
        m_tag.move_to(ax.c2p(0.1, 13.4), aligned_edge=LEFT)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(m_tag), run_time=1.4)
        curve = ax.plot(D.needed_fps_smooth, x_range=[0, 6, 0.01], color=C_INFO, stroke_width=4)
        self.play(Create(curve), run_time=3.0)
        self.wait(1.6)
        self.say("Still moments need almost nothing. The spinning flight needs about twelve.", wait=2.2)

        top = 12
        line12 = DashedLine(ax.c2p(0, top), ax.c2p(6, top), color=C_FPS, stroke_width=3)
        lab12 = txt("uniform 12 fps", 22, C_FPS).next_to(line12, UP, buff=0.08).align_to(line12, RIGHT)
        capped = ax.plot(lambda x: min(D.needed_fps_smooth(x), top), x_range=[0, 6, 0.01])
        flat = ax.plot(lambda x: top, x_range=[0, 6, 0.01])
        waste = ax.get_area(flat, x_range=(0, 6), bounded_graph=capped, color=C_WASTE, opacity=0.35)
        useful = ax.get_area(curve, x_range=(0, 6), color=C_INFO, opacity=0.35)
        n_need = D.frames_needed()
        tally = VGroup(
            txt(f"paid for:  6 s × 12 = {6 * top} frames", 24, C_FPS),
            txt(f"needed:  ≈ {n_need:.0f} frames  (the green area)", 24, C_INFO),
        ).arrange(RIGHT, buff=0.8)
        tally.move_to([-0.6, -2.6, 0])
        self.say("Sample everything at the flight's rate, and most of what you pay for is wasted.", wait=0)
        self.play(Create(line12), FadeIn(lab12), run_time=1.0)
        self.play(FadeIn(waste), FadeIn(useful), run_time=1.2)
        self.play(FadeIn(tally, shift=0.1 * UP))
        self.wait(2.8)

        line2 = DashedLine(ax.c2p(0, 2), ax.c2p(6, 2), color=C_MISS, stroke_width=3)
        lab2 = txt("uniform 2 fps", 22, C_MISS).next_to(line2, UP, buff=0.08).align_to(line2, RIGHT)
        raised = ax.plot(lambda x: max(D.needed_fps_smooth(x), 2), x_range=[0, 6, 0.01])
        floor2 = ax.plot(lambda x: 2, x_range=[0, 6, 0.01])
        missed = ax.get_area(raised, x_range=(0, 6), bounded_graph=floor2, color=C_MISS, opacity=0.45)
        miss_lab = txt("aliased", 26, C_MISS).move_to(ax.c2p(2.95, 7.0))
        self.say("Sample slowly instead, and the take-off and flight are aliased.", wait=0)
        self.play(FadeOut(waste), FadeOut(useful), FadeOut(tally), FadeOut(line12), FadeOut(lab12),
                  Create(line2), FadeIn(lab2), run_time=1.0)
        self.play(FadeIn(missed), FadeIn(miss_lab), run_time=1.0)
        self.wait(2.2)
        self.say("Any constant frame rate is wrong somewhere:\ntoo slow for fast moments, or too fast for still ones.",
                 wait=3.0, t2c={"too slow": C_MISS, "too fast": C_FPS})
        self.broadcast(ax, curve, strip, labels, bands, xl, yl, line2, lab2, missed, miss_lab, m_tag)

    def broadcast(self, ax, *old):
        self.say("Now stretch the clip into a full broadcast.", wait=0)
        self.play(*[FadeOut(m) for m in old], FadeOut(ax), run_time=0.8)
        ax2 = Axes(x_range=[0, 60, 10], y_range=[0, 14, 7], x_length=11.4, y_length=2.6, tips=False,
                   axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22, "stroke_width": 2})
        ax2.move_to([0.35, 0.55, 0])
        xl2 = txt("time (minutes)", 22, C_DIM).next_to(ax2.x_axis, DOWN, buff=0.38).align_to(ax2.x_axis, RIGHT)
        rng = np.random.default_rng(3)
        centers = np.cumsum(rng.uniform(1.6, 3.4, 30))
        centers = centers[centers < 59]

        def need(x):
            return 0.6 + 12.0 * np.exp(-0.5 * ((x - centers) / 0.07) ** 2).sum()

        curve2 = ax2.plot(need, x_range=[0, 60, 0.01], color=C_INFO, stroke_width=2.5)
        line = DashedLine(ax2.c2p(0, 12), ax2.c2p(60, 12), color=C_FPS, stroke_width=3)
        flat = ax2.plot(lambda x: 12, x_range=[0, 60, 0.05])
        capped = ax2.plot(lambda x: min(need(x), 12), x_range=[0, 60, 0.01])
        waste = ax2.get_area(flat, x_range=(0, 60), bounded_graph=capped, color=C_WASTE, opacity=0.35)
        note = tag("illustrative: one spike per dive, widths not to scale", 20).next_to(ax2, UP, buff=0.1).align_to(ax2, LEFT)
        self.play(Create(ax2), FadeIn(xl2), run_time=1.0)
        self.play(Create(curve2), FadeIn(note), run_time=2.0)
        self.play(Create(line), FadeIn(waste), run_time=1.2)
        ratio = MathTex(r"\frac{\text{frames paid for}}{\text{frames needed}}", r"\approx",
                        r"\frac{\text{peak rate}}{\text{average need}}", font_size=46)
        ratio[2].set_color(C_FPS)
        ratio.move_to([0, -2.05, 0])
        self.play(Write(ratio), run_time=1.6)
        self.say("The waste is the peak rate divided by the average need.\nThe rarer the action, the bigger the waste.",
                 wait=3.0)
        self.clear_all()


# --------------------------------------------------------------------------
# S05: the bill, and a roadmap of three lenses
# --------------------------------------------------------------------------
class S05_Cost(Explainer):
    TITLE = "The bill, and three lenses"

    PW, PH = 6.65, 2.55

    def panel(self, center, heading):
        box = RoundedRectangle(width=self.PW, height=self.PH, corner_radius=0.15, color=GREY_C,
                               stroke_width=2).move_to(center)
        head = txt(heading, 28, C_FPS).next_to(box.get_corner(UL), DR, buff=0.2)
        return box, head

    def construct(self):
        title = txt("What maximizing the frame rate costs", 40).to_edge(UP, buff=0.4)
        centers = [np.array([-3.45, 0.55, 0]), np.array([3.45, 0.55, 0])]
        self.say("A higher frame rate also comes with a bill.", wait=0, anims=[FadeIn(title)])
        self.wait(0.8)

        # 1 compute: every frame goes through decoding and the vision encoder
        box, head = self.panel(centers[0], "1 · Compute")
        c = centers[0]
        stages = VGroup(*[VGroup(RoundedRectangle(width=1.5, height=0.62, corner_radius=0.1, color=GREY_B,
                                                  stroke_width=2), txt(name, 20))
                          for name in ("decode", "vision\nencoder", "language\nmodel")])
        for st in stages:
            st[1].move_to(st[0])
        stages.arrange(RIGHT, buff=0.55).move_to(c + 0.1 * DOWN)
        arrows = VGroup(*[Arrow(stages[i].get_right(), stages[i + 1].get_left(), buff=0.06,
                                stroke_width=3, max_tip_length_to_length_ratio=0.3, color=GREY_B)
                          for i in range(2)])
        cost1 = MathTex(r"\text{cost} \propto f", font_size=36).move_to(c + 0.85 * DOWN)
        cost1[0][-1].set_color(C_FPS)
        y_stream = stages.get_top()[1] + 0.25
        stream = VGroup(*[Square(0.16, stroke_width=0).set_fill(C_TOK, 0.9) for _ in range(8)])
        for i, sq in enumerate(stream):
            sq.move_to([stages[0].get_left()[0] + 0.12 + 0.18 * i, y_stream, 0])
        self.play(Create(box), FadeIn(head), FadeIn(stages), GrowArrow(arrows[0]), GrowArrow(arrows[1]))
        self.say("Every frame is decoded and run through the vision encoder,\neven if it gets merged away later.",
                 wait=0)
        self.play(FadeIn(stream), run_time=0.4)
        self.play(LaggedStart(*[sq.animate.move_to([stages[2].get_center()[0], y_stream, 0]).set_opacity(0)
                                for sq in stream], lag_ratio=0.15), run_time=2.4)
        self.play(Write(cost1))
        self.wait(1.4)

        # 2 attention: N tokens make N^2 pairs
        box2, head2 = self.panel(centers[1], "2 · Attention")
        c2 = centers[1] + 0.2 * DOWN
        cell = 0.2

        def grid(n):
            g = VGroup(*[Square(cell, stroke_width=1, stroke_color=BLACK).set_fill(C_TOK, 0.75)
                         for _ in range(n * n)])
            g.arrange_in_grid(rows=n, cols=n, buff=0)
            return g

        g4 = grid(4).move_to(c2 + 1.6 * LEFT)
        g8 = grid(8).move_to(c2 + 1.6 * LEFT)
        lab4 = MathTex(r"N", font_size=30).next_to(g4, DOWN, buff=0.1)
        cost2 = MathTex(r"\text{cost} \propto N^2", font_size=36).move_to(c2 + 1.45 * RIGHT + 0.25 * UP)
        cost2_b = txt("2× frames → 4× work", 24, C_DIM).next_to(cost2, DOWN, buff=0.25)
        self.play(Create(box2), FadeIn(head2), FadeIn(g4), FadeIn(lab4))
        self.say("Attention compares every token with every other token.", wait=0)
        self.play(Write(cost2))
        self.play(ReplacementTransform(g4, g8), lab4.animate.next_to(g8, DOWN, buff=0.1).set_opacity(0),
                  run_time=1.4)
        self.play(FadeIn(cost2_b))
        self.wait(1.4)

        # roadmap: three lenses
        self.say("Those are the obvious costs. But extra frames can also make answers worse,\n"
                 "and three lenses show why.", wait=0)
        self.wait(1.6)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not title and m is not self.caption], run_time=0.7)
        spec = [("1", "Redundancy", "acquisition: how much new information each frame carries"),
                ("2", "The bottleneck", "preservation: how much about the answer survives the budget"),
                ("3", "Attention dilution", "utilization: how much of it a model can actually use")]
        names = [txt(name, 34) for _, name, _ in spec]
        x_desc = -5.2 + max(nm.width for nm in names) + 0.6
        lines = VGroup()
        for i, ((n, _, desc), nm) in enumerate(zip(spec, names)):
            y = 1.3 - 1.15 * i
            num = txt(n, 36, C_FPS).move_to([-5.75, y, 0])
            nm.move_to([-5.2 + nm.width / 2, y, 0])
            ds = txt(desc, 24, C_DIM)
            ds.move_to([x_desc + ds.width / 2, y, 0])
            lines.add(VGroup(num, nm, ds))
        if lines.width > 12.4:
            lines.scale_to_fit_width(12.4)
        lines.set_x(0)
        self.play(LaggedStart(*[FadeIn(line, shift=0.1 * RIGHT) for line in lines], lag_ratio=0.45), run_time=2.4)
        self.wait(3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# S06-S09: three lenses (redundancy, the bottleneck, attention dilution)
# --------------------------------------------------------------------------
NF_GRID = np.array([D.needed_fps_smooth(x) for x in GRID])
R_CUM = np.concatenate([[0.0], np.cumsum(0.5 * (NF_GRID[1:] + NF_GRID[:-1]) * np.diff(GRID))])


def novelty(n: int) -> np.ndarray:
    """New information in each of n evenly spaced frames.

    Changes arrive at rate r(t), the frames-needed curve. A frame can hold at
    most one unit of news: 1 - exp(-changes since the previous frame, or
    since the start of the clip for the first frame).
    """
    ts = (np.arange(n) + 0.5) * D.CLIP_LEN / n
    rc = np.interp(ts, GRID, R_CUM)
    return 1.0 - np.exp(-np.diff(np.concatenate([[0.0], rc])))


_N_RANGE = np.arange(1, 241)
_INFO_N = np.array([novelty(int(n)).sum() for n in _N_RANGE])
INFO_CAP = float(R_CUM[-1])


def info_at_fps(f: float) -> float:
    return float(np.interp(f * D.CLIP_LEN, _N_RANGE, _INFO_N))


class S06_Redundancy(Explainer):
    TITLE = "Lens 1, acquisition: redundancy"

    def construct(self):
        title = txt("Lens 1, acquisition: redundancy", 40, C_FPS).to_edge(UP, buff=0.4)
        self.play(FadeIn(title))
        self.differences()
        self.saturation()
        self.codec()
        self.clear_all()

    def diff_map(self, t0, t1, center, zoom, width, cols=24, rows=15):
        a = D.pixel_colors(t0, cols, rows, center=center, zoom=zoom)
        b = D.pixel_colors(t1, cols, rows, center=center, zoom=zoom)
        d = np.clip(np.linalg.norm(b - a, axis=2) / 0.5, 0, 1)
        height = width * 10 / 16
        pw, ph = width / cols, height / rows
        g = VGroup()
        for r in range(rows):
            for c in range(cols):
                col = interpolate_color(D.SKY, C_FPS, float(d[r, c]))
                sq = Rectangle(width=pw, height=ph).set_fill(col, 1).set_stroke(col, width=0.6)
                sq.move_to([-width / 2 + (c + 0.5) * pw, -height / 2 + (r + 0.5) * ph, 0])
                g.add(sq)
        g.add(Rectangle(width=width, height=height, stroke_width=2, color=WHITE))
        return g

    def differences(self):
        w, dt = 2.5, 1 / 12
        heads = None
        rows = []
        for name, t0, zoom, y, note in (("standing", 0.4, 1.0, 1.3, "almost nothing new"),
                                         ("mid-flight", 2.8, 1.6, -0.8, "a lot that is new")):
            center = D.com_at(t0) if zoom != 1.0 else D.camera_center(t0)
            fa = D.snapshot(t0, w, zoom=zoom, center=center)
            fb = D.snapshot(t0 + dt, w, zoom=zoom, center=center)
            dm = self.diff_map(t0, t0 + dt, center, zoom, w)
            grp = VGroup(fa, fb, dm).arrange(RIGHT, buff=0.55).move_to([1.0, y, 0])
            lab = txt(name, 28).next_to(grp, LEFT, buff=0.45)
            nt = txt(note, 22, C_FPS).next_to(dm, DOWN, buff=0.12)
            rows.append((lab, fa, fb, dm, nt))
            if heads is None:
                heads = VGroup(*[txt(s, 22, C_DIM).next_to(m, UP, buff=0.18)
                                 for s, m in zip(("a frame", "the next frame, 1/12 s later", "what changed"),
                                                 (fa, fb, dm))])
        self.say("How much new information does a frame carry?\nOnly what changed since the frame before it.", wait=0)
        self.play(FadeIn(heads), FadeIn(rows[0][0]), FadeIn(rows[0][1]), FadeIn(rows[0][2]), run_time=1.0)
        self.play(FadeIn(rows[0][3]), FadeIn(rows[0][4]), run_time=1.0)
        self.wait(1.2)
        self.play(FadeIn(rows[1][0]), FadeIn(rows[1][1]), FadeIn(rows[1][2]), run_time=1.0)
        self.play(FadeIn(rows[1][3]), FadeIn(rows[1][4]), run_time=1.0)
        self.say("Standing still, almost nothing changes between frames. Mid-flight, a lot does.", wait=2.2)
        self.play(*[FadeOut(m) for r in rows for m in r], FadeOut(heads), run_time=0.7)

    def saturation(self):
        ax = Axes(x_range=[0, 24, 4], y_range=[0, 80, 20], x_length=8.4, y_length=3.6, tips=False,
                  axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22, "stroke_width": 2})
        ax.move_to([-1.8, 0.1, 0])
        xl = txt("frames per second", 22, C_DIM).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        yl = txt("frames' worth", 22, C_DIM).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.45)
        f_top = 80 / D.CLIP_LEN
        cost = ax.plot(lambda f: D.CLIP_LEN * f, x_range=[0, f_top, 0.05], color=C_FPS, stroke_width=4)
        cost_cap = ax.plot(lambda f: min(D.CLIP_LEN * f, 80), x_range=[0.3, 24, 0.05])
        info = ax.plot(info_at_fps, x_range=[1 / 6, 24, 0.05], color=C_INFO, stroke_width=4)
        gap = ax.get_area(cost_cap, x_range=(0.3, 24), bounded_graph=info, color=C_WASTE, opacity=0.28)
        cap = DashedLine(ax.c2p(0, INFO_CAP), ax.c2p(24, INFO_CAP), color=C_INFO, stroke_width=2)
        cap_lab = txt("everything that changes in the clip", 20, C_INFO).next_to(cap, UP, buff=0.08).align_to(cap, RIGHT)
        cost_lab = txt("frames paid for", 22, C_FPS).next_to(ax.c2p(f_top, 80), LEFT, buff=0.15)
        info_lab = txt("information captured", 22, C_INFO).next_to(ax.c2p(18, info_at_fps(18)), DOWN, buff=0.18)
        red_lab = txt("redundant", 26, C_WASTE).move_to(ax.c2p(17, 55))
        eqs = VGroup(
            VGroup(MathTex(r"\nu_k = 1 - e^{-r\,\Delta t}", font_size=40),
                   txt("new information in frame k", 20, C_DIM)).arrange(DOWN, buff=0.12),
            VGroup(MathTex(r"\textstyle\sum_k \nu_k \;\longrightarrow\; \int_0^T r(t)\,dt", font_size=40),
                   txt("capped by what changes", 20, C_INFO)).arrange(DOWN, buff=0.12),
            VGroup(MathTex(r"\text{cost} = f\,T", font_size=40),
                   txt("grows without limit", 20, C_FPS)).arrange(DOWN, buff=0.12),
        ).arrange(DOWN, buff=0.5).move_to([4.75, -0.1, 0])
        i12 = info_at_fps(12)
        d_cost = Dot(ax.c2p(12, 72), color=C_FPS, radius=0.07)
        d_info = Dot(ax.c2p(12, i12), color=C_INFO, radius=0.07)
        l_cost = txt("72", 22, C_FPS).next_to(d_cost, RIGHT, buff=0.1)
        l_info = txt(f"≈ {i12:.0f}", 22, C_INFO).next_to(d_info, DOWN, buff=0.12)

        self.say("A simple model: each frame catches whatever changed since the last one.\n"
                 "The closer the frames, the less each one catches.", wait=0)
        r_tag = tag("illustrative model: exponential information gain (assumed)")
        r_tag.move_to(ax.c2p(0.4, 70), aligned_edge=LEFT)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(eqs[0]), FadeIn(r_tag), run_time=1.4)
        self.wait(1.6)
        self.play(Create(info), FadeIn(info_lab), FadeIn(eqs[1]), Create(cap), FadeIn(cap_lab), run_time=2.0)
        self.say(f"So the information captured levels off at what actually changes: about {INFO_CAP:.0f}\n"
                 f"frames' worth, the same green area as before. The cost does not level off.", wait=0)
        self.play(Create(cost), FadeIn(cost_lab), FadeIn(eqs[2]), run_time=1.6)
        self.wait(1.6)
        self.play(FadeIn(gap), FadeIn(red_lab), GrowFromCenter(d_cost), GrowFromCenter(d_info),
                  FadeIn(l_cost), FadeIn(l_info), run_time=1.2)
        self.say(f"In this model, 12 frames per second pays for 72 frames and gets about {i12:.0f} frames' worth.\n"
                 "The gap is redundancy: tokens paid for that carry little that is new.", wait=3.0)
        self.play(*[FadeOut(m) for m in (ax, xl, yl, cost, info, gap, cap, cap_lab, cost_lab, info_lab, red_lab, r_tag,
                                         eqs, d_cost, d_info, l_cost, l_info)], run_time=0.7)

    def codec(self):
        n = 24
        nu = novelty(n)
        nu[0] = 1.0  # a codec always sends the first frame in full (a key frame)
        bw, gap = 0.36, 0.08
        xs = [(-n / 2 + 0.5 + i) * (bw + gap) for i in range(n)]

        def bars(heights, base, color):
            return VGroup(*[Rectangle(width=bw, height=max(h, 0.03), stroke_width=0).set_fill(color, 0.9)
                            .move_to([x, base + max(h, 0.03) / 2, 0]) for x, h in zip(xs, heights)])

        b_codec = bars(0.05 + 1.5 * nu, 0.45, BLUE_B)
        b_tok = bars([1.2] * n, -2.1, C_TOK)
        l_codec = txt("a video codec: bits per frame follow what changed (schematic)", 24, BLUE_B)
        l_codec.move_to([0, 2.45, 0]).align_to(b_codec, LEFT)
        l_tok = txt("a uniform sampler: the same tokens for every frame", 24, C_TOK)
        l_tok.move_to([0, -0.6, 0]).align_to(b_tok, LEFT)
        key = txt("key frame", 18, C_DIM).next_to(b_codec[0], UP, buff=0.08)
        fl_a, fl_b = xs[int(D.T_TAKEOFF * 4)], xs[int(D.T_ENTRY * 4) - 1]
        brace = BraceBetweenPoints([fl_a - bw / 2, 0.38, 0], [fl_b + bw / 2, 0.38, 0], direction=DOWN, color=C_INFO)
        brace_lab = txt("flight", 20, C_INFO).next_to(brace, DOWN, buff=0.05)
        self.say("Video codecs already work this way:\na frame that barely changed costs almost no bits.", wait=0)
        self.play(FadeIn(l_codec), LaggedStart(*[GrowFromEdge(b, DOWN) for b in b_codec], lag_ratio=0.05),
                  FadeIn(key), run_time=1.8)
        self.play(GrowFromCenter(brace), FadeIn(brace_lab))
        self.wait(1.4)
        self.say("A uniform sampler pays the same tokens for every frame, new or not.", wait=0)
        self.play(FadeIn(l_tok), LaggedStart(*[GrowFromEdge(b, DOWN) for b in b_tok], lag_ratio=0.05), run_time=1.6)
        self.wait(1.4)
        self.say("Beyond a task-dependent rate, extra frames add diminishing task-relevant information,\n"
                 "though they can still help with noise and fine detail.", wait=3.2)


class S07_Bottleneck(Explainer):
    TITLE = "Lens 2, preservation: the bottleneck"

    def construct(self):
        title = txt("Lens 2, preservation: the bottleneck", 40, C_FPS).to_edge(UP, buff=0.4)
        self.say("How much information about the answer gets through the sampler?\n"
                 "First: what counts as information depends on the question.", wait=0, anims=[FadeIn(title)])
        self.wait(1.0)
        self.questions()
        self.pipeline()
        self.clear_all()

    def questions(self):
        qs = [
            ("Is this a diving\ncompetition?", lambda t: 0.5, "any single frame will do"),
            ("How many\nsomersaults?", lambda t: float(window(t, D.T_TAKEOFF, D.T_ENTRY)), "only the flight"),
            ("How big was\nthe splash?", lambda t: float(window(t, D.T_ENTRY - 0.03, 4.3)), "only the entry"),
        ]
        rows = []
        for (q, rel, note), y in zip(qs, (1.75, 0.0, -1.75)):
            qt = txt(q, 28).move_to([-4.6, y, 0])
            ax = Axes(x_range=[0, 6, 1], y_range=[0, 1.1, 1], x_length=7.6, y_length=1.0, tips=False,
                      axis_config={"color": GREY_C, "stroke_width": 2, "include_ticks": False})
            ax.move_to([2.75, y - 0.1, 0])
            g = ax.plot(rel, x_range=[0, 6, 0.01], color=C_INFO, stroke_width=3)
            area = ax.get_area(g, x_range=(0, 6), color=C_INFO, opacity=0.3)
            nt = txt(note, 22, C_DIM).next_to(ax, UP, buff=0.05).align_to(ax, RIGHT)
            rows.append(VGroup(qt, ax, g, area, nt))
        tl = txt("time →", 20, C_DIM).next_to(rows[-1][1], DOWN, buff=0.1).align_to(rows[-1][1], RIGHT)
        for r in rows:
            self.play(FadeIn(r[0]), Create(r[1]), run_time=0.7)
            self.play(Create(r[2]), FadeIn(r[3]), FadeIn(r[4]), run_time=1.0)
            self.wait(1.0)
        self.play(FadeIn(tl))
        self.say("Same video, three questions, three different sets of useful frames.", wait=2.4)
        self.play(*[FadeOut(r) for r in rows], FadeOut(tl), run_time=0.7)

    def pipeline(self):
        y = 0.55
        frames = VGroup(*[D.snapshot(t, 0.66, border_width=1) for t in (0.5, 2.5, 3.0, 4.0)])
        frames.arrange_in_grid(rows=2, cols=2, buff=0.06)
        vbox = RoundedRectangle(width=1.85, height=1.35, corner_radius=0.12, color=GREY_B, stroke_width=2)
        video = VGroup(vbox, frames.move_to(vbox)).move_to([-5.4, y, 0])
        vlab = MathTex(r"\text{video } X", font_size=32).next_to(video, DOWN, buff=0.15)
        funnel = Polygon([-4.0, y + 0.75, 0], [-2.6, y + 0.22, 0], [-2.6, y - 0.22, 0], [-4.0, y - 0.75, 0],
                         color=C_FPS, stroke_width=2.5).set_fill(C_FPS, 0.12)
        flab = txt("sample and\ntokenize", 20, C_FPS).next_to(funnel, DOWN, buff=0.2)
        toks = VGroup(*[Square(0.2).set_fill(C_TOK, 0.9).set_stroke(width=0) for _ in range(5)])
        toks.arrange(DOWN, buff=0.05).move_to([-1.85, y, 0])
        tlab = MathTex(r"Z,\ |Z| \le B", font_size=30).next_to(toks, UP, buff=0.2)
        model = VGroup(RoundedRectangle(width=1.9, height=1.1, corner_radius=0.12, color=GREY_B, stroke_width=2),
                       txt("model", 26)).move_to([0.6, y, 0])
        ans = VGroup(RoundedRectangle(width=2.0, height=0.8, corner_radius=0.12, color=C_INFO, stroke_width=2),
                     MathTex(r"\text{answer } Y", font_size=32)).move_to([3.5, y, 0])
        q = VGroup(RoundedRectangle(width=2.8, height=0.6, corner_radius=0.12, color=C_DIM, stroke_width=2),
                   MathTex(r"\text{question } Q", font_size=30)).move_to([-1.2, 2.2, 0])
        arrows = VGroup(
            Arrow(video.get_right(), funnel.get_left(), buff=0.08, stroke_width=3, color=GREY_B),
            Arrow(funnel.get_right(), toks.get_left(), buff=0.08, stroke_width=3, color=GREY_B),
            Arrow(toks.get_right(), model.get_left(), buff=0.12, stroke_width=3, color=GREY_B),
            Arrow(model.get_right(), ans.get_left(), buff=0.08, stroke_width=3, color=GREY_B),
            Arrow(q.get_left() + 0.2 * RIGHT, funnel.get_top() + 0.1 * UP, buff=0.05, stroke_width=2, color=C_DIM),
            Arrow(q.get_right() + 0.2 * LEFT, model.get_top() + 0.1 * UP, buff=0.05, stroke_width=2, color=C_DIM),
        )
        e1 = VGroup(MathTex(r"\max\ I(Z;\,X)", font_size=40), txt("keep everything about the video", 24, C_DIM))
        e1.arrange(RIGHT, buff=0.5).move_to([0, -1.35, 0])
        e2 = VGroup(MathTex(r"\max\ I(Z;\,Y \mid Q)\ \ \text{subject to}\ |Z| \le B", font_size=40),
                    txt("keep what answers the question", 24, C_INFO))
        e2.arrange(RIGHT, buff=0.5).move_to([0, -2.25, 0])
        strike = Line(e1[0].get_left() + 0.1 * LEFT, e1[0].get_right() + 0.1 * RIGHT, color=C_WASTE, stroke_width=4)
        self.say("Sampling and tokenizing form a bottleneck:\nof everything in the video, only B tokens get through.",
                 wait=0)
        self.play(FadeIn(video), FadeIn(vlab), GrowArrow(arrows[0]), DrawBorderThenFill(funnel), FadeIn(flab),
                  run_time=1.4)
        self.play(GrowArrow(arrows[1]), FadeIn(toks), FadeIn(tlab), GrowArrow(arrows[2]), FadeIn(model),
                  GrowArrow(arrows[3]), FadeIn(ans), run_time=1.6)
        self.play(FadeIn(q), GrowArrow(arrows[4]), GrowArrow(arrows[5]), run_time=1.0)
        self.wait(1.6)
        self.say("Maximizing the frame rate pushes toward keeping everything about the video.", wait=0)
        self.play(Write(e1), run_time=1.4)
        self.wait(1.6)
        self.say("But the answer only needs what is informative about the question.\n"
                 "Keep that, drop the rest: the information bottleneck.", wait=0)
        self.play(Create(strike), e1.animate.set_opacity(0.45), Write(e2), run_time=1.8)
        self.wait(2.8)
        self.play(*[FadeOut(m) for m in (video, vlab, funnel, flab, toks, tlab, model, ans, q, arrows, e1, e2, strike)],
                  run_time=0.7)


def fano_min_error(h_bits: float, n_classes: int = 48) -> float:
    """Smallest error rate Fano's inequality allows: H(Y|Z) <= h(Pe) + Pe log2(n - 1)."""
    p = np.linspace(0.0, 1.0 - 1.0 / n_classes, 4001)
    q = 1.0 - p
    hb = -(p * np.log2(np.where(p > 0, p, 1.0)) + q * np.log2(np.where(q > 0, q, 1.0)))
    bound = hb + p * np.log2(n_classes - 1)
    return float(np.interp(h_bits, bound, p))


class S08_Fano(Explainer):
    TITLE = "Lens 2, preservation: the bottleneck (continued)"
    N = 48

    def construct(self):
        title = txt("Lens 2, preservation: the bottleneck", 40, C_FPS).to_edge(UP, buff=0.4)
        self.play(FadeIn(title))
        self.chain()
        self.fano()
        self.clear_all()

    def chain(self):
        H = np.log2(self.N)
        names = [r"\text{true class } Y", r"\text{video } X", r"\text{frames } Z", r"\text{guess } \hat{Y}"]
        xs = [-4.95, -1.65, 1.65, 4.95]
        boxes = VGroup()
        for n, x in zip(names, xs):
            box = RoundedRectangle(width=2.7, height=0.75, corner_radius=0.12, color=GREY_B, stroke_width=2)
            label = MathTex(n, font_size=32).move_to(box)
            boxes.add(VGroup(box, label).move_to([x, 1.85, 0]))
        arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.06, stroke_width=3,
                                color=GREY_B) for i in range(3)])
        base, scale = -1.95, 2.0 / H
        bits = [H, H, 0.55 * H, 0.42 * H]
        outlines = VGroup(*[Rectangle(width=1.0, height=H * scale, stroke_color=GREY_D, stroke_width=1.5)
                            .move_to([x, base + H * scale / 2, 0]) for x in xs])
        bars = VGroup(*[Rectangle(width=1.0, height=b * scale, stroke_width=0).set_fill(C_INFO, 0.85)
                        .move_to([x, base + b * scale / 2, 0]) for b, x in zip(bits, xs)])
        geq = VGroup(*[MathTex(r"\ge", font_size=44, color=C_DIM).move_to([(xs[i] + xs[i + 1]) / 2, base + 0.8, 0])
                       for i in range(3)])
        full = txt("log₂ 48 ≈ 5.6 bits", 22, C_INFO).next_to(outlines[0], UP, buff=0.1)
        bits_lab = txt("bits about the answer (illustrative amounts)", 22, C_DIM).move_to([0, base - 0.3, 0])
        eq = MathTex(r"H(Y)", r"\;\ge\;", r"I(X;\,Y)", r"\;\ge\;", r"I(Z;\,Y)", r"\;\ge\;", r"I(\hat{Y};\,Y)",
                     font_size=42).move_to([-1.4, 0.85, 0])
        eq[4].set_color(C_FPS)
        eq_name = txt("data-processing\ninequality", 22, C_DIM).next_to(eq, RIGHT, buff=0.45)
        self.say("Follow the information about the answer: from the true dive,\n"
                 "to the video, to the sampled frames, to the model's guess.", wait=0)
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.3),
                  LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.3), run_time=1.8)
        self.wait(0.8)
        self.say("Each step can only lose information about the answer, never create it.", wait=0)
        self.play(FadeIn(outlines), FadeIn(bits_lab), run_time=0.6)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.4), FadeIn(full), run_time=2.2)
        self.play(FadeIn(geq), run_time=0.6)
        self.wait(1.0)
        self.say("That is the data-processing inequality: whatever the sampler drops,\n"
                 "no model downstream can recover.", wait=0)
        self.play(Write(eq), FadeIn(eq_name), run_time=1.6)
        self.wait(2.6)
        self.play(*[FadeOut(m) for m in (boxes, arrows, outlines, bars, geq, full, bits_lab, eq, eq_name)],
                  run_time=0.7)

    def fano(self):
        H = np.log2(self.N)
        f_eq = MathTex(r"H(Y \mid Z)", r"\;\le\;", r"h(P_e) + P_e \log_2\!\left(|\mathcal{Y}| - 1\right)", font_size=42)
        f_eq.move_to([0.9, 2.45, 0])
        f_eq[0].set_color(C_FPS)
        name = txt("Fano's inequality", 26, C_FPS).next_to(f_eq, LEFT, buff=0.6)
        legend = MathTex(r"H(Y \mid Z)", r"\text{: bits still unknown after the frames}\qquad", r"P_e",
                         r"\text{: error rate}\qquad", r"|\mathcal{Y}| = 48", r"\text{ equally likely classes}", font_size=26)
        legend.set_color(C_DIM).move_to([0, 1.7, 0])
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 100, 25], x_length=7.0, y_length=2.7, tips=False,
                  axis_config={"color": GREY_B, "include_numbers": True, "font_size": 22, "stroke_width": 2})
        ax.move_to([-0.9, -0.6, 0])
        xl = txt("bits still unknown", 22, C_DIM).next_to(ax.x_axis, RIGHT, buff=0.3)
        yl = txt("lowest possible error (%)", 22, C_DIM).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.55)
        curve = ax.plot(lambda h: 100 * fano_min_error(h, self.N), x_range=[0, H, 0.01], color=C_WASTE,
                        stroke_width=4)
        region = ax.get_area(curve, x_range=(0, H), color=C_WASTE, opacity=0.2)
        reg_lab = txt("no model\ncan get here", 22, C_WASTE).move_to(ax.c2p(4.55, 20))
        vline = DashedLine(ax.c2p(H, 0), ax.c2p(H, 100), color=C_DIM, stroke_width=2)
        vlab = MathTex(r"\log_2 48", font_size=28, color=C_DIM).next_to(vline, UP, buff=0.08)
        p3 = 100 * fano_min_error(3.0, self.N)
        d3 = Dot(ax.c2p(3, p3), color=C_FPS, radius=0.08)
        l3 = txt(f"3 bits unknown:\nat least {p3:.0f}% wrong", 22, C_FPS).next_to(d3, LEFT, buff=0.25).shift(0.5 * UP)
        pH = 100 * fano_min_error(H - 1e-9, self.N)
        dH = Dot(ax.c2p(H, pH), color=C_FPS, radius=0.08)
        lH = txt(f"frames say nothing:\n{pH:.0f}% wrong, a pure guess", 22, C_FPS).next_to(dH, LEFT, buff=0.3)
        self.say("Fano's inequality turns the bits still unknown into a floor on the error rate.", wait=0)
        self.play(FadeIn(name), Write(f_eq), FadeIn(legend), run_time=1.8)
        self.wait(1.8)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1.0)
        self.play(Create(curve), FadeIn(region), FadeIn(reg_lab), Create(vline), FadeIn(vlab), run_time=1.8)
        self.say(f"Naming one of 48 equally likely dives takes about 5.6 bits. If the frames leave 3 unknown,\n"
                 f"say because the spin was aliased, every model is wrong at least {p3:.0f}% of the time.", wait=0)
        self.play(GrowFromCenter(d3), FadeIn(l3), run_time=0.8)
        self.wait(3.4)
        self.say("If the frames say nothing about the dive, the best anyone can do is guess.", wait=0)
        self.play(GrowFromCenter(dH), FadeIn(lH), run_time=0.8)
        self.wait(2.0)
        self.say("Careful: Fano links lost information to errors.\nIt does not say that more frames lose information.", wait=2.6)
        plot = VGroup(ax, xl, yl, curve, region, reg_lab, vline, vlab, d3, l3, dH, lH)
        link = MathTex(r"B\ \text{fixed:}\quad f\uparrow", r"\;\Rightarrow\;", r"n\downarrow\ \text{or}\ T\downarrow",
                       r"\;\Rightarrow\;", r"I(Z;\,Y \mid Q)\ \text{may fall}", font_size=40)
        link[0].set_color(C_FPS)
        link[4].set_color(C_INFO)
        link_box = SurroundingRectangle(link, buff=0.3, corner_radius=0.12, color=C_FPS, stroke_width=2)
        link_grp = VGroup(link_box, link).move_to([0, -0.4, 0])
        link_note = txt("n: tokens per frame    T: seconds covered", 22, C_DIM).next_to(link_grp, DOWN, buff=0.25)
        self.say("Added on top of the frames you have, extra frames can't raise this floor.\n"
                 "Under a fixed budget, they replace something: detail per frame, or coverage.", wait=0)
        self.play(FadeOut(plot), run_time=0.6)
        self.play(Create(link_box), Write(link), FadeIn(link_note), run_time=1.8)
        self.wait(2.4)
        self.say("That trade can squeeze out information the answer needs.\nThat is where the bottleneck binds.", wait=2.8)
        self.say("And whatever information survives still has to be found\namong all the other tokens. That is the third lens.",
                 wait=2.6)

class S09_Dilution(Explainer):
    TITLE = "Lens 3, utilization: attention dilution"

    DELTA = 1.5
    W_ROW = 11.0
    Y_ROW = -1.6
    BAR_SCALE = 21.0

    def share(self, k, N, delta=None):
        e = np.exp(self.DELTA if delta is None else delta)
        return k * e / (k * e + (N - k))

    def row(self, n_left, k, n_right, delta=None):
        e = np.exp(self.DELTA if delta is None else delta)
        N = n_left + k + n_right
        Z = k * e + (N - k)
        w = self.W_ROW / N
        toks, bars = VGroup(), VGroup()
        for i in range(N):
            ev = n_left <= i < n_left + k
            col = C_INFO if ev else GREY_C
            x = -self.W_ROW / 2 + (i + 0.5) * w
            side = min(w * 0.8, 0.32)
            toks.add(Square(side).set_fill(col, 0.95).set_stroke(width=0).move_to([x, self.Y_ROW, 0]))
            hgt = max((e if ev else 1.0) / Z * self.BAR_SCALE, 0.01)
            bars.add(Rectangle(width=w * 0.8, height=hgt).set_fill(col, 0.8).set_stroke(width=0)
                     .move_to([x, self.Y_ROW + 0.25 + hgt / 2, 0]))
        return VGroup(toks, bars)

    def meter(self, m, center):
        w, h = 5.0, 0.36
        frame = Rectangle(width=w, height=h, stroke_color=WHITE, stroke_width=2)
        green = Rectangle(width=max(w * m, 0.001), height=h, stroke_width=0).set_fill(C_INFO, 0.9)
        green.move_to(frame.get_left() + RIGHT * green.width / 2)
        lab = txt(f"the event's share of attention: {m:.0%}", 24, C_INFO).next_to(frame, UP, buff=0.12)
        lab.align_to(frame, LEFT)
        return VGroup(frame, green, lab).move_to(center)

    def construct(self):
        title = txt("Lens 3, utilization: attention dilution", 40, C_FPS).to_edge(UP, buff=0.4)
        mc = np.array([-3.6, 2.3, 0])
        formula = MathTex(r"m", "=", r"\frac{k\,e^{\Delta}}{k\,e^{\Delta} + (N-k)}", "=",
                          r"\frac{p\,e^{\Delta}}{p\,e^{\Delta} + 1 - p}", font_size=38).move_to([3.55, 2.2, 0])
        legend_f = txt("k: event tokens    N: all tokens    p = k/N\nΔ: how much the event stands out", 22, C_DIM)
        legend_f.move_to([3.55, 1.2, 0])
        query = txt("Q: how many somersaults?", 24, C_DIM).move_to([-4.3, 1.1, 0])
        key = VGroup(Square(0.22).set_fill(C_INFO, 0.95).set_stroke(width=0), txt("event (flight)", 20, C_INFO),
                     Square(0.22).set_fill(GREY_C, 0.95).set_stroke(width=0), txt("background", 20, GREY_C))
        key.arrange(RIGHT, buff=0.15).move_to([0, self.Y_ROW - 0.55, 0])
        key[2].shift(0.35 * RIGHT)
        key[3].shift(0.35 * RIGHT)
        m_tag = tag("simplified single-head model")
        m_tag.move_to([5.5, self.Y_ROW - 0.55, 0], aligned_edge=RIGHT)

        row = self.row(9, 6, 9)
        meter = self.meter(self.share(6, 24), mc)
        self.say("Whatever survives the sampler still has to be found\namong all the other tokens in the context.",
                 wait=1.6, anims=[FadeIn(title)])
        self.say("Attention hands out a fixed amount of focus across every token in the context.", wait=0)
        self.play(FadeIn(query), LaggedStart(*[FadeIn(t) for t in row[0]], lag_ratio=0.03), FadeIn(key),
                  FadeIn(m_tag), run_time=1.4)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in row[1]], lag_ratio=0.03), run_time=1.4)
        self.play(FadeIn(meter), Write(formula[:3]), FadeIn(legend_f), run_time=1.6)
        self.say("The event's share depends on how many tokens it has,\nand how strongly it stands out from the rest.",
                 wait=1.8)
        self.say("Divide through by N: only p, the fraction of tokens carrying the evidence,\n"
                 "and Δ matter. The total length drops out.", wait=0)
        self.play(Write(formula[3:]), run_time=1.4)
        self.wait(2.0)

        row2 = self.row(18, 12, 18)
        self.say("Double the frame rate uniformly: event and background double together.\n"
                 "p stays put, so the share stays put. Uniform densification alone doesn't dilute.", wait=0)
        self.play(Transform(row, row2), run_time=1.6)
        self.play(Indicate(meter[2], color=C_INFO), run_time=1.0)
        self.wait(2.2)

        m3 = self.share(3, 48)
        row3 = self.row(22, 3, 23)
        self.say("Dilution needs irrelevant tokens to grow faster than the evidence, as in a longer\n"
                 "video under the same budget. p falls, and the share collapses: attention dilution.", wait=0)
        self.play(Transform(row, row3), Transform(meter, self.meter(m3, mc)), run_time=1.6)
        self.wait(2.2)

        need = MathTex(r"\Delta_{\text{needed}} = \ln\frac{m}{1-m} + \ln\frac{N-k}{k}", font_size=40)
        need.move_to([3.6, 0.3, 0])
        need_lab = txt("with k fixed: grows like log N", 22, C_FPS).next_to(need, DOWN, buff=0.12)
        self.say("If the evidence keeps a fixed number of tokens while the context grows,\n"
                 "holding the share needs Δ to grow like log N.", wait=0)
        self.play(Write(need), FadeIn(need_lab), run_time=1.6)
        self.wait(1.8)
        fade_d = 0.7
        self.say("And Δ itself can fall: coarser tokens under a fixed budget blur the evidence,\n"
                 "and past its training lengths a model may not sharpen enough.", wait=0)
        self.play(Transform(row, self.row(22, 3, 23, delta=fade_d)),
                  Transform(meter, self.meter(self.share(3, 48, fade_d), mc)), run_time=2.0)
        self.wait(1.2)
        self.say("Either way attention flattens: one proposed cause of context rot.", wait=2.2)
        self.play(*[FadeOut(m) for m in (row, key, query, need, need_lab, formula, legend_f, m_tag)], run_time=0.7)
        self.vectors(meter, mc)

    def vectors(self, meter, mc):
        O = np.array([-3.8, -2.3, 0])
        L = 2.6
        rng = np.random.default_rng(1)
        bg_angles = np.radians(12 + rng.uniform(-4, 4, 9))
        ev_angle = np.radians(80)
        v_bg = L * np.array([np.cos(np.radians(12)), np.sin(np.radians(12)), 0])
        v_ev = L * np.array([np.cos(ev_angle), np.sin(ev_angle), 0])
        bg = VGroup(*[Arrow(O, O + L * np.array([np.cos(a), np.sin(a), 0]), buff=0, color=GREY_C, stroke_width=3,
                            max_tip_length_to_length_ratio=0.08) for a in bg_angles])
        ev = Arrow(O, O + v_ev, buff=0, color=C_INFO, stroke_width=5, max_tip_length_to_length_ratio=0.08)
        lab_bg = txt("near-duplicate frames", 22, GREY_C).next_to(O + v_bg, RIGHT, buff=0.15)
        lab_ev = txt("the event", 22, C_INFO).next_to(O + v_ev, UP, buff=0.1)
        m_t = ValueTracker(self.share(3, 48, 0.7))
        out = always_redraw(lambda: Arrow(O, O + m_t.get_value() * v_ev + (1 - m_t.get_value()) * v_bg, buff=0,
                                          color=WHITE, stroke_width=7, max_tip_length_to_length_ratio=0.1))
        lab_out = always_redraw(lambda: txt("output", 22).next_to(
            O + m_t.get_value() * v_ev + (1 - m_t.get_value()) * v_bg, RIGHT, buff=0.12))
        eq = MathTex(r"o = \sum_i w_i\, v_i \;\approx\; m\, v_{\text{event}} + (1-m)\, v_{\text{background}}",
                     font_size=40).move_to([0.3, 2.3, 0])
        mc2 = np.array([3.9, 0.45, 0])

        def strip(k):
            sq = VGroup(*[Square(0.2).set_fill(C_INFO if i < k else GREY_C, 0.95).set_stroke(width=0)
                          for i in range(48)])
            sq.arrange_in_grid(rows=3, cols=16, buff=0.05).move_to([3.9, -0.85, 0])
            return sq

        comp = strip(3)
        comp_lab = txt("the 48 tokens in context", 20, C_DIM).next_to(comp, DOWN, buff=0.12)
        self.say("Each attention output is a weighted average of what the tokens carry.", wait=0)
        self.play(meter.animate.move_to(mc2), Write(eq), run_time=1.2)
        self.play(LaggedStart(*[GrowArrow(a) for a in bg], lag_ratio=0.1), FadeIn(lab_bg), GrowArrow(ev),
                  FadeIn(lab_ev), FadeIn(comp), FadeIn(comp_lab), run_time=1.6)
        self.add(out, lab_out)
        self.play(FadeIn(out), run_time=0.5)
        self.say("When background tokens dominate, near-duplicates don't average out:\n"
                 "they add up, and drag the output toward the background.", wait=3.2)
        m_new = self.share(30, 48)
        self.say("Uniform sampling leaves p where it is. Moving the budget toward the evidence raises it.", wait=0)
        self.play(m_t.animate.set_value(m_new), Transform(comp, strip(30)),
                  Transform(meter, self.meter(m_new, mc2)), run_time=2.4)
        self.wait(2.4)
        self.say("So information can be in the context and still go unused. Fano bounds the best case;\n"
                 "dilution is one reason real models can fall short of it.", wait=3.4)
        out.clear_updaters()
        lab_out.clear_updaters()
        self.clear_all()


# --------------------------------------------------------------------------
# S10: the fix, allocate by importance
# --------------------------------------------------------------------------
class S10_Allocation(Explainer):
    TITLE = "The fix: allocate by importance"

    def construct(self):
        title = txt("The fix: allocate by importance", 40, C_FPS).to_edge(UP, buff=0.4)
        self.say("Now put the lenses together. Lens 1 says where the picture changes;\n"
                 "Lens 2 says what the question needs.", wait=0, anims=[FadeIn(title)])
        self.importance()
        self.water()
        self.clear_all()

    def importance(self):
        def mini(y_max):
            return Axes(x_range=[0, 6, 1], y_range=[0, y_max, y_max], x_length=3.4, y_length=1.5, tips=False,
                        axis_config={"color": GREY_C, "stroke_width": 2, "include_ticks": False})

        a1, a2, a3 = mini(14), mini(1.1), mini(14)
        VGroup(a1, a2, a3).arrange(RIGHT, buff=1.0).move_to([0, 0.35, 0])
        g1 = a1.plot(D.needed_fps_smooth, x_range=[0, 6, 0.01], color=C_INFO, stroke_width=3)
        g2 = a2.plot(lambda t: float(window(t, D.T_TAKEOFF, D.T_ENTRY)), x_range=[0, 6, 0.01],
                     color=C_FPS, stroke_width=3)
        g3 = a3.plot(lambda t: float(importance(t, 0.0)[0]), x_range=[0, 6, 0.01], color=GREEN_B, stroke_width=3)
        times = MathTex(r"\times", font_size=56).move_to((a1.get_right() + a2.get_left()) / 2)
        equals = MathTex("=", font_size=56).move_to((a2.get_right() + a3.get_left()) / 2)
        l1 = txt("how fast the\npicture changes", 22, C_INFO).next_to(a1, DOWN, buff=0.25)
        l2 = txt("relevance to\n“how many somersaults?”", 22, C_FPS).next_to(a2, DOWN, buff=0.25)
        l3 = txt("importance", 24, GREEN_B).next_to(a3, DOWN, buff=0.25)
        self.play(Create(a1), Create(g1), FadeIn(l1), run_time=1.2)
        self.play(FadeIn(times), Create(a2), Create(g2), FadeIn(l2), run_time=1.2)
        self.wait(1.2)
        self.say("Multiply them, and you get importance: what a frame is worth at each moment.", wait=0)
        self.play(FadeIn(equals), Create(a3), Create(g3), FadeIn(l3), run_time=1.2)
        self.wait(1.8)
        self.say("Uniform sampling ignores both. It spends the same on every second,\n"
                 "whatever the video and whatever the question.", wait=3.0)
        self.say("Motion × relevance is a heuristic, not the optimum: a still but telling moment,\n"
                 "like the stance before take-off, can be undervalued.", wait=3.0)
        gain = MathTex(r"U(t \mid S, Q)", "=", r"I(Y;\, X_t \mid X_S,\, Q)", font_size=44).move_to([0, -1.75, 0])
        gain[0].set_color(GREEN_B)
        self.say("The principled target is marginal information gain: what frame t adds\n"
                 "about the answer, given the frames S already chosen.", wait=0)
        self.play(Write(gain), run_time=1.6)
        self.wait(2.0)
        self.say("It folds redundancy and the bottleneck into one quantity.\n"
                 "Motion × relevance is a cheap proxy for it.", wait=2.8)
        self.play(*[FadeOut(m) for m in (a1, a2, a3, g1, g2, g3, times, equals, l1, l2, l3, gain)], run_time=0.7)

    def water(self):
        base, H, sx = -2.05, 3.4, 1.65
        values = {"ready": 0.05, "take-off": 0.55, "flight": 1.0, "entry": 0.62, "ripples": 0.08}
        top = base + H
        x = -D.CLIP_LEN * sx / 2
        vessels = []
        for name, a, b in PHASES:
            w = (b - a) * sx
            floor = base + (1 - values[name]) * H * 0.9
            vessels.append(dict(name=name, x0=x, x1=x + w, floor=floor, dur=b - a))
            x += w

        def alloc(level):
            return np.array([v["dur"] * max(0.0, min(level, top) - v["floor"]) for v in vessels])

        target = None
        for lvl in np.linspace(base, top, 2001):
            a = alloc(lvl)
            if a.sum() > 0:
                kappa = 16 / a.sum()
                if abs(np.round(a * kappa).sum() - 16) < 0.5 and lvl > base + 0.55 * H:
                    target = lvl
                    break
        target = target if target is not None else base + 0.65 * H
        kappa = 16 / alloc(target).sum()

        walls = VGroup()
        solids = VGroup()
        names = VGroup()
        for v in vessels:
            solids.add(Rectangle(width=v["x1"] - v["x0"], height=max(v["floor"] - base, 0.001), stroke_width=0)
                       .set_fill(GREY_E, 1).move_to([(v["x0"] + v["x1"]) / 2, (v["floor"] + base) / 2, 0]))
            walls.add(Line([v["x0"], v["floor"], 0], [v["x1"], v["floor"], 0], color=GREY_B, stroke_width=3))
            names.add(txt(v["name"], 22, C_INFO if v["name"] == "flight" else C_DIM)
                      .move_to([(v["x0"] + v["x1"]) / 2, base - 0.3, 0]))
        for xx in sorted({v["x0"] for v in vessels} | {vessels[-1]["x1"]}):
            walls.add(Line([xx, base, 0], [xx, top, 0], color=GREY_B, stroke_width=3))
        level = ValueTracker(min(v["floor"] for v in vessels))

        def water():
            g = VGroup()
            for v in vessels:
                h = max(0.0, min(level.get_value(), top) - v["floor"])
                r = Rectangle(width=v["x1"] - v["x0"] - 0.06, height=max(h, 0.001), stroke_width=0)
                r.set_fill(C_TIME, 0.55 if h > 0 else 0.0)
                g.add(r.move_to([(v["x0"] + v["x1"]) / 2, v["floor"] + h / 2, 0]))
            return g

        water_m = always_redraw(water)
        counters = VGroup()
        for i, v in enumerate(vessels):
            num = DecimalNumber(0, num_decimal_places=0, font_size=30, color=C_TIME)
            num.move_to([(v["x0"] + v["x1"]) / 2, top + 0.3, 0])
            num.add_updater(lambda m, i=i: m.set_value(float(np.round(alloc(level.get_value())[i] * kappa))))
            counters.add(num)
        cl = txt("frames", 20, C_TIME).next_to(counters, RIGHT, buff=0.25)
        v_tag = tag("illustrative values")
        v_tag.move_to([vessels[0]["x0"] - 0.1, top + 0.3, 0], aligned_edge=RIGHT)
        line = always_redraw(lambda: DashedLine([vessels[0]["x0"], min(level.get_value(), top), 0],
                                                [vessels[-1]["x1"], min(level.get_value(), top), 0],
                                                color=C_TIME, stroke_width=2))
        self.say("With a fixed budget, the best allocation is water-filling. Take a question\n"
                 "where several parts matter: describe the dive. Take-off, flight, entry.", wait=0)
        self.play(FadeIn(solids), Create(walls), FadeIn(names), run_time=1.6)
        self.wait(1.2)
        self.say("Picture each part of the clip as a vessel:\nthe deeper it is, the more each frame there tells you.",
                 wait=2.4)
        self.add(water_m, line, counters)
        self.play(FadeIn(cl), FadeIn(v_tag), run_time=0.4)
        self.say("Pour in a budget of 16 frames. The most valuable part fills first...", wait=0)
        self.play(level.animate.set_value(target), run_time=5.0, rate_func=linear)
        self.wait(0.6)
        self.say("...until the next frame would be worth the same wherever it goes. That is water-filling:\n"
                 "optimal when each part's value saturates as frames are added.", wait=3.2)
        self.say("Uniform sampling ignores the depths. Maximizing the frame rate fills\n"
                 "every vessel to the brim. Adaptive sampling is a cheap way to pour.", wait=3.4)
        for m in (water_m, line, *counters):
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in (solids, walls, names, water_m, line, counters, cl, v_tag)], run_time=0.7)


# --------------------------------------------------------------------------
# S11: adaptive sampling with the inverse CDF
# --------------------------------------------------------------------------
class S11_Adaptive(Explainer):
    TITLE = "Adaptive sampling"

    def construct(self):
        title = txt("Adaptive sampling", 40, C_FPS).to_edge(UP, buff=0.4)
        ax_F = Axes(x_range=[0, 6, 1], y_range=[0, 1, 0.5], x_length=11.0, y_length=2.3, tips=False,
                    axis_config={"color": GREY_B, "stroke_width": 2, "include_numbers": True, "font_size": 20})
        ax_F.move_to([0.4, 1.15, 0])
        ax_q = Axes(x_range=[0, 6, 1], y_range=[0, 14, 14], x_length=11.0, y_length=1.3, tips=False,
                    axis_config={"color": GREY_B, "stroke_width": 2, "include_ticks": False})
        ax_q.move_to([0.4, -1.75, 0])
        ax_q.x_axis.add_numbers(font_size=20)
        lq = txt("importance", 22, GREEN_B).rotate(PI / 2).next_to(ax_q.y_axis, LEFT, buff=0.25)
        lF = txt("running total", 22, C_FPS).rotate(PI / 2).next_to(ax_F.y_axis, LEFT, buff=0.5)

        def q_of(t):
            return float(np.interp(t, GRID, Q_IMP))

        def F_of(t):
            return float(np.interp(t, GRID, F_IMP))

        gq = ax_q.plot(q_of, x_range=[0, 6, 0.005], color=GREEN_B, stroke_width=3)
        aq = ax_q.get_area(gq, x_range=(0, 6), color=GREEN_B, opacity=0.25)
        self.play(FadeIn(title))
        self.say("Back to “how many somersaults?”. A cheap way to pour starts from\n"
                 "the importance curve: how much each moment matters for the question.", wait=0)
        self.play(Create(ax_q), FadeIn(lq), Create(gq), FadeIn(aq), run_time=1.6)
        self.wait(1.2)

        s = ValueTracker(0.001)
        sweep = always_redraw(lambda: ax_q.get_area(gq, x_range=(0, max(s.get_value(), 0.002)),
                                                    color=C_FPS, opacity=0.45))
        cdf = always_redraw(lambda: ax_F.plot(F_of, x_range=[0, max(s.get_value(), 0.002), 0.005],
                                              color=C_FPS, stroke_width=4))
        self.say("Add it up over time. The running total climbs fastest\nwhere importance is high.", wait=0)
        a_tag = tag("illustrative model")
        a_tag.move_to(ax_F.c2p(0.1, 0.95), aligned_edge=LEFT)
        self.play(Create(ax_F), FadeIn(lF), FadeIn(a_tag), run_time=1.0)
        self.add(sweep, cdf)
        self.play(s.animate.set_value(6.0), run_time=4.0, rate_func=linear)
        sweep.clear_updaters()
        cdf.clear_updaters()
        self.wait(0.8)

        levels = (np.arange(N_SAMPLES) + 0.5) / N_SAMPLES
        hlines = VGroup(*[DashedLine(ax_F.c2p(0, y), ax_F.c2p(t, y), color=C_FPS, stroke_width=1.5,
                                     dash_length=0.06) for y, t in zip(levels, ADAPTIVE)])
        vlines = VGroup(*[DashedLine(ax_F.c2p(t, y), ax_q.c2p(t, 0), color=C_FPS, stroke_width=1.5,
                                     dash_length=0.06) for y, t in zip(levels, ADAPTIVE)])
        ticks = ticks_at(lambda t: ax_q.c2p(t, 0), ADAPTIVE, h=0.16, width=5)
        self.say(f"Split the total into {N_SAMPLES} equal shares, and place one frame at each share.", wait=0)
        self.play(LaggedStart(*[Create(h) for h in hlines], lag_ratio=0.08), run_time=1.8)
        self.play(LaggedStart(*[Create(v) for v in vlines], lag_ratio=0.08),
                  LaggedStart(*[GrowFromCenter(k) for k in ticks], lag_ratio=0.08), run_time=2.0)
        self.wait(1.0)
        n_air = len(in_flight(ADAPTIVE))
        brace = BraceBetweenPoints(ax_q.c2p(D.T_ENTRY, 0), ax_q.c2p(D.T_TAKEOFF, 0), direction=DOWN, color=C_FPS)
        blab = txt(f"{n_air} frames in the air", 22, C_FPS).next_to(brace, DOWN, buff=0.06)
        self.say("Where the total climbs fast, the frames bunch up.", wait=0)
        self.play(GrowFromCenter(brace), FadeIn(blab))
        self.wait(2.2)
        self.play(*[FadeOut(m) for m in (ax_F, lF, a_tag, cdf, hlines, vlines, ax_q, lq, gq, aq, sweep, ticks,
                                         brace, blab)], run_time=0.8)
        self.compare()

    def compare(self):
        rows = []
        for label, ts, y, col in (("uniform", UNIFORM, 2.45, C_TIME), ("adaptive", ADAPTIVE, 0.2, C_FPS)):
            line = NumberLine(x_range=[0, 6, 1], length=10.4, include_numbers=False, color=GREY_B)
            line.move_to([0.75, y, 0])
            lab = txt(label, 28, col).next_to(line, LEFT, buff=0.35)
            band = flight_band(line, y_off=0.3, label=False)
            tk = ticks_at(line.n2p, ts, color=col, h=0.2, width=4)
            air = in_flight(ts)
            w = 1.25 if len(air) < 8 else 0.74
            strip = row_of([D.snapshot(t, w, zoom=1.9) for t in air], 0.06 if len(air) > 8 else 0.15, y - 0.95)
            count = txt(f"{len(air)} of {N_SAMPLES} frames in the air", 22, col)
            count.next_to(line, UP, buff=0.32).align_to(line, RIGHT)
            rows.append((line, lab, band, tk, strip, count))
        self.say(f"Same budget: {N_SAMPLES} frames each.", wait=0)
        for line, lab, band, tk, strip, count in rows:
            self.play(Create(line), FadeIn(lab), FadeIn(band), LaggedStart(*[GrowFromCenter(k) for k in tk],
                                                                         lag_ratio=0.05), run_time=1.2)
        n_u = len(in_flight(UNIFORM))
        n_a = len(in_flight(ADAPTIVE))
        self.say(f"Uniform puts {n_u} of them in the air.", wait=0)
        self.play(FadeIn(rows[0][5]), LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in rows[0][4]], lag_ratio=0.15),
                  run_time=1.4)
        self.wait(1.4)
        self.say(f"Adaptive puts {n_a} there: enough to follow every turn.", wait=0)
        self.play(FadeIn(rows[1][5]), LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in rows[1][4]], lag_ratio=0.08),
                  run_time=2.0)
        self.wait(2.0)
        self.say("Where does importance come from? A cheap pre-scan: frame differences\n"
                 "at low resolution, scene cuts, similarity to the question.", wait=3.4)
        self.clear_all()


# --------------------------------------------------------------------------
# S12: guardrails
# --------------------------------------------------------------------------
class S12_Guardrails(Explainer):
    TITLE = "Four guardrails"

    def construct(self):
        title = txt("Four guardrails", 40).to_edge(UP, buff=0.4)
        names = ["Keep a floor", "Take clips,\nnot lone frames", "Stamp the time", "Score cheaply,\nand for time"]
        items = VGroup(*[VGroup(txt(f"{i + 1}", 30, C_FPS), txt(n, 28)).arrange(RIGHT, buff=0.3, aligned_edge=UP)
                         for i, n in enumerate(names)])
        items.arrange(DOWN, aligned_edge=LEFT, buff=0.5).to_edge(LEFT, buff=0.6).shift(0.25 * UP)
        divider = Line([-2.6, 2.7, 0], [-2.6, -2.9, 0], color=C_FAINT, stroke_width=2)
        self.say("Adaptive sampling can fail in its own ways. Four guardrails help.", wait=0,
                 anims=[FadeIn(title), FadeIn(items), Create(divider)], run_time=1.0)
        items.set_opacity(0.35)
        self.wait(1.0)
        center = np.array([2.35, 0.2, 0])
        for i, fn in enumerate((self.floor, self.clips, self.stamps, self.scorer)):
            self.play(items[i].animate.set_opacity(1.0), run_time=0.4)
            group = fn(center)
            self.play(FadeOut(group), items[i].animate.set_opacity(0.35), run_time=0.6)
        self.play(items.animate.set_opacity(1.0))
        self.wait(1.6)
        self.clear_all()

    def floor(self, c):
        lam = 0.3
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 14, 14], x_length=8.2, y_length=1.6, tips=False,
                  axis_config={"color": GREY_C, "stroke_width": 2, "include_ticks": False})
        ax.move_to(c + 1.2 * UP)
        mixed = (1 - lam) * Q_IMP / np.trapezoid(Q_IMP, GRID) + lam / D.CLIP_LEN
        scale = Q_IMP.max() / mixed.max()
        g0 = ax.plot(lambda t: float(np.interp(t, GRID, Q_IMP)), x_range=[0, 6, 0.005], color=GREEN_B, stroke_width=3)
        g1 = ax.plot(lambda t: float(np.interp(t, GRID, mixed)) * scale, x_range=[0, 6, 0.005],
                     color=C_FPS, stroke_width=3)
        ts = inverse_cdf_samples(cdf_of(mixed), N_SAMPLES)
        line = NumberLine(x_range=[0, 6, 1], length=8.2, color=GREY_B).move_to(c + 0.85 * DOWN)
        tk0 = ticks_at(line.n2p, ADAPTIVE, color=GREEN_B)
        tk1 = ticks_at(line.n2p, ts, color=C_FPS)
        formula = MathTex(r"q'(t) = (1-\lambda)\,q(t) + \lambda \cdot \text{uniform}", font_size=36)
        formula.move_to(c + 1.95 * DOWN)
        self.say("Pure importance can go blind: whole-video questions, surprises and\n"
                 "still-but-telling moments need some frames everywhere.", wait=0)
        self.play(Create(ax), Create(g0), Create(line), LaggedStart(*[GrowFromCenter(k) for k in tk0], lag_ratio=0.05),
                  run_time=1.4)
        self.wait(1.0)
        self.say("So mix in a little uniform sampling: a floor under the importance curve.", wait=0)
        self.play(ReplacementTransform(g0, g1), Transform(tk0, tk1), Write(formula), run_time=1.8)
        self.wait(2.4)
        return VGroup(ax, g1, line, tk0, formula)

    def clips(self, c):
        def frame_box(theta, w=1.5):
            box = Rectangle(width=w, height=w * 0.8, stroke_width=2, color=WHITE).set_fill(D.SKY, 1)
            d = D.diver_pose(TUCK, theta, ORIGIN, 1.45)
            return VGroup(box, d)

        lone = frame_box(1.0).move_to(c + 2.6 * LEFT + 0.5 * UP)
        q = txt("which way?", 26, C_MISS).next_to(lone, DOWN, buff=0.3)
        burst = VGroup(*[frame_box(1.0 + k * 0.45) for k in range(3)]).arrange(RIGHT, buff=0.12)
        burst.move_to(c + 1.75 * RIGHT + 0.5 * UP)
        arrow = CurvedArrow(burst[0].get_top() + 0.15 * UP, burst[2].get_top() + 0.15 * UP, angle=-0.6,
                            color=C_INFO, stroke_width=3)
        ok = txt("backward ✓", 26, C_INFO).next_to(burst, DOWN, buff=0.3)
        self.say("A lone frame shows a pose. Motion lives between neighboring frames.", wait=0)
        self.play(FadeIn(lone), FadeIn(q))
        self.wait(1.2)
        self.say("So spend frames in short bursts: clips, not isolated frames.", wait=0)
        self.play(LaggedStart(*[FadeIn(b) for b in burst], lag_ratio=0.3), run_time=1.2)
        self.play(Create(arrow), FadeIn(ok))
        self.wait(2.2)
        return VGroup(lone, q, burst, arrow, ok)

    def stamps(self, c):
        def strip(times, y, verdict, col):
            frames = VGroup(*[VGroup(Rectangle(width=1.35, height=1.08, stroke_width=2).set_fill(D.SKY, 1),
                                     D.diver_pose(TUCK, 0.8 + k * np.pi / 2, ORIGIN, 1.3)) for k in range(3)])
            frames.arrange(RIGHT, buff=0.15).move_to(c + np.array([-1.3, y, 0]))
            labs = VGroup(*[txt(tm, 22, C_TIME).next_to(f, DOWN, buff=0.1) for tm, f in zip(times, frames)])
            v = txt(verdict, 26, col).next_to(frames, RIGHT, buff=0.5)
            return VGroup(frames, labs, v)

        a = strip(["2.50 s", "2.58 s", "2.67 s"], 1.25, "≈ 3 turns per second", C_INFO)
        b = strip(["2.5 s", "3.5 s", "4.5 s"], -1.15, "≈ ¼ turn per second", C_MISS)
        same = txt("same three frames", 22, C_DIM).move_to(c + np.array([-1.3, 0.05, 0]))
        self.say("With uneven gaps, the frames alone don't reveal speed.", wait=0)
        self.play(FadeIn(a[0]), FadeIn(b[0]), FadeIn(same))
        self.wait(1.0)
        self.say("Give every frame its timestamp, so the model knows how much time passed.", wait=0)
        self.play(FadeIn(a[1]), FadeIn(b[1]), run_time=0.8)
        self.play(FadeIn(a[2]), FadeIn(b[2]), run_time=0.8)
        self.wait(2.4)
        return VGroup(a, b, same)

    def scorer(self, c):
        question = txt("What happens after the second somersault?", 28, t2c={"somersault": C_FPS})
        question.move_to(c + 2.0 * UP)
        line = NumberLine(x_range=[0, 6, 1], length=8.2, color=GREY_B).move_to(c + 0.2 * UP)
        t_two = D.T_TAKEOFF + float(np.interp(2 * 2 * np.pi, D._THETA_FLIGHT, D._TAU))
        kw = Rectangle(width=line.n2p(D.T_ENTRY)[0] - line.n2p(D.T_TAKEOFF)[0], height=0.16, stroke_width=0)
        kw.set_fill(C_FPS, 0.6).move_to((line.n2p(D.T_TAKEOFF) + line.n2p(D.T_ENTRY)) / 2 + 0.45 * UP)
        kw_lab = txt("keyword match: the whole flight", 22, C_FPS).next_to(kw, UP, buff=0.08)
        need = Rectangle(width=line.n2p(D.T_ENTRY)[0] - line.n2p(t_two)[0], height=0.16, stroke_width=0)
        need.set_fill(C_INFO, 0.8).move_to((line.n2p(t_two) + line.n2p(D.T_ENTRY)) / 2 + 0.45 * DOWN)
        need_lab = txt("what the question needs", 22, C_INFO).next_to(need, DOWN, buff=0.08)
        scan = VGroup(*[D.pixel_frame(t, 0.62, 5, 3, border_width=1) for t in np.linspace(0.3, 5.7, 10)])
        scan.arrange(RIGHT, buff=0.06).move_to(c + 1.95 * DOWN)
        scan_lab = txt("cheap low-resolution pre-scan", 22, C_DIM).next_to(scan, UP, buff=0.1)
        self.say("A scorer that matches keywords sees 'somersault' all over the flight.", wait=0)
        self.play(FadeIn(question), Create(line), run_time=1.0)
        self.play(FadeIn(kw), FadeIn(kw_lab))
        self.wait(1.0)
        self.say("It can't read 'after', 'before' or 'how many'. Scoring must understand time.", wait=0)
        self.play(FadeIn(need), FadeIn(need_lab))
        self.wait(1.6)
        self.say("And it must cost far less than what it saves: score from cheap, low-resolution views.", wait=0)
        self.play(LaggedStart(*[FadeIn(s) for s in scan], lag_ratio=0.08), FadeIn(scan_lab), run_time=1.2)
        self.wait(2.4)
        return VGroup(question, line, kw, kw_lab, need, need_lab, scan, scan_lab)


# --------------------------------------------------------------------------
# S13: from theory to evidence
# --------------------------------------------------------------------------
class S13_Evidence(Explainer):
    TITLE = "What would test this"

    def construct(self):
        title = txt("What would test this", 40, C_FPS).to_edge(UP, buff=0.4)
        self.say("Everything so far is a model: physics, information theory and a stylized dive.\n"
                 "None of it is measured yet.", wait=0, anims=[FadeIn(title)])
        self.wait(1.8)
        spec = [("Accuracy vs. frame rate", "does the gain level off, or reverse?"),
                ("Real vs. duplicated frames", "new temporal information, or just more tokens?"),
                ("Fixed frame rate, varying token budget", "does the bottleneck bind?"),
                ("Uniform vs. adaptive sampling", "does moving frames help at the same budget?")]
        heads = [txt(a, 28) for a, _ in spec]
        x_q = -5.3 + max(h.width for h in heads) + 0.6
        rows = VGroup()
        for i, ((_, q), h) in enumerate(zip(spec, heads)):
            y = 1.85 - 0.8 * i
            num = txt(str(i + 1), 30, C_FPS).move_to([-5.8, y, 0])
            h.move_to([-5.3 + h.width / 2, y, 0])
            qt = txt(q, 24, C_DIM)
            qt.move_to([x_q + qt.width / 2, y, 0])
            rows.add(VGroup(num, h, qt))
        if rows.width > 12.4:
            rows.scale_to_fit_width(12.4)
        rows.set_x(0)
        foot = txt("on real Diving48 clips, with at least two VLM architectures", 24, C_INFO).move_to([0, -1.5, 0])
        self.say("Four experiments would separate the three effects.", wait=0)
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * RIGHT) for r in rows], lag_ratio=0.35), run_time=2.4)
        self.play(FadeIn(foot))
        self.wait(3.2)
        self.play(FadeOut(rows), FadeOut(foot), run_time=0.7)
        self.curves()
        self.clear_all()

    def curves(self):
        ax = Axes(x_range=[0, 5, 1], y_range=[0, 1, 1], x_length=8.0, y_length=3.4, tips=False,
                  axis_config={"color": GREY_B, "stroke_width": 2, "include_ticks": False})
        ax.move_to([-1.0, 0.05, 0])
        ticks = VGroup(*[txt(lab, 20, C_DIM).next_to(ax.c2p(x, 0), DOWN, buff=0.15)
                         for x, lab in enumerate(["0.5", "1", "2", "4", "8", "16"])])
        xl = txt("frames per second", 22, C_DIM).next_to(ax.x_axis, DOWN, buff=0.55).align_to(ax.x_axis, RIGHT)
        yl = txt("accuracy", 22, C_DIM).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.3)
        fixed_tok = ax.plot(lambda x: 0.3 + 0.45 * (1 - np.exp(-x / 1.1)) - 0.035 * max(0.0, x - 3.2) ** 2,
                            x_range=[0, 5, 0.02], color=C_TOK, stroke_width=4)
        fixed_bud = ax.plot(lambda x: 0.3 + 0.42 * np.exp(-((x - 2.3) / 1.5) ** 2),
                            x_range=[0, 5, 0.02], color=C_FPS, stroke_width=4)
        fixed_tok = DashedVMobject(fixed_tok, num_dashes=50)
        fixed_bud = DashedVMobject(fixed_bud, num_dashes=50)
        l_tok = txt("fixed tokens per frame:\nlevels off, may fall\nat long lengths", 22, C_TOK).move_to([5.0, 0.95, 0])
        l_bud = txt("fixed total budget:\npeaks, then frames\nget too coarse", 22, C_FPS).move_to([5.0, -0.75, 0])
        hyp = txt("hypotheses, not results", 26, C_WASTE, slant=ITALIC).move_to([-1.0, 2.3, 0])
        self.say("Two curves to measure: with fixed tokens per frame, and with a fixed total budget.", wait=0)
        self.play(Create(ax), FadeIn(ticks), FadeIn(xl), FadeIn(yl), FadeIn(hyp), run_time=1.2)
        self.play(Create(fixed_tok), FadeIn(l_tok), run_time=1.6)
        self.play(Create(fixed_bud), FadeIn(l_bud), run_time=1.6)
        self.say("Drawn here as the shapes the three lenses predict, not as data.\n"
                 "The experiments decide whether they hold.", wait=3.4)


# --------------------------------------------------------------------------
# S14: recap
# --------------------------------------------------------------------------
class S14_Recap(Explainer):
    TITLE = "Recap"

    def construct(self):
        t_top = ("Higher sampling rates give finer temporal observations,\n"
                 "but not proportionally more task-relevant information.")
        top = txt(t_top, 32).move_to([0, 2.8, 0])
        stages = [("Acquisition", "temporal redundancy limits\nwhat each new frame adds", C_WASTE),
                  ("Preservation", "a finite budget limits\nwhat survives", C_INFO),
                  ("Utilization", "attention dilution may limit\nwhat the model uses", C_TOK)]
        boxes = VGroup()
        for name, desc, col in stages:
            box = RoundedRectangle(width=3.9, height=1.7, corner_radius=0.15, color=col, stroke_width=2.5)
            head = txt(name, 32, col)
            body = txt(desc, 22, C_DIM)
            if body.width > box.width - 0.4:
                body.scale_to_fit_width(box.width - 0.4)
            VGroup(head, body).arrange(DOWN, buff=0.2).move_to(box)
            boxes.add(VGroup(box, head, body))
        boxes.arrange(RIGHT, buff=0.6).move_to([0, 0.95, 0])
        arrows = [Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.08, stroke_width=3, color=GREY_B)
                  for i in range(2)]
        t_goal = ("Under a finite budget, the goal is not the highest sampling rate,\n"
                  "but the most task-relevant information acquired, preserved and used.")
        goal = txt(t_goal, 28).move_to([0, -0.75, 0])
        t_tag = "Not more frames. Better-placed frames."
        tagline = txt(t_tag, 46, C_FPS).move_to([0, -1.8, 0])
        credits = txt(
            "All numbers come from basic physics or a toy model; no measured results are shown.\n"
            "Diving example: synthetic, in the style of Diving48 (Li, Li & Vasconcelos, ECCV 2018).  Lenses: data-processing and Fano\n"
            "inequalities; information bottleneck (Tishby, Pereira & Bialek, 1999); usable information (Xu et al., 2020); attention fading\n"
            "(Scalable-Softmax, 2025); context rot (Chroma, 2025).  Ideas distilled from frame and token allocation (Apollo, Opt-Visor),\n"
            "high-frame-rate video LLMs (F-16, MotionBench) and adaptive selection (AKS, BOLT, F2C, LoHi, KFS-Bench).",
            17, C_DIM).to_edge(DOWN, buff=0.35)
        self.narrate(t_top)
        self.play(FadeIn(top, shift=0.1 * UP), run_time=1.0)
        self.wait(3.0)
        for i, ((name, desc, _), b) in enumerate(zip(stages, boxes)):
            self.narrate(f"{name}: {' '.join(desc.split())}.")
            anims = [FadeIn(b, shift=0.1 * RIGHT)]
            if i > 0:
                anims.insert(0, GrowArrow(arrows[i - 1]))
            self.play(*anims, run_time=0.9)
            self.wait(1.9)
        self.narrate(t_goal)
        self.play(FadeIn(goal), run_time=1.0)
        self.wait(3.8)
        self.narrate(t_tag)
        self.play(Write(tagline), run_time=1.8)
        self.wait(2.0)
        self.play(FadeIn(credits))
        self.wait(4.5)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=1.2)
