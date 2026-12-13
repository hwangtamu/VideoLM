"""Shared look for the PEEK explainer: a light theme, fonts, colours and captions.

Same conventions as the other light-theme videos in this repository (CMU Serif, captions at the
bottom, NARRATION_LOG for make_narration.sh, a hold so every caption can be read aloud), with a
palette for this paper: the agent and its question-specific work are blue, orientation work is teal,
the context map and PEEK itself are green, and the three cache modules each get a colour: the
Distiller purple, the Cartographer orange and the Evictor red. ACE, the prompt-learning baseline, is
gold, and the plain agent and other baselines are grey.
"""

from __future__ import annotations

import os

from manim import (DOWN, ITALIC, UP, Brace, Circle, DashedLine, Dot, FadeIn, FadeOut, Line, MathTex, Polygon,
                   Rectangle, RoundedRectangle, Scene, Square, Tex, Text, VGroup, VMobject, config)

FONT = "CMU Serif"
MONO = "JetBrains Mono"
BG = "#FAF8F3"        # warm off-white paper
INK = "#1F2328"       # main text and strokes
SOFT = "#5A6270"      # secondary text
FAINT = "#C9CDD3"     # grid lines, guides
CAPTION = "#343A42"

C_AGENT = "#2B6CB0"   # the agent (an RLM), and question-specific work
C_AGENT_L = "#DCE8F5"
C_ORIENT = "#2C7A7B"  # orientation work: what the context is and how it is organized
C_ORIENT_L = "#D5ECEC"
C_MAP = "#2F855A"     # the context map, and PEEK
C_MAP_L = "#E1F2E6"
C_DIST = "#6B46C1"    # the Distiller
C_DIST_L = "#E9E2F8"
C_CART = "#DD6B20"    # the Cartographer
C_CART_L = "#FBE3CF"
C_EVICT = "#C53030"   # the Evictor, and anything removed or harmful
C_EVICT_L = "#F8DADA"
C_ACE = "#B7791F"     # ACE, the prompt-learning baseline
C_BASE = "#8A919C"    # the plain agent and the other baselines
C_CHAT = "#4C78A8"    # shared chat
C_RAG = "#9C6B4E"     # RAG
C_COMP = "#3E8E8A"    # compaction agent
C_GOOD = "#2F855A"
C_BAD = "#C53030"
CODE_BG = "#F1EEE6"
CODE_EDGE = "#D9D3C4"

config.background_color = BG
for cls in (VMobject, MathTex, Tex, Line, DashedLine, Brace, Rectangle, RoundedRectangle, Square, Polygon, Circle,
            Dot):
    cls.set_default(color=INK)


def txt(s: str, size: float = 30, color=INK, **kw) -> Text:
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def mono(s: str, size: float = 22, color=INK, **kw) -> Text:
    return Text(s, font=MONO, font_size=size, color=color, **kw)


def tag(text: str, size: float = 18) -> Text:
    """A small italic note marking schematic or approximate content."""
    return Text(text, font=FONT, font_size=size, color=SOFT, slant=ITALIC)


def tex(s: str, size: float = 36, color=INK, **kw) -> MathTex:
    return MathTex(s, font_size=size, color=color, **kw)


class Explainer(Scene):
    """Captions at the bottom of the frame; every caption is logged for narration.md."""

    TITLE = ""
    WPS = 2.6  # narration speed, words per second (about 155 words per minute)

    def setup(self):
        self.camera.background_color = BG
        self.caption = None
        self._line_start = None
        self._line_need = 0.0

    def hold(self):
        """Pause until the current narration line has had time to be read aloud."""
        if self._line_start is not None:
            left = self._line_need - (self.renderer.time - self._line_start)
            if left > 0.05:
                self.wait(left)
        self._line_start = None

    def narrate(self, text: str):
        self.hold()
        self._line_start = self.renderer.time
        self._line_need = 0.6 + len(text.split()) / self.WPS
        log = os.environ.get("NARRATION_LOG")
        if log:
            with open(log, "a") as fh:
                fh.write(f"{type(self).__name__}\t{self.TITLE}\t{' '.join(text.split())}\n")
        self._time_log(" ".join(text.split()))

    def _time_log(self, text: str):
        """With CAPTION_TIMES set, log when each caption starts (used to check pacing)."""
        log = os.environ.get("CAPTION_TIMES")
        if log:
            with open(log, "a") as fh:
                fh.write(f"{type(self).__name__}\t{self.renderer.time:.2f}\t{text}\n")

    def tear_down(self):
        self._time_log("<END>")
        super().tear_down()

    @staticmethod
    def caption_mob(text: str, t2c=None):
        """One line at 30 pt if it fits, else two balanced lines at 28 pt."""
        t2c = t2c or {}
        one = txt(text, 30, CAPTION, t2c=t2c)
        if one.width <= 13.0:
            return one
        words = text.split()
        half = len(text) / 2
        best, best_d = 1, None
        pos = 0
        for i, w in enumerate(words[:-1]):
            pos += len(w) + 1
            d = abs(pos - half)
            if best_d is None or d < best_d:
                best, best_d = i + 1, d
        a = txt(" ".join(words[:best]), 28, CAPTION, t2c=t2c)
        b = txt(" ".join(words[best:]), 28, CAPTION, t2c=t2c)
        g = VGroup(a, b).arrange(DOWN, buff=0.13)
        if g.width > 13.2:
            g.scale_to_fit_width(13.2)
        return g

    def say(self, text: str, wait: float | None = None, t2c=None, anims=(), run_time=0.5):
        self.narrate(text)
        new = self.caption_mob(text, t2c)
        new.to_edge(DOWN, buff=0.3)
        group = [FadeIn(new, shift=0.08 * UP), *anims]
        if self.caption is not None:
            group.append(FadeOut(self.caption, shift=0.08 * UP))
        self.play(*group, run_time=run_time)
        self.caption = new
        if wait is None:
            wait = max(1.4, 0.3 * len(text.split()))
        if wait > 0:
            self.wait(wait)

    def clear_all(self, run_time=0.7):
        self.hold()
        mobs = list(self.mobjects)
        for m in mobs:
            m.clear_updaters()
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)
        self.remove(*self.mobjects)
        self.caption = None
