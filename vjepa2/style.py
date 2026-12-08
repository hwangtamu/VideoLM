"""Shared look for the V-JEPA 2 explainer: fonts, colours and captions.

Kept separate from explainer/fps_explainer.py so the two videos stay
independent; the conventions are the same (CMU Serif, dark background,
captions at the bottom, NARRATION_LOG for make_narration.sh).
"""

from __future__ import annotations

import os

from manim import (BLUE, BLUE_B, DOWN, GREEN, GREY_A, GREY_B, GREY_D, ITALIC, ORANGE, RED, TEAL, UP, WHITE,
                   YELLOW, FadeIn, FadeOut, Scene, Text)

FONT = "CMU Serif"
C_ACC = YELLOW      # emphasis, the predictor, the planner
C_ENC = BLUE        # encoders and representations
C_TGT = GREEN       # targets and goals
C_TOK = TEAL        # tokens
C_BAD = RED         # failure modes
C_WARN = ORANGE
C_ACT = BLUE_B      # actions
C_DIM = GREY_B
C_FAINT = GREY_D


def txt(s: str, size: float = 30, color=WHITE, **kw) -> Text:
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def tag(text: str, size: float = 18) -> Text:
    """A small italic note marking schematic or illustrative content."""
    return Text(text, font=FONT, font_size=size, color=C_DIM, slant=ITALIC)


class Explainer(Scene):
    """Captions at the bottom of the frame; every caption is logged for narration.md."""

    TITLE = ""

    def setup(self):
        self.caption = None

    def narrate(self, text: str):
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

    def clear_all(self, run_time=0.7):
        mobs = list(self.mobjects)
        for m in mobs:
            m.clear_updaters()
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)
        self.remove(*self.mobjects)
        self.caption = None
