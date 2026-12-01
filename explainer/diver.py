"""A procedural diver for the explainer video.

The diver is a jointed stick figure doing a Diving48-style dive class,
"Back, 3½ somersaults, no twist, tuck", from a 10 m platform. All units are
Manim scene units. The clip is 6 seconds long:

    0.00 - 1.20  standing at the edge, back to the water
    1.20 - 1.70  arms swing overhead
    1.70 - 1.95  crouch
    1.95 - 2.20  take-off extension
    2.20 - 3.70  flight: tuck, 3½ backward somersaults, open, line up
    3.70         hands hit the water, then splash and ripples

The spin rate follows conservation of angular momentum (omega ~ 1 / I), so
the diver turns fast while tucked and slowly when stretched out. Because the
motion is synthetic, the rotation rate and flight time are known exactly,
which the aliasing demo relies on.
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLACK,
    WHITE,
    Circle,
    Line,
    Polygon,
    Rectangle,
    VGroup,
    VMobject,
    ManimColor,
    interpolate_color,
)
from manim.constants import CapStyleType, LineJointType

# --------------------------------------------------------------------------
# World layout
# --------------------------------------------------------------------------
PLATFORM_TOP = 1.75
PLATFORM_EDGE = 2.3
PLATFORM_RIGHT = 7.8
PLATFORM_THICK = 0.22
TOWER_X = (3.5, 4.3)
WATER_Y = -2.3
WATER_BOTTOM = -2.72
FEET_X = PLATFORM_EDGE + 0.12

CLIP_LEN = 6.0
T_TAKEOFF = 2.2
T_FLIGHT = 1.5
T_ENTRY = T_TAKEOFF + T_FLIGHT
SOMERSAULTS = 3.5
PLATFORM_METRES = 10.0

BODY_H = 0.85  # standing height in scene units

# Colours used for both vector drawings and the pixelated "token" frames.
SKY = ManimColor("#0b0f17")
PLATFORM_COLOR = ManimColor("#5a6270")
TOWER_COLOR = ManimColor("#3a404a")
WATER_COLOR = ManimColor("#1f5f86")
WATER_TOP_COLOR = ManimColor("#4fa3cf")
BODY_COLOR = ManimColor("#f4f1ea")
SUIT_COLOR = ManimColor("#f07167")
SPLASH_COLOR = ManimColor("#e8f6ff")

# Segment lengths as fractions of standing height.
L_SHIN, L_THIGH, L_TORSO = 0.26, 0.25, 0.30
L_UARM, L_FARM = 0.17, 0.16
NECK, HEAD_R = 0.10, 0.092

# Poses: (hip flexion, knee flexion, shoulder angle, elbow flexion), degrees.
POSES = {
    "stand": (0.0, 0.0, 8.0, 12.0),
    "arms_up": (0.0, 0.0, 172.0, 6.0),
    "crouch": (58.0, 95.0, -38.0, 6.0),
    "reach": (0.0, 0.0, 178.0, 0.0),
    "tuck": (138.0, 146.0, 22.0, 42.0),
    "entry": (0.0, 0.0, 180.0, 0.0),
}

SCHEDULE = [
    (0.00, "stand"),
    (1.00, "stand"),
    (1.55, "arms_up"),
    (1.95, "crouch"),
    (2.20, "reach"),
    (2.38, "tuck"),
    (3.30, "tuck"),
    (3.48, "entry"),
    (CLIP_LEN, "entry"),
]

MASSES = {  # (segment endpoints, mass)
    "head": (("C", "C"), 0.08),
    "torso": (("H", "S"), 0.46),
    "thigh": (("H", "K"), 0.22),
    "shin": (("K", "F"), 0.10),
    "uarm": (("S", "E"), 0.08),
    "farm": (("E", "W"), 0.06),
}

JOINTS = ("H", "S", "C", "K", "F", "E", "W")


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _dir(a: float) -> np.ndarray:
    return np.array([np.cos(a), np.sin(a)])


def pose_at(t: float) -> np.ndarray:
    """Joint angles (degrees) at clip time t, blended between keyframes."""
    for (t0, p0), (t1, p1) in zip(SCHEDULE[:-1], SCHEDULE[1:]):
        if t0 <= t <= t1:
            a = 0.0 if t1 == t0 else smooth((t - t0) / (t1 - t0))
            return (1 - a) * np.array(POSES[p0]) + a * np.array(POSES[p1])
    return np.array(POSES[SCHEDULE[-1][1]])


def skeleton(pose, theta: float) -> dict[str, np.ndarray]:
    """Joint positions for unit height, hip at the origin.

    theta = 0 means upright, facing +x. Increasing theta tips the head
    toward -x (backward), so a back somersault has theta increasing.
    """
    h, k, s, e = np.radians(np.asarray(pose, dtype=float))
    up = theta + np.pi / 2
    down = theta - np.pi / 2
    H = np.zeros(2)
    S = H + L_TORSO * _dir(up)
    C = S + NECK * _dir(up)
    a_thigh = down + h
    K = H + L_THIGH * _dir(a_thigh)
    F = K + L_SHIN * _dir(a_thigh - k)
    a_arm = down + s
    E = S + L_UARM * _dir(a_arm)
    W = E + L_FARM * _dir(a_arm + e)
    return dict(H=H, S=S, C=C, K=K, F=F, E=E, W=W)


def com_of(sk: dict[str, np.ndarray]) -> np.ndarray:
    tot = np.zeros(2)
    m_sum = 0.0
    for (a, b), m in MASSES.values():
        tot += m * 0.5 * (sk[a] + sk[b])
        m_sum += m
    return tot / m_sum


def inertia_of(pose) -> float:
    sk = skeleton(pose, 0.0)
    c = com_of(sk)
    inertia = 0.0
    for (a, b), m in MASSES.values():
        mid = 0.5 * (sk[a] + sk[b])
        length = np.linalg.norm(sk[a] - sk[b])
        inertia += m * (np.sum((mid - c) ** 2) + length**2 / 12.0)
    inertia += MASSES["head"][1] * HEAD_R**2 / 2
    return inertia


# --------------------------------------------------------------------------
# Rotation: omega ~ 1 / I during flight, normalised to 3½ turns.
# --------------------------------------------------------------------------
THETA_TAKEOFF = 0.30
_TAU = np.linspace(0.0, T_FLIGHT, 1501)
_W = np.array([1.0 / inertia_of(pose_at(T_TAKEOFF + x)) for x in _TAU])
_CUM = np.concatenate([[0.0], np.cumsum(0.5 * (_W[1:] + _W[:-1]) * np.diff(_TAU))])
_TOTAL_TURN = 2 * np.pi * SOMERSAULTS - THETA_TAKEOFF
_THETA_FLIGHT = THETA_TAKEOFF + _TOTAL_TURN * _CUM / _CUM[-1]
OMEGA_TUCK = _TOTAL_TURN / _CUM[-1] / inertia_of(POSES["tuck"])  # rad/s


def theta_at(t: float) -> float:
    if t < 1.95:
        return 0.0
    if t < T_TAKEOFF:
        return THETA_TAKEOFF * smooth((t - 1.95) / (T_TAKEOFF - 1.95))
    if t <= T_ENTRY:
        return float(np.interp(t - T_TAKEOFF, _TAU, _THETA_FLIGHT))
    return float(_THETA_FLIGHT[-1])


# --------------------------------------------------------------------------
# Centre of mass: feet planted until take-off, then a ballistic arc whose
# gravity is chosen so the fingertips touch the water exactly at T_ENTRY.
# --------------------------------------------------------------------------
def _planted_com(t: float) -> np.ndarray:
    sk = skeleton(pose_at(t), theta_at(t))
    return np.array([FEET_X, PLATFORM_TOP]) + BODY_H * (com_of(sk) - sk["F"])


_P0 = _planted_com(T_TAKEOFF)
_VX, _VY = -0.45, 1.55
_SK_END = skeleton(POSES["entry"], _THETA_FLIGHT[-1])
_TIP_DROP = BODY_H * (com_of(_SK_END)[1] - _SK_END["W"][1])
_COM_Y_END = WATER_Y + _TIP_DROP
_G = 2 * (_P0[1] + _VY * T_FLIGHT - _COM_Y_END) / T_FLIGHT**2


def com_at(t: float) -> np.ndarray:
    if t <= T_TAKEOFF:
        return _planted_com(t)
    tau = t - T_TAKEOFF
    return _P0 + np.array([_VX * tau, _VY * tau - 0.5 * _G * tau**2])


ENTRY_X = float(com_at(T_ENTRY)[0])


def joints_world(t: float) -> dict[str, np.ndarray]:
    """Joint positions in scene coordinates at clip time t."""
    pose, theta = pose_at(t), theta_at(t)
    return place(pose, theta, com_at(t), BODY_H)


def place(pose, theta: float, com: np.ndarray, height: float) -> dict[str, np.ndarray]:
    sk = skeleton(pose, theta)
    c = com_of(sk)
    return {k: np.asarray(com) + height * (v - c) for k, v in sk.items()}


def visible_diver(t: float) -> bool:
    return t < T_ENTRY + 0.06


# --------------------------------------------------------------------------
# How fast the picture changes, as a frame rate. Rule of thumb: a frame every
# quarter turn, so a spin of r turns/s needs 4r frames/s. Limb motion (arm
# swing, take-off, kick-out) is converted with the same quarter-turn arc of a
# tucked body, at a lower weight because it is smooth and predictable. The
# splash and ripples get their own bumps, and stillness gets a small floor.
# --------------------------------------------------------------------------
_SK_TUCK = skeleton(POSES["tuck"], 0.0)
R_TUCK = BODY_H * max(np.linalg.norm(v - com_of(_SK_TUCK)) for v in _SK_TUCK.values())
QUARTER_TURN = 0.5 * np.pi * R_TUCK


def spin_rate(t: float, dt: float = 1e-3) -> float:
    """Somersault rate in turns per second."""
    return abs(theta_at(min(t + dt, CLIP_LEN)) - theta_at(max(t - dt, 0.0))) / (2 * dt) / (2 * np.pi)


def _body_frame(t):
    sk = skeleton(pose_at(t), 0.0)
    c = com_of(sk)
    return BODY_H * np.array([sk[k] - c for k in JOINTS])


def limb_speed(t: float, dt: float = 1e-3) -> float:
    a, b = _body_frame(max(t - dt, 0.0)), _body_frame(min(t + dt, CLIP_LEN))
    return float(np.max(np.linalg.norm(b - a, axis=1)) / (2 * dt))


def needed_fps(t: float) -> float:
    base = 0.6
    body = 0.0
    if t < T_ENTRY + 0.02:
        body = 4.0 * spin_rate(t) + 0.45 * limb_speed(t) / QUARTER_TURN
    splash = 4.5 * np.exp(-0.5 * ((t - (T_ENTRY + 0.2)) / 0.14) ** 2)
    ripple = 1.2 * np.exp(-(t - T_ENTRY) / 0.8) if t > T_ENTRY else 0.0
    return float(base + body + splash + ripple)


_NT = np.linspace(0, CLIP_LEN, 1201)
_NF_RAW = np.array([needed_fps(x) for x in _NT])
_KER = np.exp(-0.5 * (np.arange(-20, 21) / 8.0) ** 2)
_NF = np.convolve(np.pad(_NF_RAW, 20, mode="edge"), _KER / _KER.sum(), mode="valid")


def needed_fps_smooth(t: float) -> float:
    return float(np.interp(t, _NT, _NF))


def frames_needed(t0: float = 0.0, t1: float = CLIP_LEN) -> float:
    m = (_NT >= t0) & (_NT <= t1)
    return float(np.trapezoid(_NF[m], _NT[m]))


# --------------------------------------------------------------------------
# Vector drawing
# --------------------------------------------------------------------------
def draw_body(j: dict[str, np.ndarray], height: float, color=BODY_COLOR,
              opacity: float = 1.0, stroke_scale: float = 1.0, suit=True) -> VGroup:
    sw = 6.5 * stroke_scale * height / BODY_H

    def poly(names, col, width):
        m = VMobject(joint_type=LineJointType.ROUND)
        m.set_points_as_corners([np.array([*j[n], 0.0]) for n in names])
        m.set_stroke(col, width=width, opacity=opacity)
        m.set_cap_style(CapStyleType.ROUND)
        return m

    head = Circle(radius=HEAD_R * height, stroke_width=0)
    head.set_fill(color, opacity=opacity).move_to([*j["C"], 0.0])
    torso_col = SUIT_COLOR if suit else color
    return VGroup(
        poly(("F", "K", "H"), color, sw),
        poly(("H", "S"), torso_col, 1.55 * sw),
        poly(("S", "E", "W"), color, 0.85 * sw),
        head,
    )


def _clip_segment(a, b, box):
    """Liang-Barsky clip of segment a-b to box (x0, x1, y0, y1); None if outside."""
    x0, x1, y0, y1 = box
    d = b - a
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], a[0] - x0), (d[0], x1 - a[0]), (-d[1], a[1] - y0), (d[1], y1 - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return a + t0 * d, a + t1 * d


def draw_body_clipped(j: dict[str, np.ndarray], height: float, box, color=BODY_COLOR,
                      opacity: float = 1.0) -> VGroup:
    """Like draw_body, but every segment is clipped to box (x0, x1, y0, y1)."""
    sw = 6.5 * height / BODY_H
    g = VGroup()
    for (a, b), col, w in ((("F", "K"), color, sw), (("K", "H"), color, sw),
                           (("H", "S"), SUIT_COLOR, 1.55 * sw),
                           (("S", "E"), color, 0.85 * sw), (("E", "W"), color, 0.85 * sw)):
        seg = _clip_segment(j[a], j[b], box)
        if seg is None:
            continue
        ln = Line([*seg[0], 0.0], [*seg[1], 0.0]).set_stroke(col, width=w, opacity=opacity)
        ln.set_cap_style(CapStyleType.ROUND)
        g.add(ln)
    c = j["C"]
    x0, x1, y0, y1 = box
    if x0 <= c[0] <= x1 and y0 <= c[1] <= y1:
        g.add(Circle(radius=HEAD_R * height, stroke_width=0).set_fill(color, opacity).move_to([*c, 0.0]))
    return g


def diver_at(t: float, **kw) -> VGroup:
    # Always return the same structure: Manim pads an empty group with
    # round-capped null points, which render as a stray dot.
    if not visible_diver(t):
        kw["opacity"] = 0.0
        return draw_body(joints_world(T_ENTRY + 0.05), BODY_H, **kw)
    return draw_body(joints_world(t), BODY_H, **kw)


def diver_pose(pose, theta: float, center, height: float, **kw) -> VGroup:
    return draw_body(place(pose, theta, np.asarray(center)[:2], height), height, **kw)


def world_back(include_tower: bool = True) -> VGroup:
    """Platform and tower: drawn behind the diver."""
    g = VGroup()
    if include_tower:
        tower = Rectangle(width=TOWER_X[1] - TOWER_X[0], height=PLATFORM_TOP - WATER_Y,
                          stroke_width=0).set_fill(TOWER_COLOR, 1)
        tower.move_to([sum(TOWER_X) / 2, (PLATFORM_TOP + WATER_Y) / 2 - PLATFORM_THICK / 2, 0])
        g.add(tower)
    slab = Rectangle(width=PLATFORM_RIGHT - PLATFORM_EDGE, height=PLATFORM_THICK,
                     stroke_width=0).set_fill(PLATFORM_COLOR, 1)
    slab.move_to([(PLATFORM_RIGHT + PLATFORM_EDGE) / 2, PLATFORM_TOP - PLATFORM_THICK / 2, 0])
    g.add(slab)
    return g


def world_front(x0: float = -8.0, x1: float = 8.0) -> VGroup:
    """The pool: drawn in front of the diver so the body disappears under water."""
    water = Rectangle(width=x1 - x0, height=WATER_Y - WATER_BOTTOM, stroke_width=0)
    water.set_fill(WATER_COLOR, 1).move_to([(x0 + x1) / 2, (WATER_Y + WATER_BOTTOM) / 2, 0])
    surface = Line([x0, WATER_Y, 0], [x1, WATER_Y, 0], stroke_width=3, color=WATER_TOP_COLOR)
    return VGroup(water, surface)


def world() -> VGroup:
    return VGroup(world_back(), world_front())


def splash_at(t: float, xlim=(-8.0, 8.0), width_scale: float = 1.0) -> VGroup:
    """Crown splash and three ripples around the entry point, in scene units.

    The group always has the same four parts; inactive parts are transparent.
    """
    s = t - T_ENTRY
    hgt = 0.75 * np.sin(np.pi * s / 0.6) if 0 <= s <= 0.6 else 0.0
    wid = 0.18 + 0.55 * min(max(s, 0.0), 0.6) / 0.6
    xs = np.linspace(-1, 1, 9)
    h_draw = max(hgt, 0.02)
    top = [np.array([ENTRY_X + wid * x, WATER_Y + h_draw * (0.55 + 0.45 * np.cos(3.2 * x) ** 2) * (1 - 0.35 * abs(x)), 0])
           for x in xs]
    pts = [np.array([ENTRY_X - wid, WATER_Y, 0])] + top + [np.array([ENTRY_X + wid, WATER_Y, 0])]
    crown = Polygon(*pts, stroke_width=0)
    crown.set_fill(SPLASH_COLOR, (0.85 * (1 - s / 0.6) + 0.15) if hgt > 0.01 else 0.0)
    g = VGroup(crown)
    for k in range(3):
        r = s - 0.05 - 0.25 * k
        rad = 0.25 + 0.9 * max(r, 0.0)
        op = max(0.0, 0.8 * (1 - r / 2.0)) if r > 0 else 0.0
        a, b = max(ENTRY_X - rad, xlim[0]), min(ENTRY_X + rad, xlim[1])
        if b - a < 0.02:
            a, b, op = ENTRY_X - 0.05, ENTRY_X + 0.05, 0.0
        ln = Line([a, WATER_Y, 0], [b, WATER_Y, 0], stroke_width=4 * width_scale, color=SPLASH_COLOR,
                  stroke_opacity=op)
        ln.set_cap_style(CapStyleType.BUTT)
        g.add(ln)
    return g


# --------------------------------------------------------------------------
# What a model sees: a camera that follows the diver vertically.
# --------------------------------------------------------------------------
WIN_H = 1.55
WIN_W = WIN_H * 16 / 10
WIN_CX = 1.95


def camera_center(t: float) -> np.ndarray:
    cy = com_at(t)[1] if visible_diver(t) else WATER_Y + 0.55
    cy = min(max(cy, WATER_Y + 0.55), PLATFORM_TOP + 0.42)
    return np.array([WIN_CX, cy])


def _clip_rect(x0, x1, y0, y1, wx0, wx1, wy0, wy1):
    a, b = max(x0, wx0), min(x1, wx1)
    c, d = max(y0, wy0), min(y1, wy1)
    if a >= b or c >= d:
        return None
    return a, b, c, d


def snapshot(t: float, width: float, border_color=WHITE, border_width: float = 2.0,
             zoom: float = 1.0, center=None) -> VGroup:
    """A vector thumbnail of the follow-camera view at time t (centred at ORIGIN).

    zoom > 1 gives a close-up centred on the diver; center fixes the camera.
    """
    height = width * 10 / 16
    win_h, win_w = WIN_H / zoom, WIN_W / zoom
    if center is not None:
        cx, cy = center
    elif zoom != 1.0 and visible_diver(t):
        cx, cy = com_at(t)
    else:
        cx, cy = camera_center(t)
    wx0, wx1, wy0, wy1 = cx - win_w / 2, cx + win_w / 2, cy - win_h / 2, cy + win_h / 2
    k = width / win_w
    shift = np.array([cx, cy, 0.0])

    def to_local(x, y):
        return np.array([(x - cx) * k, (y - cy) * k, 0.0])

    def rect(x0, x1, y0, y1, col):
        r = _clip_rect(x0, x1, y0, y1, wx0, wx1, wy0, wy1)
        if not r:
            return None
        a, b, c, d = r
        m = Rectangle(width=(b - a) * k, height=(d - c) * k, stroke_width=0).set_fill(col, 1)
        return m.move_to(to_local((a + b) / 2, (c + d) / 2))

    g = VGroup(Rectangle(width=width, height=height, stroke_width=0).set_fill(SKY, 1))
    for args in ((TOWER_X[0], TOWER_X[1], WATER_Y, PLATFORM_TOP - PLATFORM_THICK, TOWER_COLOR),
                 (PLATFORM_EDGE, PLATFORM_RIGHT, PLATFORM_TOP - PLATFORM_THICK, PLATFORM_TOP, PLATFORM_COLOR)):
        m = rect(*args)
        if m is not None:
            g.add(m)
    if visible_diver(t):
        j = joints_world(t)
        inset = 0.03 * win_h
        box = (wx0 + inset, wx1 - inset, max(wy0 + inset, WATER_Y), wy1 - inset)
        jl = {n: to_local(*p)[:2] for n, p in j.items()}
        bl = (to_local(box[0], box[2]), to_local(box[1], box[3]))
        g.add(draw_body_clipped(jl, BODY_H * k, (bl[0][0], bl[1][0], bl[0][1], bl[1][1])))
    m = rect(-20, 20, WATER_BOTTOM, WATER_Y, WATER_COLOR)
    if m is not None:
        g.add(m)
    if wy0 < WATER_Y < wy1:
        g.add(Line(to_local(wx0, WATER_Y), to_local(wx1, WATER_Y), stroke_width=1.5, color=WATER_TOP_COLOR))
        sp = splash_at(t, xlim=(wx0, wx1), width_scale=0.6)
        g.add(sp.shift(-shift).scale(k, about_point=np.zeros(3)))
    g.add(Rectangle(width=width, height=height, stroke_width=border_width, color=border_color))
    return g


# --------------------------------------------------------------------------
# Pixelated thumbnails: a frame turned into a grid of "tokens".
# --------------------------------------------------------------------------
def _seg_dist(p, a, b):
    ab = b - a
    tt = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + tt[:, None] * ab), axis=1)


def color_field(t: float, pts: np.ndarray) -> np.ndarray:
    """RGB colours of scene points (N x 2) at clip time t."""
    rgb = np.tile(SKY.to_rgb(), (len(pts), 1))
    x, y = pts[:, 0], pts[:, 1]
    tower = (x >= TOWER_X[0]) & (x <= TOWER_X[1]) & (y <= PLATFORM_TOP) & (y >= WATER_Y)
    rgb[tower] = TOWER_COLOR.to_rgb()
    slab = (x >= PLATFORM_EDGE) & (y <= PLATFORM_TOP) & (y >= PLATFORM_TOP - PLATFORM_THICK)
    rgb[slab] = PLATFORM_COLOR.to_rgb()
    if visible_diver(t):
        j = joints_world(t)
        r = 0.05 * BODY_H
        limbs = np.zeros(len(pts), bool)
        for a, b in (("F", "K"), ("K", "H"), ("S", "E"), ("E", "W")):
            limbs |= _seg_dist(pts, j[a], j[b]) <= r
        limbs |= np.linalg.norm(pts - j["C"], axis=1) <= HEAD_R * BODY_H
        rgb[limbs] = BODY_COLOR.to_rgb()
        rgb[_seg_dist(pts, j["H"], j["S"]) <= 1.5 * r] = SUIT_COLOR.to_rgb()
    rgb[y <= WATER_Y] = WATER_COLOR.to_rgb()
    s = t - T_ENTRY
    if 0 <= s <= 0.6:
        hgt = 0.75 * np.sin(np.pi * s / 0.6)
        wid = 0.18 + 0.55 * s / 0.6
        crown = (np.abs(x - ENTRY_X) <= wid) & (y >= WATER_Y) & (y <= WATER_Y + hgt * (1 - 0.5 * np.abs(x - ENTRY_X) / wid))
        rgb[crown] = SPLASH_COLOR.to_rgb()
    return rgb


def pixel_colors(t: float, cols: int, rows: int, ss: int = 4, center=None, zoom: float = 1.0) -> np.ndarray:
    cx, cy = camera_center(t) if center is None else center
    win_w, win_h = WIN_W / zoom, WIN_H / zoom
    cw, ch = win_w / cols, win_h / rows
    offs = (np.arange(ss) + 0.5) / ss
    gx = cx - win_w / 2 + (np.arange(cols)[:, None] + offs[None, :]).ravel() * cw
    gy = cy - win_h / 2 + (np.arange(rows)[:, None] + offs[None, :]).ravel() * ch
    X, Y = np.meshgrid(gx, gy)  # (rows*ss, cols*ss)
    rgb = color_field(t, np.stack([X.ravel(), Y.ravel()], axis=1)).reshape(rows * ss, cols * ss, 3)
    return rgb.reshape(rows, ss, cols, ss, 3).mean(axis=(1, 3))  # (rows, cols, 3), row 0 at bottom


def pixel_frame(t: float, width: float, cols: int, rows: int, border_color=WHITE,
                border_width: float = 2.0, ss: int = 4) -> VGroup:
    """Follow-camera view at time t, box-filtered down to cols x rows tokens."""
    height = width * 10 / 16
    rgb = pixel_colors(t, cols, rows, ss)
    pw, ph = width / cols, height / rows
    g = VGroup()
    for r in range(rows):
        for c in range(cols):
            col = ManimColor.from_rgb(np.clip(rgb[r, c], 0, 1))
            sq = Rectangle(width=pw, height=ph).set_fill(col, 1).set_stroke(col, width=0.8)
            sq.move_to([-width / 2 + (c + 0.5) * pw, -height / 2 + (r + 0.5) * ph, 0])
            g.add(sq)
    g.add(Rectangle(width=width, height=height, stroke_width=border_width, color=border_color))
    return g


def head_angle(t: float) -> float:
    """Angle of the head around the centre of mass (for the dial view)."""
    j = joints_world(t)
    v = j["C"] - com_at(t)
    return float(np.arctan2(v[1], v[0]))


if __name__ == "__main__":
    print(f"g (scene units/s^2) = {_G:.2f}; real g in these units = {9.81 * (PLATFORM_TOP - WATER_Y) / PLATFORM_METRES:.2f}")
    print(f"tuck spin = {OMEGA_TUCK / (2 * np.pi):.2f} turns/s; entry x = {ENTRY_X:.2f}")
    print(f"I(tuck)/I(entry) = {inertia_of(POSES['tuck']) / inertia_of(POSES['entry']):.2f}")
    for tt in np.arange(0, 6.01, 0.25):
        print(f"t={tt:4.2f}  needed fps={needed_fps_smooth(tt):5.2f}  theta/2pi={theta_at(tt) / (2 * np.pi):5.2f}  com={np.round(com_at(tt), 2)}")
    print(f"frames needed over clip = {frames_needed():.1f}; at 12 fps uniform = {12 * CLIP_LEN:.0f}")
    print(f"flight frames needed = {frames_needed(T_TAKEOFF, T_ENTRY):.1f}")
