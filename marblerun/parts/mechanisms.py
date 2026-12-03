"""Moving parts (stl/mechanisms/): switch, paddle wheel, tipper (seesaw).

Tiles use the track frame: inlet at (0, 0) heading +Y, underside at z = 0. The
loose moving pieces are modelled in their own frames, given in each docstring.
How each one sits in its tile is defined in assemblies.py.
"""
from typing import Annotated, Literal

import numpy as np

from ..config import CELL, HU, CH_R, HALF_W, WALL_H, STEP, END_GAP, S2, MARBLE_G, PLA
from ..registry import Shape, generator
from ..sdf import mx, mn, capsule2, prof_open, cut_sockets
from .track import shaped_tile

E = END_GAP


# --- switch -----------------------------------------------------------------
SW_L, SW_PY = 120.0, 56.0            # tile length; pivot position along Y
SW_NOSE, SW_ARM, SW_TAU = 26.0, 24.0, np.radians(18.9)   # nose length, arm length, arm angle
SW_SWING = np.radians(23.1)          # rocker swing either side of centre
SW_SLOPE = (2 * HU - STEP) / SW_L
SW_HALF = 15.0


def _sw_floor(Y): return HU + (2 * HU - STEP) * (1 - np.clip(Y, 0, SW_L) / SW_L)


@generator(folder='mechanisms')
def switch_tile() -> Shape:
    """3 x 3 cells, 3u / 1u. Sends marbles alternately left and right.

    Inlet (0, 0); outlets at (-40, 120) and (+40, 120). switch_rocker sits on the
    pin. Its nose closes one branch, and each passing marble pushes a turnstile
    arm that flips the nose to the other side.
    """
    lo, hi = np.radians(-8.0), np.radians(48.0)

    def f(X, Y, Z):
        t = np.clip((Y - 20) / 80.0, 0, 1)
        g = 40 * (3 * t * t - 2 * t ** 3)
        gp = 40 * 6 * t * (1 - t) / 80.0
        cs = 1 / np.sqrt(1 + gp * gp)
        lat = np.minimum(np.abs(X - g), np.abs(X + g)) * cs
        fz = _sw_floor(Y)
        body = mx(np.minimum(lat - SW_HALF, np.abs(X) - g), E - Y, Y - (SW_L - E), -Z, Z - fz - 12.0)
        px, py = np.abs(X), Y - SW_PY
        rp = np.hypot(px, py)
        # swept arms and nose: wedges whose edges are pushed out by the capsule radius
        # plus clearance, so the parts near the hub don't clip the channel divider
        c = 2.5
        sector = mx(rp - (SW_ARM + c), -(np.cos(lo) * py - np.sin(lo) * px) - c, -(px * np.sin(hi) - py * np.cos(hi)) - c)
        nose = px * np.cos(SW_SWING) + py * np.sin(SW_SWING) - c
        plan = mn(rp - 6.5, sector, np.maximum(rp - (SW_NOSE + c), np.minimum(lat - CH_R, nose)))
        carve = np.minimum(prof_open(lat, Z - fz - CH_R), np.maximum(plan, fz - Z))
        d = np.maximum(body, -carve)
        nn = np.hypot(SW_SLOPE, 1.0); ny, nz = SW_SLOPE / nn, 1 / nn
        qy, qz = Y - SW_PY, Z - _sw_floor(SW_PY)
        al = qy * ny + qz * nz
        rad = np.sqrt(np.maximum(X * X + qy * qy + qz * qz - al * al, 0))
        boss = mx(rad - 4.5, -3 - al, al - 0.6)
        pin = mx(rad - 2.5, -3 - al, al - 11.5, (rad - 2.5 + (al - 10.9)) * S2)
        d = mn(d, boss, pin)
        return cut_sockets(d, X, Y, Z, [-CELL, 0.0, CELL], [20, 60, 100])
    w = 40 + SW_HALF + 0.5
    return Shape(f, (-w, w, 0, SW_L, 0, HU + 2 * HU - STEP + 12.0), 0.5)


@generator(folder='mechanisms')
def switch_rocker(tails: Annotated[bool, 'include the turnstile arms'] = True) -> Shape:
    """The rocker for switch_tile. Frame: pivot axis = Z, bottom at z = 0, nose toward -Y."""
    H = 10.0

    def f(X, Y, Z):
        r = np.hypot(X, Y)
        p = np.minimum(r - 4.5, capsule2(X, Y, 0, -3, 0, -SW_NOSE, 1.5))
        if tails:
            tx, ty = SW_ARM * np.cos(SW_TAU), SW_ARM * np.sin(SW_TAU)
            p = mn(p, capsule2(X, Y, 0, 0, tx, ty, 1.5), capsule2(X, Y, 0, 0, -tx, ty, 1.5))
        d = mx(p, -Z, Z - H, (p + 0.4 - Z) * S2)
        return np.maximum(d, -(r - 2.8))
    return Shape(f, (-26, 26, -28, 10, 0, H), 0.3)


# --- axle -------------------------------------------------------------------
@generator(folder='mechanisms')
def axle_pin(length: Annotated[float, 'pin length, mm'] = 34.0) -> Shape:
    """Pivot pin for the paddle wheel. Prints flat side down."""
    def f(X, Y, Z):
        return mx(np.hypot(Y, Z - 1.5) - 1.9, -Z, np.abs(X) - length / 2,
                  (np.hypot(Y, Z - 1.5) - 1.9 + (np.abs(X) - length / 2 + 0.6)) * S2)
    return Shape(f, (-length / 2, length / 2, -1.9, 1.9, 0, 3.4), 0.2)


# --- paddle wheel -----------------------------------------------------------
PW_AX = 26.0     # axle height above the floor at mid-tile
PW_TIP = 22.0    # blade tip radius


@generator(folder='mechanisms')
def paddle_tile() -> Shape:
    """1 x 2 cells, 3u / 1u. Straight track with two towers that carry paddle_wheel on an axle_pin."""
    L = 80.0; rise = 2 * HU - STEP
    za = HU + rise / 2 + PW_AX

    def towers(X, Y, Z):
        t = mx(CH_R - np.abs(X), np.abs(X) - HALF_W, np.abs(Y - 40) - 8, -Z, Z - (za + 5))
        slot = np.minimum(np.hypot(Y - 40, Z - za) - 2.2, np.maximum(np.abs(Y - 40) - 2.2, za - Z))
        return np.maximum(t, -slot)
    f, bb = shaped_tile(L, 2, lambda y, lin: lin, extra=towers)
    return Shape(f, bb[:5] + (za + 5,), 0.5)


@generator(folder='mechanisms')
def paddle_wheel(blades: Annotated[int, 'number of blades'] = 5) -> Shape:
    """Wheel for paddle_tile. Frame: axis = Z, printed flat."""
    n = blades

    def f(X, Y, Z):
        r = np.hypot(X, Y)
        hub = mx(r - 5.0, -Z, Z - 18.0)
        th = np.arctan2(Y, X)
        k = np.round(th / (2 * np.pi / n)) * (2 * np.pi / n)
        tang = r * np.sin(th - k); rad = r * np.cos(th - k)
        blade = mx(np.abs(tang) - 1.0, 3.0 - rad, rad - PW_TIP, 2.0 - Z, Z - 16.0)
        return np.maximum(np.minimum(hub, blade), -(r - 2.25))
    return Shape(f, (-PW_TIP, PW_TIP, -PW_TIP, PW_TIP, 0, 18.0), 0.35)


# --- tipper (seesaw / tipping bucket) ----------------------------------------
# The tray rocks on two knife-edge trunnions moulded onto its outer walls, which
# sit in V-grooves in the frame walls; nothing crosses the marble channel. At
# rest the tray leans back onto the block under its cups. When it tips, its
# front corner lands on the frame floor (the dump stop) and its back end rises
# in front of the inlet, so marbles arriving meanwhile wait there until it
# returns. Every marble therefore goes through the tray.
TP_L, TP_YP = 160.0, 94.0          # frame length; pivot position along Y
TP_REST = np.radians(5.0)          # tray angle at rest (front down)
TP_DUMP = np.radians(16.0)         # tray angle when dumped, set by the front corner meeting the floor
TP_BACK, TP_FRONT = 67.2, 58.0     # tray length behind / ahead of the pivot
TP_CUPX = 19.7                     # lateral position of the counterweight cups
TP_IN = 38.5                       # inlet floor height where it meets the tray (y = 24)
TP_GUARD = 4.0                     # extra wall height on the tray behind the pivot, where marbles drop in
KE_HALF = np.radians(30.0)         # half angle of the knife edge
KE_GROOVE = np.radians(45.0)       # half angle of the V-groove it sits in
KE_R, KE_X = 2.2, 15.6             # trunnion nose radius; how far out it reaches (|x|)


def _tp_floor(y):
    """Frame floor under the tray: the outlet ramp, and the dump stop for the tray's front corner."""
    return HU + 0.3 + 0.06 * (TP_L - y)


# pivot height: at TP_DUMP the underside's front corner (y = TP_FRONT, z = -10) touches the floor
TP_ZP = float(_tp_floor(TP_YP + TP_FRONT * np.cos(TP_DUMP) - 10 * np.sin(TP_DUMP))
              + TP_FRONT * np.sin(TP_DUMP) + 10 * np.cos(TP_DUMP))


def tray_point(y, z, th):
    """World (y, z) in tipper_frame of the tray-frame point (y, z) with the tray at angle th."""
    c, s = np.cos(th), np.sin(th)
    return TP_YP + c * y + s * z, TP_ZP - s * y + c * z


@generator(folder='mechanisms')
def tipper_frame() -> Shape:
    """1 x 4 cells, 5u / 1u. Carries a tipper_tray, whose trunnions drop into the two V-grooves."""
    L = TP_L; zin0 = 5 * HU - STEP
    t5 = np.tan(TP_REST)
    stub_lo = TP_ZP - TP_FRONT * np.sin(TP_REST) - 8 * np.cos(TP_REST) + 4.0
    cg, sg = np.cos(KE_GROOVE), np.sin(KE_GROOVE)

    def f(X, Y, Z):
        ax = np.abs(X)
        fin = zin0 - (zin0 - TP_IN) * np.clip(Y, 0, 24) / 24.0
        pillar = mx(ax - HALF_W, E - Y, Y - 24, -Z, Z - fin - WALL_H)
        rail = TP_ZP - 10 * np.cos(TP_REST) - 0.25 + t5 * (TP_YP - 10 * np.sin(TP_REST) - Y)
        block = mx(ax - 28.0, 23.5 - Y, Y - (TP_YP - 8), -Z, Z - rail)
        walls = mx(ax - 16.1, (TP_YP - 10) - Y, Y - (L - E), -Z, Z - (TP_ZP + 6))
        d = mn(pillar, block, walls)
        slot = mx(ax - 12.1, 24 - Y, Y - 154, _tp_floor(Y) - Z)
        inch = np.maximum(prof_open(X, Z - fin - CH_R), Y - 24.5)
        outch = np.maximum(prof_open(X, Z - (HU + 0.06 * (L - Y)) - CH_R), 24 - Y)
        groove = mx(np.abs(Y - TP_YP) * cg - (Z - TP_ZP) * sg, 12.0 - ax)
        d = np.maximum(d, -mn(slot, inch, outch, groove))
        stub = mx(6.0 - ax, ax - 10.0, 156 - Y, Y - (L - E), Z - (stub_lo + 8), (stub_lo - (ax - 6.0)) - Z)
        d = np.minimum(d, stub)
        return cut_sockets(d, X, Y, Z, [0.0], [20, 60, 100, 140])
    return Shape(f, (-28, 28, 0, L, 0, zin0 + WALL_H), 0.5)


def tray_sdf(lc):
    """Tray with counterweight cups at y = -lc. Frame: pivot axis = X axis
    through the origin (the knife-edge apex), +Y downstream. Returns (sdf, bbox).

    The knife edges point straight down when the tray is halfway through its
    swing, so they stay inside the grooves at both ends. Tilted that way they
    still print without supports (faces within 41 degrees of vertical)."""
    mid = (TP_REST + TP_DUMP) / 2
    cm, sm = np.cos(mid), np.sin(mid)
    ck, sk = np.cos(KE_HALF), np.sin(KE_HALF)
    kc = KE_R / sk                      # nose centre above the apex
    kt = kc - KE_R * sk                 # where the flanks meet the nose

    def f(X, Y, Z):
        ax = np.abs(X)
        inr = mx(ax - 11.1, -TP_BACK - Y, Y - TP_FRONT)
        # walls: marble-centre height, taller behind the pivot where marbles drop in from the inlet,
        # and up to the trunnion tops beside the pivot
        ear = np.where(np.abs(Y) < 5, kc + KE_R, np.where(Y < -20, TP_GUARD, 0.0))
        chan = mx(inr, -10 - Z, Z - ear, -mx(ax - CH_R, -8 - Z))
        rc = np.hypot(ax - TP_CUPX, Y + lc)
        cup = mx(rc - 10.2, -10 - Z, Z + 2, CH_R - ax, -mx(rc - 8.6, -8 - Z))
        u, v = cm * Y + sm * Z, -sm * Y + cm * Z           # tray frame turned to mid-swing
        prof = mn(mx(np.abs(u) * ck - v * sk, v - kt), np.hypot(u, v - kc) - KE_R)
        knife = mx(prof, CH_R - ax, ax - KE_X)
        return mn(chan, cup, knife)
    return f, (-30, 30, -TP_BACK, TP_FRONT, -10, kc + KE_R + 0.5)


def tray_backheavy(lc, h=0.25):
    """Back-heavy moment of the empty tray in marble*mm, and its mass in g."""
    f, bb = tray_sdf(lc)
    ax = [np.arange(bb[2 * i] - h, bb[2 * i + 1] + h, h, dtype=np.float32) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    ins = np.broadcast_to(f(X, Y, Z), (len(ax[0]), len(ax[1]), len(ax[2]))) < 0
    my = (ins * np.broadcast_to(Y, ins.shape)).sum() * h ** 3
    return -my * PLA / MARBLE_G, ins.sum() * h ** 3 * PLA


def tray_for(n):
    """Place the cups so the tray dumps when the n-th marble reaches the front.
    Returns (cup offset lc, balance info)."""
    d1 = TP_FRONT - 1.1
    c = np.cumsum([d1 - 16 * i for i in range(n)])
    target = (c[-1] + c[-2]) / 2
    lc = 40.0
    for _ in range(6):
        b, mass = tray_backheavy(lc)
        lc = np.clip(lc + (target - (2 * lc + b)) / 2, 21.0, TP_BACK - 10.5)
    b, mass = tray_backheavy(lc)
    return lc, dict(hold=float(c[-2]), trip=float(c[-1]), restoring=float(2 * lc + b), tray_g=float(mass))


@generator(folder='mechanisms', filename=lambda marbles: f'tipper_tray_{marbles}')
def tipper_tray(marbles: Annotated[int, 'marbles it takes to tip it (2 = seesaw)'] = 2) -> Shape:
    """Tray for tipper_frame, balanced to tip when the given number of marbles arrive.

    2 (the default) is the seesaw: it holds one marble and releases both when
    the next arrives. 3 makes a tipping bucket that holds two and dumps on the
    third; 4 holds three. The balance depends on MARBLE_G and PLA in config.py.
    """
    if not 2 <= marbles <= 4:
        raise ValueError('marbles must be 2, 3 or 4 (the tray is only long enough for four)')
    lc, info = tray_for(marbles)
    print(f'  tipper_tray({marbles}): cup offset {lc:.1f} mm, '
          + ', '.join(f'{k} {v:.1f}' for k, v in info.items()), flush=True)
    f, bb = tray_sdf(lc)
    return Shape(f, bb, 0.35, dict(cup_offset=float(lc), **info))
