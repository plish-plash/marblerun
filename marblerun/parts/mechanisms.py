"""Moving parts (stl/mechanisms/): switch, paddle wheel, tipping bucket/seesaw.

Tiles use the track frame: inlet at (0, 0) heading +Y, underside at z = 0. The
loose moving pieces are modelled in their own frames, given in each docstring.
The *_assembly helpers pose a moving piece in its tile, for clearance checks.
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


def switch_assembly(psi, tails=True):
    """SDF of switch_tile with the rocker on its pin, turned by psi radians."""
    ft = switch_tile().sdf; fr = switch_rocker(tails).sdf
    nn = np.hypot(SW_SLOPE, 1.0); ny, nz = SW_SLOPE / nn, 1 / nn
    c, s = np.cos(psi), np.sin(psi)

    def f(X, Y, Z):
        qy, qz = Y - SW_PY, Z - _sw_floor(SW_PY)
        zl = qy * ny + qz * nz - 0.6
        yl = qy * nz - qz * ny
        xr, yr = X * c + yl * s, -X * s + yl * c
        return np.minimum(ft(X, Y, Z), fr(xr, yr, zl))
    return f


# --- axle -------------------------------------------------------------------
@generator(folder='mechanisms')
def axle_pin(length: Annotated[float, 'pin length, mm'] = 34.0) -> Shape:
    """Pivot pin for the paddle wheel and the tipper trays. Prints flat side down."""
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


# --- tipping bucket and seesaw ----------------------------------------------
TP_ZP, TP_YP = 40.2, 94.0          # pivot height / position in the frame
TP_REST = np.radians(5.0)          # tray angle at rest
TP_BACK, TP_FRONT = 67.2, 58.0     # tray length behind / ahead of the pivot
TP_CUPX = 19.7                     # lateral position of the counterweight cups


@generator(folder='mechanisms')
def tipper_frame() -> Shape:
    """1 x 4 cells, 5u / 1u. Carries a tipper tray on an axle_pin dropped into the two slots."""
    L = 160.0; zin0 = 5 * HU - STEP; zin1 = 38.5
    t5 = np.tan(TP_REST)
    stub_lo = TP_ZP - TP_FRONT * np.sin(TP_REST) - 8 * np.cos(TP_REST) + 4.0

    def f(X, Y, Z):
        ax = np.abs(X)
        fin = zin0 - (zin0 - zin1) * np.clip(Y, 0, 24) / 24.0
        pillar = mx(ax - HALF_W, E - Y, Y - 24, -Z, Z - fin - WALL_H)
        rail = TP_ZP - 10 * np.cos(TP_REST) - 0.25 + t5 * (TP_YP - 0.87 - Y)
        block = mx(ax - 28.0, 23.5 - Y, Y - (TP_YP - 8), -Z, Z - rail)
        walls = mx(ax - 16.1, (TP_YP - 8.5) - Y, Y - (L - E), -Z, Z - (TP_ZP + 6))
        d = mn(pillar, block, walls)
        fb = HU + 0.3 + 0.06 * (L - Y)
        slot = mx(ax - 12.1, 24 - Y, Y - 154, fb - Z)
        inch = np.maximum(prof_open(X, Z - fin - CH_R), Y - 24.5)
        outch = np.maximum(prof_open(X, Z - (HU + 0.06 * (L - Y)) - CH_R), 24 - Y)
        axs = np.minimum(np.hypot(Y - TP_YP, Z - TP_ZP) - 2.2, np.maximum(np.abs(Y - TP_YP) - 2.2, TP_ZP - Z))
        d = np.maximum(d, -mn(slot, inch, outch, axs))
        stub = mx(6.0 - ax, ax - 10.0, 156 - Y, Y - (L - E), Z - (stub_lo + 8), (stub_lo - (ax - 6.0)) - Z)
        d = np.minimum(d, stub)
        return cut_sockets(d, X, Y, Z, [0.0], [20, 60, 100, 140])
    return Shape(f, (-28, 28, 0, L, 0, zin0 + WALL_H), 0.5)


def tray_sdf(lc):
    """Tray with counterweight cups at y = -lc. Frame: pivot axis = X axis
    through the origin, +Y downstream. Returns (sdf, bbox)."""
    def f(X, Y, Z):
        ax = np.abs(X)
        inr = mx(ax - 11.1, -TP_BACK - Y, Y - TP_FRONT)
        ear = np.where(np.abs(Y) < 6, 5.0, 0.0)
        chan = mx(inr, -10 - Z, Z - ear, -mx(ax - CH_R, -8 - Z))
        rc = np.hypot(ax - TP_CUPX, Y + lc)
        cup = mx(rc - 10.2, -10 - Z, Z + 2, CH_R - ax, -mx(rc - 8.6, -8 - Z))
        hole = np.hypot(Y, Z) - 2.2
        return np.maximum(np.minimum(chan, cup), -hole)
    return f, (-30, 30, -TP_BACK, TP_FRONT, -10, 5)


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


@generator(folder='mechanisms',
           filename=lambda marbles: 'tipper_tray_2_seesaw' if marbles == 2 else f'tipper_tray_{marbles}')
def tipper_tray(marbles: Annotated[int, 'marbles it holds before tipping (2 = seesaw)'] = 3) -> Shape:
    """Tray for tipper_frame, balanced to tip when the given number of marbles arrive.

    3 holds two marbles and dumps on the third. 2 is the seesaw: it holds one
    marble and releases both when the next arrives. The balance depends on
    MARBLE_G and PLA in config.py.
    """
    if not 2 <= marbles <= 4:
        raise ValueError('marbles must be 2, 3 or 4 (the tray is only long enough for four)')
    lc, info = tray_for(marbles)
    print(f'  tipper_tray({marbles}): cup offset {lc:.1f} mm, '
          + ', '.join(f'{k} {v:.1f}' for k, v in info.items()), flush=True)
    f, bb = tray_sdf(lc)
    return Shape(f, bb, 0.35, dict(cup_offset=float(lc), **info))
