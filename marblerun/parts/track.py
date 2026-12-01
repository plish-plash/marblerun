"""Track sections (stl/track/).

Frame shared by every track part: marbles enter at (0, 0) travelling +Y. The
underside is at z = 0 and the outlet floor is 1u (8 mm) up. The inlet floor is
(1 + drop)u up, minus STEP, so it sits just below the outlet feeding it.
Sockets sit under cell centres: x = 0 and y = 20, 60, 100, ...
"""
from typing import Annotated, Literal
import warnings

import numpy as np

from ..config import CELL, HU, CH_R, HALF_W, WALL_H, WALL_H_CURVE, STEP, END_GAP, CURVE_R
from ..registry import Shape, generator, fmt
from ..sdf import mx, prof_open, socket, cut_sockets

E = END_GAP


# --- straight ---------------------------------------------------------------
def straight_tile(L, drop_u):
    """Straight track L mm long, dropping drop_u units."""
    socks = [(0.0, y) for y in np.arange(CELL / 2, L, CELL)]
    rise = drop_u * HU - STEP
    cs = 1.0 / np.hypot(1.0, rise / L)

    def f(X, Y, Z):
        floor = HU + rise * (1 - np.clip(Y, 0, L) / L)
        body = mx(np.abs(X) - HALF_W, END_GAP - Y, Y - (L - END_GAP), -Z, (Z - floor - WALL_H) * cs)
        d = np.maximum(body, -prof_open(X, Z - floor - CH_R))
        for sx, sy in socks:
            d = np.maximum(d, -socket(X, Y, Z, sx, sy))
        return d
    hi = HU + rise + WALL_H
    return Shape(f, (-HALF_W, HALF_W, 0, L, 0, hi), 0.5,
                 dict(sockets=socks, exit=(0.0, L), turn=0, drop=drop_u))


@generator(folder='track',
           filename=lambda length, drop: f'track_straight_{fmt(length * CELL)}_{fmt(drop)}u')
def track_straight(length: Annotated[int, 'length in cells (1 cell = 40 mm)'] = 2,
                   drop: Annotated[float, 'inlet height minus outlet height, in units (1u = 8 mm)'] = 1.0) -> Shape:
    """Straight track of any length and slope.

    The outlet is always 1u above the underside and the inlet is (1 + drop)u, so
    the slope is drop x 8 / (length x 40). Use a whole-unit drop to stay on the
    height grid. The file is named track_straight_<length in mm>_<drop>u.
    """
    if length < 1:
        raise ValueError('length must be at least 1 cell')
    if drop < 0:
        raise ValueError(f'drop must be at least 0u or the marble would roll uphill')
    if drop != int(drop):
        warnings.warn('a fractional drop puts the next part off the height grid')
    return straight_tile(length * CELL, drop)


# --- curve ------------------------------------------------------------------
@generator(folder='track', filename=lambda direction: f'track_curve_{direction}')
def track_curve(direction: Annotated[Literal['right', 'left'], 'turn direction'] = 'right') -> Shape:
    """90 degree turn, 60 mm radius, 2 x 2 cells, drop 1u.

    Right turn: inlet (0, 0) heading +Y, about centre (60, 0), outlet (60, 60)
    heading +X. The left turn is the mirror image in X.
    """
    left = direction == 'left'
    R = CURVE_R
    rise = HU - STEP
    sg = -1.0 if left else 1.0
    socks = [(0.0, CELL / 2), (sg * CELL, R)]

    def f(X, Y, Z):
        Xm = sg * X
        rho = np.hypot(R - Xm, Y)
        a = np.clip(np.arctan2(Y, R - Xm), 0, np.pi / 2)
        floor = HU + rise * (1 - a / (np.pi / 2))
        u = R - rho
        body = mx(np.abs(u) - HALF_W, END_GAP - Y, Xm - (R - END_GAP), -Z, Z - floor - WALL_H_CURVE)
        d = np.maximum(body, -prof_open(u, Z - floor - CH_R))
        for sx, sy in socks:
            d = np.maximum(d, -socket(X, Y, Z, sx, sy))
        return d
    bb = (-HALF_W, R, 0, R + HALF_W, 0, HU + rise + WALL_H_CURVE)
    if left:
        bb = (-R, HALF_W, 0, R + HALF_W, 0, bb[5])
    return Shape(f, bb, 0.5, dict(sockets=socks, exit=(sg * R, R), turn=(90 if left else -90), drop=1))


# --- straights with shaped floors -------------------------------------------
def shaped_tile(L, drop_u, floor_fn, wall=WALL_H, linear_top=False, extra=None, top_extra=0.0):
    """Straight tile whose floor height is floor_fn(y, linear_floor).

    extra:      optional SDF unioned onto the body (towers, brackets, ...).
    linear_top: keep the wall top on the plain slope instead of following the floor.
    top_extra:  extra bounding-box height for floors that rise above the plain slope.
    Returns (sdf, bbox) so callers can add to it before wrapping it in a Shape.
    """
    rise = drop_u * HU - STEP
    ys = np.arange(CELL / 2, L, CELL)

    def f(X, Y, Z):
        yc = np.clip(Y, 0, L)
        lin = HU + rise * (1 - yc / L)
        floor = floor_fn(yc, lin)
        top = (lin if linear_top else floor) + wall
        body = mx(np.abs(X) - HALF_W, E - Y, Y - (L - E), -Z, Z - top)
        if extra is not None:
            body = np.minimum(body, extra(X, Y, Z))
        d = np.maximum(body, -prof_open(X, Z - floor - CH_R))
        return cut_sockets(d, X, Y, Z, [0.0], ys)
    return f, (-HALF_W, HALF_W, 0, L, 0, HU + rise + wall + top_extra)


@generator(folder='track')
def track_wave() -> Shape:
    """1 x 4 cells, 3u / 1u. Two dips that speed marbles up and slow them down."""
    f, bb = shaped_tile(160, 2, lambda y, lin: lin - 2.0 * (1 - np.cos(2 * np.pi * y / 80.0)))
    return Shape(f, bb, 0.5)


@generator(folder='track')
def track_stairs() -> Shape:
    """1 x 2 cells, 3u / 1u. Six clicking steps."""
    n, riser_h = 6, 2.0
    L = 80.0; rise = 2 * HU - STEP
    tread = (rise - riser_h * (n - 1)) / L

    def fl(y, lin):
        k = np.clip(np.floor(y / (L / n)), 0, n - 1)
        return HU + rise - tread * y - riser_h * k
    f, bb = shaped_tile(L, 2, fl, wall=12.5, linear_top=True, top_extra=2.0)
    return Shape(f, bb, 0.5)


# --- merge ------------------------------------------------------------------
@generator(folder='track', filename=lambda side: f'track_merge_{side}')
def track_merge(side: Annotated[Literal['left', 'right'], 'side the second inlet joins from'] = 'left') -> Shape:
    """2 x 3 cells, 3u / 1u. Joins two lines into one.

    The main line runs straight from (0, 0) to (0, 120). The side inlet starts at
    (-60, 20) heading +X (mirrored for 'right'), also at 3u, and curves in.
    """
    right = side == 'right'
    sg = -1.0 if right else 1.0
    R = 60.0; L = 120.0; rise = 2 * HU - STEP

    def f(X, Y, Z):
        x = sg * X
        fm = HU + rise * (1 - np.clip(Y, 0, L) / L)
        fj = HU + rise * (1 - 80.0 / L)
        a = np.clip(np.arctan2(x + 60, 80 - Y), 0, np.pi / 2)
        fa = HU + rise - (rise + HU - fj) * a / (np.pi / 2)
        u = np.hypot(x + 60, 80 - Y) - R
        main = mx(np.abs(x) - HALF_W, E - Y, Y - (L - E), -Z, Z - fm - WALL_H)
        arc = mx(np.abs(u) - HALF_W, (-60 + E) - x, Y - 80.0, -Z, Z - fa - WALL_H)
        carve = np.minimum(prof_open(x, Z - fm - CH_R), np.maximum(prof_open(u, Z - fa - CH_R), Y - 80.0))
        d = np.maximum(np.minimum(main, arc), -carve)
        return cut_sockets(d, X, Y, Z, [0.0, -sg * CELL], [20, 60, 100])
    bb = (-60, HALF_W, 0, L, 0, HU + rise + WALL_H)
    if right:
        bb = (-HALF_W, 60, 0, L, 0, bb[5])
    return Shape(f, bb, 0.5)
