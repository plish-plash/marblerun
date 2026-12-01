"""Baseplates and the clip that joins them (stl/base/).

Frame: the plate is centred on the origin; its top surface is at z = 3 and the
pegs stand on it.
"""
from typing import Annotated

import numpy as np

from ..config import CELL, END_GAP, PEG_H, S2
from ..registry import Shape, generator
from ..sdf import mx, rrect2, peg

PLATE_T = 3.0        # plate thickness
HOLE_R = 11.0        # weight-saving holes at interior cell corners (22 mm, also take the clip plugs)


@generator(folder='base', filename=lambda width, length: f'baseplate_{width}x{length}')
def baseplate(width: Annotated[int, 'cells along X'] = 4,
              length: Annotated[int, 'cells along Y'] = 4) -> Shape:
    """Peg board with one peg per cell."""
    if width < 1 or length < 1:
        raise ValueError('width and length must be at least 1 cell')
    t = PLATE_T
    sx, sy = width * CELL / 2 - END_GAP, length * CELL / 2 - END_GAP
    cx = (np.arange(width) - (width - 1) / 2) * CELL
    cy = (np.arange(length) - (length - 1) / 2) * CELL

    def f(X, Y, Z):
        d = mx(rrect2(X, Y, -sx, sx, -sy, sy, 3.0), -Z, Z - t)
        for hx in cx[:-1] + CELL / 2:
            for hy in cy[:-1] + CELL / 2:
                d = np.maximum(d, -(np.hypot(X - hx, Y - hy) - HOLE_R))
        for px in cx:
            for py in cy:
                d = np.minimum(d, peg(X, Y, Z, px, py, t))
        return d
    return Shape(f, (-sx, sx, -sy, sy, 0, t + PEG_H), (0.8, 0.8, 0.4))


@generator(folder='base')
def baseplate_clip() -> Shape:
    """Ties two baseplates together: plugs drop into the 22 mm holes either side of a seam."""
    def f(X, Y, Z):
        d = mx(rrect2(X, Y, -51, 51, -5, 5, 2.0), -Z, Z - 2.0)
        for px in (-CELL, CELL):
            r = np.hypot(X - px, Y)
            d = np.minimum(d, mx(r - 10.8, -Z, Z - 4.8, (r - 10.8 + (Z - 4.2)) * S2))
        return d
    return Shape(f, (-51, 51, -11, 11, 0, 4.8), 0.4)
