"""Stackable risers of any footprint and height (stl/risers/).

A riser covers a rectangle of grid cells. It has a socket under every cell and
a peg on top of every cell, so it stacks on baseplates and other risers, and
anything with sockets sits on it. Adjacent cells are joined into one solid
block, which is stiffer than separate columns and ties neighbouring baseplates
together.

Frame: the footprint is centred on the origin, underside at z = 0.

Lift risers are in lift.py because they copy the lift's footprint.
"""
from typing import Annotated

import numpy as np

from ..config import CELL, HU, PEG_H, RISER_W
from ..registry import Shape, generator, fmt
from ..sdf import mx, rrect2, peg, socket


def _riser_name(width, length, height):
    if width == 1 and length == 1:
        return f'riser_{fmt(height)}u'
    return f'riser_{width}x{length}_{fmt(height)}u'


@generator(folder='risers', filename=_riser_name)
def riser(width: Annotated[int, 'cells along X'] = 1,
          length: Annotated[int, 'cells along Y'] = 1,
          height: Annotated[float, 'height in units (1u = 8 mm), excluding the pegs'] = 1.0) -> Shape:
    """Support block, any number of cells wide and long, any height.

    Use whole-unit heights to stay on the height grid. Fractional heights work
    but leave whatever sits on top off the grid.
    """
    if width < 1 or length < 1:
        raise ValueError('width and length must be at least 1 cell')
    if height <= 0:
        raise ValueError('height must be positive')
    h = height * HU
    hx = (width - 1) * CELL / 2 + RISER_W / 2
    hy = (length - 1) * CELL / 2 + RISER_W / 2
    xs = (np.arange(width) - (width - 1) / 2) * CELL
    ys = (np.arange(length) - (length - 1) / 2) * CELL
    cells = [(float(x), float(y)) for x in xs for y in ys]   # python floats keep the grid float32

    def f(X, Y, Z):
        d = mx(rrect2(X, Y, -hx, hx, -hy, hy, 3.0), -Z, Z - h)
        for cx, cy in cells:
            d = np.minimum(d, peg(X, Y, Z, cx, cy, h))
        for cx, cy in cells:
            d = np.maximum(d, -socket(X, Y, Z, cx, cy))
        return d
    return Shape(f, (-hx, hx, -hy, hy, 0, h + PEG_H), 0.5, dict(sockets=cells))
