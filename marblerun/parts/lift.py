"""Motorised screw lift (stl/lift/).

World frame of the lift: the marble column is at (0, 0) (a cell centre) and the
screw axis is at (AX, 0). Marbles arrive from -Y heading +Y and leave at the
top heading +Y. z = 0 is the top surface of the baseplate. The tower and base
are modelled in this frame; the screw has its own frame (see lift_screw).
"""
from typing import Annotated

import numpy as np

from ..config import CELL, HU, CH_R, HALF_W, WALL_H, STEP, END_GAP, PEG_H, S2
from ..registry import Shape, generator, fmt
from ..sdf import mx, mn, box, rrect2, peg, socket, prof_open, prof_gable

# --- lift geometry ----------------------------------------------------------
AX = -16.5           # screw axis x
SCREW_R = 16.0       # screw outer radius
HELIX_R = 16.5       # radius of the marble centre path
GROOVE_R = 9.0       # groove / channel radius (marble 8 + 1 clearance)
PITCH = 30.0         # screw pitch
CONE_A = np.radians(40.0)   # teardrop roof half angle (support-free groove)
BORE_R = 16.5        # tower bore
TUBE_R = 18.6        # tower outer radius
BULGE_R = 11.5       # outer radius around the marble column
Z_SEAT = 30.0        # floor where the marble is picked up = bottom of the screw
IN_U = 4             # inlet height in units  (32 mm)
OUT_U = 20           # outlet height in units (160 mm). Sets the screw and tower length.
Z_IN = IN_U * HU - STEP          # inlet floor at y = -20
Z_OUT = OUT_U * HU               # outlet floor at y = +20
Z_LIP = Z_OUT + 2.0              # outlet floor at y = 0
SCREW_LEN = Z_OUT + 26.0 - Z_SEAT
Z_TOP = Z_SEAT + SCREW_LEN + 2.0

# --- N20 gearmotor ----------------------------------------------------------
MOT_W, MOT_T, MOT_FLOOR = 12.3, 10.3, 3.6           # pocket width, thickness, floor height
SHAFT_R, SHAFT_FLAT, SHAFT_DEPTH = 1.65, 1.15, 11.0  # D-shaft radius, flat offset, bore depth

# Cells under the lift (sockets on lift_base, pegs and sockets on lift risers)
LIFT_CELLS = [(-CELL, -CELL), (-CELL, 0.0), (-CELL, CELL), (0.0, 0.0)]


def _dA(X, Y): return np.hypot(X - AX, Y)
def _dO(X, Y): return np.hypot(X, Y)
def _sdT(X, Y): return np.minimum(_dA(X, Y) - TUBE_R, _dO(X, Y) - BULGE_R)


def _footprint(X, Y):
    """2D outline shared by lift_base and the lift risers: a 1 x 3 column plus one cell."""
    e = CELL / 2 - END_GAP
    return np.minimum(rrect2(X, Y, -CELL - e, -CELL / 2 + 1, -CELL - e, CELL + e, 3.0),
                      rrect2(X, Y, -CELL / 2 - 1, e, -e, e, 3.0))


@generator(folder='lift')
def lift_base() -> Shape:
    """Motor mount and marble inlet. The inlet is at 4u (32 mm)."""
    e = CELL / 2 - END_GAP
    top_entry = Z_IN + WALL_H
    socks = LIFT_CELLS
    gx, gy = -62.0 - AX, -45.5       # wire groove direction (from the axis)
    gl = np.hypot(gx, gy)

    def f(X, Y, Z):
        sdT = _sdT(X, Y)
        plate = mx(_footprint(X, Y), -Z, Z - HU)
        ped = mx(sdT - 2.2, np.abs(Y) - e, -Z, Z - Z_SEAT)
        collar = mx(sdT - 2.2, 0.2 - sdT, np.abs(Y) - e, Z_SEAT - 1 - Z, Z - (Z_SEAT + 8))
        entry = box(X, Y, Z, -HALF_W, HALF_W, -e, 0.0, 0.0, top_entry)
        entry = np.maximum(entry, -np.maximum(sdT - 0.2, Z_SEAT - Z))
        d = mn(plate, ped, collar, entry)
        # inlet channel
        fin = Z_SEAT + (Z_IN - Z_SEAT) * np.clip(-Y, 0, CELL / 2) / (CELL / 2)
        d = np.maximum(d, -np.maximum(prof_open(X, Z - fin - CH_R), Y - 5.0))
        # motor pocket (open top), terminal hole, wire groove on the underside
        pocket = mx(np.abs(X - AX) - MOT_W / 2, np.abs(Y) - MOT_T / 2, MOT_FLOOR - Z)
        hole = np.maximum(_dA(X, Y) - 5.2, Z - MOT_FLOOR - 0.5)
        tt = np.clip(((X - AX) * gx + Y * gy) / gl ** 2, 0, 1)
        groove = np.maximum(np.hypot(X - AX - tt * gx, Y - tt * gy) - 2.5, Z - MOT_FLOOR)
        d = np.maximum(d, -mn(pocket, hole, groove))
        for sx, sy in socks:
            d = np.maximum(d, -socket(X, Y, Z, sx, sy))
        return d
    return Shape(f, (-CELL - e, e, -CELL - e, CELL + e, 0, top_entry), 0.5, dict(sockets=socks))


@generator(folder='lift')
def lift_tower() -> Shape:
    """Tube with the marble channel and the outlet spout. The outlet is at OUT_U (20u, 160 mm)."""
    e = CELL / 2 - END_GAP
    zc_win = lambda Y: Z_LIP - (Z_LIP - Z_OUT) * np.clip(Y, 0, e) / e + CH_R   # window centre height
    z_ch_top = Z_LIP + CH_R
    spout_top = Z_LIP + WALL_H

    def f(X, Y, Z):
        tube = mx(_sdT(X, Y), Z_SEAT - Z, Z - Z_TOP)
        spout = mx(np.abs(X) - HALF_W, -Y, Y - e, Z - spout_top, ((Z_OUT - 3.0) - (e - Y) - Z) * S2)
        d = np.minimum(tube, spout)
        bore = _dA(X, Y) - BORE_R
        rho = _dO(X, Y)
        chan = np.maximum(rho - GROOVE_R, (rho - GROOVE_R + (Z - z_ch_top)) * S2)
        arch = np.maximum(prof_gable(X, Z - (Z_SEAT + CH_R), round_bottom=False), Y)
        win = np.maximum(prof_gable(X, Z - zc_win(Y)), -Y)
        return np.maximum(d, -mn(bore, chan, arch, win))
    return Shape(f, (AX - TUBE_R, HALF_W, -TUBE_R, e, Z_SEAT, Z_TOP), 0.5)


def _teardrop(h, v):
    sa, ca = np.sin(CONE_A), np.cos(CONE_A)
    t = -h * sa + v * ca
    return np.where(t < 0, np.hypot(h, v) - GROOVE_R,
                    np.where(t < GROOVE_R * ca / sa, h * ca + v * sa - GROOVE_R,
                             np.hypot(h, v - GROOVE_R / sa)))


def screw_sdf(phase=0.0):
    """Screw SDF turned by phase radians (lift_screw is phase 0; sim.py turns it)."""
    deltas = np.linspace(-0.52, 0.52, 27)
    c0 = GROOVE_R        # at phase 0 the groove floor touches z = 0 at theta = 0

    def f(X, Y, Z):
        r = np.hypot(X, Y)
        th = np.arctan2(Y, X) - phase
        g = None
        for dl in deltas:
            h = np.sqrt(np.maximum(r * r + HELIX_R ** 2 - 2 * r * HELIX_R * np.cos(dl), 0))
            v = Z - (c0 - PITCH * (th + dl) / (2 * np.pi))
            v = (v + 12.5) % PITCH - 12.5
            td = _teardrop(h, v)
            g = td if g is None else np.minimum(g, td)
        d = mx(r - SCREW_R, -Z, Z - SCREW_LEN, -g)
        # D-bore for the 3 mm N20 shaft (rotates with the screw)
        c, s = np.cos(phase), np.sin(phase)
        xr = X * c + Y * s
        dbore = mx(np.minimum(r - SHAFT_R, (r - SHAFT_R - (0.6 - Z)) * S2 + np.where(Z > 0.6, 1e3, 0)),
                   xr - SHAFT_FLAT, Z - SHAFT_DEPTH)
        return np.maximum(d, -dbore)
    return f


@generator(folder='lift')
def lift_screw() -> Shape:
    """The auger. Frame: axis = Z, bottom at z = 0. It is a left-hand helix: turn
    it counter-clockwise, seen from above, to lift. Print it upright."""
    return Shape(screw_sdf(0.0), (-SCREW_R, SCREW_R, -SCREW_R, SCREW_R, 0, SCREW_LEN), 0.4)


@generator(folder='lift', filename=lambda height: f'lift_riser_{fmt(height)}u')
def lift_riser(height: Annotated[float, 'height in units (1u = 8 mm), excluding the pegs'] = 1.0) -> Shape:
    """Same footprint and pegs as lift_base. Stack under the lift to raise the inlet and outlet together."""
    if height <= 0:
        raise ValueError('height must be positive')
    h = height * HU; e = CELL / 2 - END_GAP

    def f(X, Y, Z):
        d = mx(_footprint(X, Y), -Z, Z - h)
        for px, py in LIFT_CELLS:
            d = np.minimum(d, peg(X, Y, Z, px, py, h))
        for px, py in LIFT_CELLS:
            d = np.maximum(d, -socket(X, Y, Z, px, py))
        return d
    return Shape(f, (-CELL - e, e, -CELL - e, CELL + e, 0, h + PEG_H), (0.6, 0.6, 0.5), dict(sockets=LIFT_CELLS))
