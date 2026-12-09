"""Large effect pieces (stl/features/). Same frame as track: inlet at (0, 0)
heading +Y, underside at z = 0, outlet floor 1u up.
"""
import numpy as np

from ..config import CELL, HU, CH_R, HALF_W, WALL_H, STEP, END_GAP, S2
from ..registry import Shape, generator
from ..sdf import mx, mn, box, prof_open, prof_gable, cut_sockets

E = END_GAP


@generator(folder='features')
def helix() -> Shape:
    """3 x 3 cells, 7u / 1u. A full 360 degree loop.

    Inlet (0, 0) runs straight, then loops right-handed about (40, 60) and leaves
    under the inlet line at (0, 120), so the outlet is in line with the inlet.
    """
    R = 40.0; L = 120.0; rise = 6 * HU - STEP
    Lt = 60 + 2 * np.pi * R + 60
    fl = lambda s: HU + rise * (1 - s / Lt)

    def f(X, Y, Z):
        yc = np.clip(Y, 0, L)
        f1 = fl(np.minimum(yc, 60)); f2 = fl(60 + 2 * np.pi * R + np.maximum(yc, 60) - 60)
        a = np.mod(np.arctan2(Y - 60, 40 - X), 2 * np.pi)
        fc = fl(60 + R * a)
        u = np.hypot(X - 40, Y - 60) - R
        b1 = mx(np.abs(X) - HALF_W, E - Y, Y - 60, -Z, Z - f1 - WALL_H)
        b2 = mx(np.abs(X) - HALF_W, 60 - Y, Y - (L - E), -Z, Z - f2 - WALL_H)
        bc = mx(np.abs(u) - HALF_W, -Z, Z - fc - WALL_H)
        c1 = np.maximum(prof_gable(X, Z - f1 - CH_R, 4.0), Y - 60)
        c2 = np.maximum(prof_gable(X, Z - f2 - CH_R, 4.0), 60 - Y)
        cc = prof_gable(u, Z - fc - CH_R, 4.0)
        d = np.maximum(mn(b1, b2, bc), -mn(c1, c2, cc))
        return cut_sockets(d, X, Y, Z, [0, 40, 80], [20, 60, 100])
    return Shape(f, (-HALF_W, 40 + R + HALF_W, 0, L, 0, HU + rise + WALL_H), 0.6)


# underside height of each vortex_funnel cell, in u: rows run y = 20, 60, 100,
# columns x = 0, 40, 80. Only the tunnel column reaches the table.
VF_LEVELS = np.array([[5, 5, 5],
                      [5, 0, 5],
                      [5, 0, 5]])


@generator(folder='features')
def vortex_funnel() -> Shape:
    """3 x 3 cells, 8u / 1u. Marbles spiral round a bowl and drop through the middle.

    The inlet at (0, 0) runs tangent into a bowl centred on (40, 60). Marbles
    leave through the throat and a tunnel to (40, 120).

    The underside is stepped to save plastic (see VF_LEVELS): only the tunnel
    column reaches the table, and the other cells sit 5u up with their own
    sockets. It needs supports to print.
    """
    cx, cy = 40.0, 60.0
    RT, RB, ZR, K = 11.5, 52.0, 61.0, 325.0     # throat radius, bowl radius, rim height, bowl curvature
    zin0 = 8 * HU - STEP
    zb40 = ZR - K * (1 / 40.0 - 1 / RB)

    def f(X, Y, Z):
        r = np.hypot(X - cx, Y - cy)
        ft = HU + 0.12 * (120 - np.clip(Y, 48, 120))
        zin = zin0 - (zin0 - zb40) * np.clip(Y, 0, 60) / 60.0
        cyl = mx(r - (RB + 3.5), -Z, Z - (ZR + 12))
        inl = mx(np.abs(X) - HALF_W, E - Y, Y - 60, -Z, Z - zin - WALL_H)
        out = mx(np.abs(X - cx) - HALF_W, 60 - Y, Y - (120 - E), -Z, Z - ft - WALL_H)
        rr = np.maximum(r, RT)
        zb = ZR - K * (1 / rr - 1 / RB)
        sl = K / rr ** 2
        bowl = mx(r - RB, RT - r, (zb - Z) / np.sqrt(1 + sl * sl))
        # throat: a shaft whose floor is the tunnel's round trough, carried back to
        # the far wall and rising toward it, so a marble always rolls into the tunnel
        ftt = np.where(Y < cy, ft + 0.13 * (cy - Y), ft)
        ax = np.abs(X - cx); a0 = CH_R * S2
        trough = np.where(ax < a0, CH_R - np.sqrt(np.maximum(CH_R ** 2 - ax ** 2, 0)), CH_R - a0 + (ax - a0))
        shaft = np.maximum(r - RT, (ftt + trough - Z) * S2)
        chan = np.maximum(prof_open(X, Z - zin - CH_R), Y - 62)
        tun = np.maximum(prof_gable(X - cx, Z - ft - CH_R, 3.0), cy - Y)
        d = np.maximum(mn(cyl, inl, out), -mn(bowl, shaft, chan, tun))
        # stepped underside: each cell sits at its own grid height, hollowing out the bowl
        i = np.clip(np.round(X / CELL), 0, 2).astype(int)
        j = np.clip(np.floor(Y / CELL), 0, 2).astype(int)
        d = np.maximum(d, VF_LEVELS[j, i] * HU - Z)
        return cut_sockets(d, X, Y, Z, [0, 40, 80], [20, 60, 100],
                           z0=lambda sx, sy: VF_LEVELS[int(sy // CELL), int(sx // CELL)] * HU)
    return Shape(f, (cx - RB - 3.5, cx + RB + 3.5, 0, 120, 0, zin0 + WALL_H), 0.6)


# stairs: a 3 x 3 block where every cell is one stair, a square pocket with a nearly flat
# floor. The marble visits the cells in the order of ST_PATH (col, row), dropping
# ST_RISER into each one across the full width of the shared edge. Interior walls stand
# on every other cell edge, so it has to take the cells in turn.
ST_PATH = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (1, 1), (0, 1), (0, 2)]
ST_IN = 5             # inlet height, u
ST_TILT = 0.04        # each floor falls this much toward the next cell, so a stopped marble rolls on
ST_FUNNEL = 0.08      # the last cell's floor also falls toward the outlet line from both sides
ST_WALL = 3.0         # wall thickness, inside and out
ST_WALL_H = 12.0      # wall height above the cell's floor
ST_RISER = (ST_IN * HU - STEP - HU - ST_TILT * CELL * (len(ST_PATH) - 0.5)) / (len(ST_PATH) - 1)


def stairs_cells():
    """(centre, exit direction, floor height at the centre) for each stair, in order.

    The floor falls ST_TILT along the exit direction. Each centre is one riser plus one
    cell of tilt below the last, so every drop is at least ST_RISER."""
    out, z = [], ST_IN * HU - STEP
    for k, (i, j) in enumerate(ST_PATH):
        c = np.array([i * CELL, j * CELL + CELL / 2])
        nxt = np.array(ST_PATH[k + 1]) if k + 1 < len(ST_PATH) else np.array([i, j + 1])
        out.append((c, (nxt - (i, j)).astype(float), z))
        z -= ST_RISER + ST_TILT * CELL
    return out


@generator(folder='features')
def stairs() -> Shape:
    """3 x 3 cells, 5u / 1u. A block of nine flat stairs, one per cell, with walls between.

    The inlet at (0, 0) and the outlet at (0, 120) are in line, on the left column. The
    marble crosses the bottom row, climbs the right column, comes back along the top row,
    spirals into the centre cell and leaves through the left column, dropping a few
    millimetres at each cell edge.
    """
    cells = stairs_cells()
    hw = CELL / 2

    def f(X, Y, Z):
        body, carve = [], []
        for k, (c, e, z) in enumerate(cells):
            dx, dy = X - c[0], Y - c[1]
            fl = z - ST_TILT * (dx * e[0] + dy * e[1])
            if k == len(cells) - 1:
                fl = fl + ST_FUNNEL * np.abs(dx)
            # cell boxes overlap their neighbours by 1 mm (inside a wall, or under the higher
            # floor at an open edge) so the block is one solid; the end gap is cut once, outside
            body.append(mx(np.abs(dx) - (hw + 1), np.abs(dy) - (hw + 1), -Z, Z - z - ST_WALL_H))
            # pocket: half a wall in from shared edges, a whole wall from outer ones, and
            # carried across the edge 1 mm into the next pocket (meeting it exactly would leave a
            # zero-thickness sheet across the opening, which meshes as a wall)
            lo = [-hw + (ST_WALL if c[0] - hw < -hw + 1 else ST_WALL / 2),
                  -hw + (ST_WALL if c[1] - hw < 1 else ST_WALL / 2)]
            hi = [hw - (ST_WALL if c[0] + hw > 2 * CELL + hw - 1 else ST_WALL / 2),
                  hw - (ST_WALL if c[1] + hw > 3 * CELL - 1 else ST_WALL / 2)]
            if k < len(cells) - 1:
                for a in (0, 1):
                    if e[a] > 0: hi[a] = hw + ST_WALL / 2 + 1
                    if e[a] < 0: lo[a] = -hw - ST_WALL / 2 - 1
            carve.append(mx(lo[0] - dx, dx - hi[0], lo[1] - dy, dy - hi[1], fl - Z))
        zin, zout = cells[0][2], HU
        inlet = mx(prof_open(X, Z - zin - CH_R), Y - ST_WALL - 1)
        outlet = mx(prof_open(X, Z - zout - CH_R), 3 * CELL - ST_WALL - 1 - Y)
        block = mx(-hw + E - X, X - (2 * CELL + hw - E), E - Y, Y - (3 * CELL - E))
        d = np.maximum(np.maximum(mn(*body), block), -mn(*carve, inlet, outlet))
        return cut_sockets(d, X, Y, Z, [0, 40, 80], [20, 60, 100])
    return Shape(f, (-hw, 2 * CELL + hw, 0, 3 * CELL, 0, ST_IN * HU + ST_WALL_H), 0.5)


HP_FALL = 0.14        # hopper tray slope toward the exit (+Y); none sideways
HP_THROAT_Y = 76.5    # where the diagonal wall's ledge closes the exit lane
HP_LEDGE = 8.0        # width of the ledge (half a marble) between the diagonal wall and the lane
# hopper_gate: a square pin dropped into a hole in the exit lane floor, just past the
# ledge that closes the lane, so no marble can get round it
HG_Y = 76.0           # hole centre (x = 0)
HG_A = 2.0            # half side of the gate's square pin
HG_CLR = 0.25         # clearance per side in the hole
HG_Z0 = 2.5           # hole bottom; the gate rests on it
HG_TOP = 48.0         # top of the gate handle, 8 mm above the hopper rim
HG_HW, HG_HZ = 8.0, 28.0   # handle half width and the height where it starts (above a queued marble)
HG_T = 2 * HG_A       # gate thickness (it prints flat)


@generator(folder='features')
def hopper() -> Shape:
    """3 x 2 cells. Holds about a dozen marbles and releases them single file.

    Pour marbles in, or feed a track into the notch at (80, 0), which is 4u high.
    They leave at (0, 80), 1u high.
    """
    n = np.array([36.5, 87.0]); n /= np.linalg.norm(n)

    def f(X, Y, Z):
        body = box(X, Y, Z, -CELL / 2 + E, 2.5 * CELL - E, E, 80 - E, 0, 40.0)
        # The diagonal wall stops HP_LEDGE short of the lane; a straight ledge across the
        # flow (y = HP_THROAT_Y) joins it to the lane's right wall. A marble coming down
        # the diagonal ends up in the corner and has to roll sideways to join the lane.
        # A marble going straight down the lane pushes it along the ledge, out of the
        # way, rather than pinning it against the diagonal wall (which jammed pairs of
        # marbles at the exit). The floor tilts only toward the exit, so nothing pushes
        # the corner marble sideways into the lane ahead of the lane marble.
        diag = (X - CH_R - HP_LEDGE) * n[0] + (Y - HP_THROAT_Y) * n[1]
        tray2 = mx(-CH_R - X, X - 96.5, 3.5 - Y, diag, Y - HP_THROAT_Y)
        tray2 = np.minimum(tray2, mx(np.abs(X) - CH_R, Y - 81, 3.5 - Y))
        pz = HU + HP_FALL * (80 - Y)
        tray = np.maximum(tray2, pz - Z)
        groove = np.maximum(prof_open(X, Z - (HU + HP_FALL * (80 - Y)) - CH_R), 40 - Y)
        notch = np.maximum(prof_open(X - 80, Z - (4 * HU - STEP) - CH_R), Y - 6)
        hole = mx(np.abs(X) - HG_A - HG_CLR, np.abs(Y - HG_Y) - HG_A - HG_CLR, HG_Z0 - Z)
        d = np.maximum(body, -mn(tray, groove, notch, hole))
        return cut_sockets(d, X, Y, Z, [0, 40, 80], [20, 60])
    return Shape(f, (-CELL / 2, 2.5 * CELL, 0, 80, 0, 40.0), 0.6)


@generator(folder='features')
def hopper_gate() -> Shape:
    """Plug for the hopper's exit lane, so the hopper can hold marbles while you build.

    Drop its pin into the square hole in the lane floor near the outlet; pull it out
    to release the marbles. It prints flat: the pin runs along +Y from its tip at
    y = 0, and the handle widens 45 degrees from the pin and stands 8 mm above the rim.
    """
    L = HG_TOP - HG_Z0; y0 = HG_HZ - HG_Z0

    def f(X, Y, Z):
        hw = np.clip(HG_A + (Y - y0), HG_A, HG_HW)       # half width: pin, then a 45 degree flare
        prof = mx(np.abs(X) - hw, -Y, Y - L,
                  (np.abs(X) - Y - HG_A + 0.8) * S2,        # chamfered tip, for an easy start in the hole
                  np.hypot(np.maximum(np.abs(X) - HG_HW + 3, 0), np.maximum(Y - L + 3, 0)) - 3)   # rounded top
        return mx(prof, -Z, Z - HG_T)
    return Shape(f, (-HG_HW, HG_HW, 0, L, 0, HG_T), 0.2)
