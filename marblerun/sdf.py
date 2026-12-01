"""Signed-distance building blocks.

Every part is a function f(X, Y, Z) -> distance that is negative inside the
solid and positive outside. X, Y, Z are broadcastable numpy arrays.

Combining shapes:
    union        mn(a, b)  = min(a, b)
    intersection mx(a, b)  = max(a, b)
    subtraction  mx(a, -b) = a minus b
"""
import numpy as np

from .config import CH_R, PEG_R, PEG_H, SOCK_R, SOCK_D, S2


def mx(*a):
    """Intersection of any number of distance fields."""
    return np.maximum.reduce(np.broadcast_arrays(*a))


def mn(*a):
    """Union of any number of distance fields."""
    return np.minimum.reduce(np.broadcast_arrays(*a))


def box(X, Y, Z, x0, x1, y0, y1, z0, z1):
    """Axis-aligned box."""
    return mx(x0 - X, X - x1, y0 - Y, Y - y1, z0 - Z, Z - z1)


def rrect2(X, Y, x0, x1, y0, y1, r):
    """2D rectangle with corner radius r (extrude it by intersecting with z limits)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    qx = np.abs(X - cx) - (x1 - x0) / 2 + r
    qy = np.abs(Y - cy) - (y1 - y0) / 2 + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def capsule2(X, Y, ax, ay, bx, by, r):
    """2D stadium (line segment a-b thickened by r)."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - ax - t * dx, Y - ay - t * dy) - r


# --- grid connectors ----------------------------------------------------------
def peg(X, Y, Z, cx, cy, z0):
    """Locating peg standing on the surface z0, centred at (cx, cy), with a chamfered tip."""
    rho = np.hypot(X - cx, Y - cy)
    zt = z0 + PEG_H
    return mx(rho - PEG_R, z0 - 1 - Z, Z - zt, (rho - PEG_R + (Z - (zt - 0.8))) * S2)


def socket(X, Y, Z, cx, cy, z0=0.0):
    """Socket cavity opening downward at z0, with a lead-in chamfer. Subtract it.

    The cavity stops 1 mm below z0, so a socket in a raised underside does not
    cut into anything underneath it (the lead-in cone would otherwise widen
    without limit below its opening)."""
    rho = np.hypot(X - cx, Y - cy)
    zz = Z - z0
    cyl = np.maximum(rho - SOCK_R, zz - SOCK_D)
    cone = np.maximum((rho - SOCK_R - (0.6 - zz)) * S2, zz - 0.6)
    return np.maximum(np.minimum(cyl, cone), -1.0 - zz)


def cut_sockets(d, X, Y, Z, xs, ys, z0=0.0):
    """Subtract a socket at every (x, y) combination of xs and ys.

    z0 is the height of the underside the sockets open from: a number, or a
    function z0(x, y) for a part whose underside is stepped."""
    for sx in xs:
        for sy in ys:
            d = np.maximum(d, -socket(X, Y, Z, sx, sy, z0(sx, sy) if callable(z0) else z0))
    return d


# --- channel profiles ---------------------------------------------------------
# x = lateral offset from the channel centreline, v = height above the
# centre of the channel's round bottom.
def prof_open(x, v):
    """Round-bottom channel, open top."""
    return np.where(v < 0, np.hypot(x, v) - CH_R, np.abs(x) - CH_R)


def prof_gable(x, v, straight=6.0, round_bottom=True):
    """Closed channel (tunnel) with a 45 degree pointed roof, printable without supports."""
    low = np.hypot(x, v) - CH_R if round_bottom else np.abs(x) - CH_R
    return np.where(v < 0, low,
                    np.where(v < straight, np.abs(x) - CH_R,
                             (np.abs(x) + v - straight - CH_R) * S2))
