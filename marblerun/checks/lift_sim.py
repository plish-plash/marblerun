"""Lift checks.

1. lift_base and lift_tower don't overlap.
2. Quasi-static simulation: a 16 mm ball is dropped at the inlet and follows
   gravity (no friction, no momentum) through the real part geometry while the
   screw turns in 15 degree steps. Confirms that it is picked up, carried and
   delivered to a track at the outlet.
"""
import numpy as np
from scipy import ndimage as ndi

from . import Result, check
from ..parts import lift as L
from ..parts.track import straight_tile


@check('lift', 'lift')
def interference(verbose=False):
    ax = [np.arange(a, b, 0.4, dtype=np.float32) for a, b in ((-40, 22), (-22, 22), (28, 45))]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    ov = (L.lift_base().sdf(X, Y, Z) < -0.05) & (L.lift_tower().sdf(X, Y, Z) < -0.05)
    n = int(np.broadcast_to(ov, tuple(len(a) for a in ax)).sum())
    return [Result('base and tower do not overlap', n == 0, f'{n} overlapping voxels')]


@check('lift', 'lift')
def simulate(verbose=False, thr=7.9, h=0.5):
    """The screw carries a ball from the inlet to the outlet track. thr: ball radius minus a little slack, mm."""
    ax = [np.arange(a, b + h, h, dtype=np.float32) for a, b in ((-14, 14), (-45, 45), (26, 192))]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    shape = tuple(len(a) for a in ax)
    full = lambda d: np.broadcast_to(d, shape)

    fb = L.lift_base().sdf; ft = L.lift_tower().sdf
    tin = straight_tile(40, 1).sdf; tout = straight_tile(80, 1).sdf      # feed and exit tracks
    static = np.minimum.reduce([full(fb(X, Y, Z)), full(ft(X, Y, Z)),
                                full(tin(X, Y + 60, Z - 24)), full(tout(X, Y - 20, Z - (L.Z_OUT - 16)))]) < 0
    static = static | full(Y < -44.5)       # back stop behind the feed tile
    # the screw SDF is only needed inside its cylinder
    si = slice(0, int((L.AX + L.SCREW_R + 14) / h) + 2)
    Xs, Ys, Zs = X[si] - L.AX, Y, Z - L.Z_SEAT

    def idx(p): return tuple(int(round((p[i] - ax[i][0]) / h)) for i in range(3))
    def pos(i): return tuple(float(ax[k][i[k]]) for k in range(3))

    def settle(F, i):
        """let the ball fall to the lowest reachable point"""
        st = np.ones((3, 3, 3), bool)
        for _ in range(400):
            lo = [max(0, i[0] - 30), max(0, i[1] - 30), max(0, i[2] - 30)]
            hi = [min(shape[0], i[0] + 31), min(shape[1], i[1] + 31), i[2] + 1]
            sub = F[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            lab, _ = ndi.label(sub, st)
            l = lab[i[0] - lo[0], i[1] - lo[1], i[2] - lo[2]]
            c = np.argwhere(lab == l)
            zmin = c[:, 2].min()
            if zmin + lo[2] >= i[2]:
                return i
            c = c[c[:, 2] == zmin]
            d = ((c[:, 0] + lo[0] - i[0]) ** 2 + (c[:, 1] + lo[1] - i[1]) ** 2)
            k = c[d.argmin()]
            i = (k[0] + lo[0], k[1] + lo[1], k[2] + lo[2])
        return i

    def nearest(F, i, rad=8):
        """nearest free position, if the screw pushed into the ball"""
        lo = [max(0, i[k] - rad) for k in range(3)]
        sub = F[lo[0]:i[0] + rad + 1, lo[1]:i[1] + rad + 1, lo[2]:i[2] + rad + 1]
        c = np.argwhere(sub)
        if len(c) == 0:
            return None
        c += lo
        d = ((c - np.array(i)) ** 2).sum(1)
        return tuple(c[d.argmin()]), float(np.sqrt(d.min()) * h)

    i = idx((0, -30, 24 + 8 + 4 + 8))
    maxjump = 0
    for deg in range(-360, 5 * 360 + 1, 15):
        occ = static.copy()
        occ[si] |= np.broadcast_to(L.screw_sdf(np.radians(deg))(Xs, Ys, Zs), occ[si].shape) < 0
        F = ndi.distance_transform_edt(~occ) * h >= thr
        note = ''
        if not F[i]:
            r = nearest(F, i)
            if r is None:
                return [Result('screw carries a ball to the outlet', False, f'jammed at {pos(i)}, screw at {deg} deg')]
            i, jump = r; maxjump = max(maxjump, jump); note = f'pushed {jump:.1f}'
        i = settle(F, i)
        p = pos(i)
        if verbose:
            print(f'      {deg:5d}  x={p[0]:5.1f} y={p[1]:6.1f} z={p[2]:6.1f}  {note}', flush=True)
        if p[1] > 40:
            return [Result('screw carries a ball to the outlet', True,
                           f'delivered after {(deg + 360) / 360:.1f} turns; max push per step {maxjump:.1f} mm')]
    return [Result('screw carries a ball to the outlet', False, f'not delivered; ball at {pos(i)}')]
