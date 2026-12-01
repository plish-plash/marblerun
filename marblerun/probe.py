"""Inspection tools for one part or assembly: answers to the questions that
come up while changing geometry.

    python -m marblerun probe thin NAME [--min 1.2]      # features thinner than --min mm
    python -m marblerun probe floor NAME                 # per cell: how high the underside could go
    python -m marblerun probe ball NAME --seed x,y,z     # where a ball released at seed gets to, along Y

NAME is a catalog part (vortex_funnel), or an assembly from assemblies.py
(switch, tipper, ...) posed at --q (default: its rest position).
"""
import numpy as np
from scipy import ndimage as ndi

from .config import CELL


def resolve(name, q=None):
    """(sdf, bbox, label) for a catalog part or an assembly."""
    from .assemblies import ASSEMBLIES, part_shape
    if name in ASSEMBLIES:
        a = ASSEMBLIES[name]
        boxes = []
        for m, R, t in a.poses(q):
            b = part_shape(m.part).bbox
            corners = np.array([[x, y, z] for x in b[0:2] for y in b[2:4] for z in b[4:6]]) @ R.T + t
            boxes.append((corners.min(0), corners.max(0)))
        lo = np.min([b[0] for b in boxes], 0); hi = np.max([b[1] for b in boxes], 0)
        return a.sdf(q), (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), f'assembly {name} at q={a.rest if q is None else q:.3f}'
    s = part_shape(name)
    return s.sdf, s.bbox, name


def occupancy(f, bb, h, pad=1.0):
    ax = [np.arange(bb[2 * i] - pad, bb[2 * i + 1] + pad + h, h, dtype=np.float32) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    return ax, np.broadcast_to(f(X, Y, Z), tuple(len(a) for a in ax)) < 0


def thin(name, min_mm=1.2, h=0.25, min_volume=0.5, q=None):
    """Report solid regions thinner than min_mm.

    A solid voxel counts as thin when nothing within min_mm of it lies deeper than min_mm / 2
    inside the solid. Slabs, slivers and knife edges are thin by this test; an ordinary
    90 degree edge on a thick body is not, because the bulk next to it is deep. Clusters
    smaller than min_volume mm^3 are ignored."""
    f, bb, label = resolve(name, q)
    ax, occ = occupancy(f, bb, h)
    r = min_mm / 2
    inside = ndi.distance_transform_edt(occ) * h             # distance to the surface, inside the solid
    n = int(np.ceil(min_mm / h))
    g = np.arange(-n, n + 1)
    ball = (g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) <= n * n
    thinv = occ & (ndi.maximum_filter(inside, footprint=ball) < r)
    lab, n = ndi.label(thinv, np.ones((3, 3, 3), bool))
    vol = ndi.sum(thinv, lab, range(1, n + 1)) * h ** 3 if n else []
    big = [(v, i + 1) for i, v in enumerate(vol) if v >= min_volume]
    print(f'{label}: regions thinner than {min_mm} mm (clusters >= {min_volume} mm^3, {h} mm voxels)')
    if not big:
        print('  none')
        return []
    out = []
    for v, k in sorted(big, reverse=True)[:15]:
        idx = np.argwhere(lab == k)
        lo = [float(ax[d][idx[:, d].min()]) for d in range(3)]; hi = [float(ax[d][idx[:, d].max()]) for d in range(3)]
        t = 2 * float(inside[lab == k].max())
        out.append((v, lo, hi, t))
        print(f'  {v:7.1f} mm^3  x {lo[0]:6.1f}..{hi[0]:6.1f}  y {lo[1]:6.1f}..{hi[1]:6.1f}  '
              f'z {lo[2]:6.1f}..{hi[2]:6.1f}   about {t:.1f} mm thick')
    return out


def floor(name, h=0.5):
    """For each grid cell: its underside height and the top of its bottom solid layer (the lowest
    cavity surface above the underside), as underside / top in mm. The difference is how far that
    cell's underside could be raised before breaking through; keep some wall. Columns through the
    socket are skipped."""
    from .config import HU
    f, bb, label = resolve(name)
    ax, occ = occupancy(f, bb, h)
    zs = ax[2]; k = np.arange(len(zs))
    xs = np.arange(np.ceil((bb[0] + 0.1 - CELL / 2) / CELL) * CELL, bb[1], CELL)   # cell centres in X
    ys = np.arange(np.floor(bb[2] / CELL) * CELL + CELL / 2, bb[3], CELL)          # and in Y
    print(f'{label}: per cell, underside / top of the bottom solid layer, mm (u = {HU:g} mm)')
    print('        ' + ''.join(f'{"x=%g" % x:<15s}' for x in xs))
    res = {}
    for y in ys[::-1]:
        row = []
        for x in xs:
            i0, i1 = np.searchsorted(ax[0], [x - CELL / 2, x + CELL / 2])
            j0, j1 = np.searchsorted(ax[1], [y - CELL / 2, y + CELL / 2])
            sub = occ[i0:i1, j0:j1]
            X, Y = np.meshgrid(ax[0][i0:i1], ax[1][j0:j1], indexing='ij')
            col = sub.any(axis=2) & (np.hypot(X - x, Y - y) > 7)
            if not col.any():
                row.append(f'{"-":<15s}'); continue
            first = np.argmax(sub, axis=2)
            gap = ~sub & (k > first[..., None])
            top = zs[np.where(gap.any(axis=2), np.argmax(gap, axis=2), len(zs) - 1)]
            under, lid = float(zs[first][col].min()), float(top[col].min())
            res[(float(x), float(y))] = (under, lid)
            row.append(f'{"%.1f / %.1f" % (under, lid):<15s}')
        print(f'y={y:<5g} ' + ''.join(row))
    return res


def ball(name, seed, L=None, q=None, step=8.0):
    """Release a ball at seed (moving level or downhill only, as in the clearance checks) and
    print, for each band of Y, how low its centre gets and over what X range."""
    from .checks.clearance import field, feasible, descend
    f, bb, label = resolve(name, q)
    ax, occ = field(f, bb)
    R = descend(ax, feasible(occ), [seed], (bb[2] + 0.5, (L or bb[3]) + 1.5))
    idx = np.argwhere(R)
    if not len(idx):
        print(f'{label}: the ball does not fit at the seed {seed}')
        return None
    P = np.c_[ax[0][idx[:, 0]], ax[1][idx[:, 1]], ax[2][idx[:, 2]]]
    print(f'{label}: ball released at {seed}; lowest centre height per {step:g} mm band of Y')
    for y0 in np.arange(np.floor(P[:, 1].min()), P[:, 1].max() + step, step):
        m = (P[:, 1] >= y0) & (P[:, 1] < y0 + step)
        if m.any():
            p = P[m]; k = p[:, 2].argmin()
            print(f'  y {y0:6.1f}..{y0 + step:6.1f}   lowest z {p[k, 2]:6.1f} at x {p[k, 0]:6.1f}   '
                  f'x range {p[:, 0].min():6.1f}..{p[:, 0].max():6.1f}')
    lo = P[P[:, 2].argmin()]
    print(f'  lowest point reached: ({lo[0]:.1f}, {lo[1]:.1f}, {lo[2]:.1f})')
    return P
