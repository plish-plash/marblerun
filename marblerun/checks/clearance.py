"""Ball-clearance checks for the special track, features and mechanisms.

For each part, a 16 mm ball is released at the inlet and may only move level
or downhill through the real geometry (no momentum). The report shows whether
it reaches each outlet. The moving parts are also checked for collisions with
their frames through their range of motion.
"""
import numpy as np
from scipy import ndimage as ndi

from ..config import HU
from ..parts import features as FT, mechanisms as MC, track as TR

h = 0.5        # voxel size, mm
THR = 7.9      # ball radius minus a little slack, mm


def sb(shape):
    return shape.sdf, shape.bbox


def field(f, bb):
    """occupancy grid around bbox, with headroom above it for the ball"""
    ax = [np.arange(bb[2 * i] - 3, bb[2 * i + 1] + 3 + h, h, dtype=np.float32) for i in range(3)]
    ax[2] = np.arange(bb[4] - 1, bb[5] + 22, h, dtype=np.float32)
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    shape = tuple(len(a) for a in ax)
    occ = np.broadcast_to(f(X, Y, Z), shape) < 0
    return ax, occ


def feasible(occ):
    """voxels where the ball centre fits"""
    return ndi.distance_transform_edt(~occ) * h >= THR


def descend(ax, F, seeds, ylim):
    """reachable set moving only sideways or down. seeds: list of (x, y, z)"""
    F = F.copy()
    yi0 = np.searchsorted(ax[1], ylim[0]); yi1 = np.searchsorted(ax[1], ylim[1])
    F[:, :yi0] = False; F[:, yi1:] = False
    R = np.zeros_like(F)
    sd = np.zeros_like(F)
    for s in seeds:
        i = [int(round((s[k] - ax[k][0]) / h)) for k in range(3)]
        sub = F[i[0] - 3:i[0] + 4, i[1] - 3:i[1] + 4, i[2] - 4:i[2] + 5]
        c = np.argwhere(sub)
        if len(c):
            c = c[np.abs(c - np.array([3, 3, 4])).sum(1).argmin()]
            sd[i[0] - 3 + c[0], i[1] - 3 + c[1], i[2] - 4 + c[2]] = True
    st = np.ones((3, 3), bool)
    prev = np.zeros(F.shape[:2], bool)
    for k in range(F.shape[2] - 1, 0, -1):
        cur = (ndi.binary_dilation(prev, st) | sd[:, :, k]) & F[:, :, k]
        if cur.any():
            S = F[:, :, k] & ~F[:, :, k - 1]          # supported: cannot drop further here
            lab, _ = ndi.label(S, st)
            ids = np.unique(lab[ndi.binary_dilation(cur, st) & S])
            cur = cur | np.isin(lab, ids[ids > 0])
        R[:, :, k] = cur
        prev = cur
    return R


def report(name, ax, R, L, goals):
    """goals: dict label -> (xmin, xmax, zmax), evaluated at the outlet end y >= L-1"""
    yi = np.searchsorted(ax[1], L - 1.0)
    end = R[:, yi:, :]
    out = []
    for lab, (x0, x1, zmax) in goals.items():
        xi0, xi1 = np.searchsorted(ax[0], x0), np.searchsorted(ax[0], x1)
        zi = np.searchsorted(ax[2], zmax)
        out.append(f'{lab}: {"REACHED" if end[xi0:xi1, :, :zi].any() else "not reached"}')
    idx = np.argwhere(R)
    lo = idx[idx[:, 2].argmin()] if len(idx) else None
    low = '' if lo is None else f' lowest point ({ax[0][lo[0]]:.0f},{ax[1][lo[1]]:.0f},{ax[2][lo[2]]:.1f})'
    print(f'{name:34s} ' + '; '.join(out) + low, flush=True)


def run(name, f, bb, L, seeds, goals, ylim=None):
    ax, occ = field(f, bb)
    R = descend(ax, feasible(occ), seeds, ylim or (0.5, L + 1.5))
    report(name, ax, R, L, goals)
    return ax, R


def main():
    # stairs
    f, bb = sb(TR.track_stairs()); run('stairs', f, bb, 80, [(0, 2, 23.4 + 8)], {'outlet': (-3, 3, 8 + 8 + 3)})
    # wave: needs momentum over the crests, so check plain connectivity instead
    f, bb = sb(TR.track_wave()); ax, occ = field(f, bb); F = feasible(occ)
    lab, _ = ndi.label(F[:, np.searchsorted(ax[1], 1):np.searchsorted(ax[1], 159), :np.searchsorted(ax[2], 36)])
    a = lab[np.searchsorted(ax[0], 0), 4, np.searchsorted(ax[2], 31.6)]; b = lab[np.searchsorted(ax[0], 0), -4, np.searchsorted(ax[2], 16.2)]
    print(f'{"wave (connectivity)":34s} inlet-outlet connected: {a == b and a > 0}')
    # merge
    f, bb = sb(TR.track_merge('left'))
    run('merge main inlet', f, bb, 120, [(0, 2, 31.4)], {'outlet': (-3, 3, 19)})
    run('merge side inlet', f, bb, 120, [(-57, 20, 31.4)], {'outlet': (-3, 3, 19)}, ylim=(-5, 121.5))
    # switch: nose guidance, then the full push sequence
    bbs = MC.switch_tile().bbox; goals = {'left out': (-44, -36, 19), 'right out': (36, 44, 19)}
    for psi, lab in ((-MC.SW_SWING, 'nose left'), (MC.SW_SWING, 'nose right')):
        run(f'switch {lab} (arms removed)', MC.switch_assembly(psi, tails=False), bbs, 120, [(0, 2, 31.4)], goals)
    seed = (0, 2, 31.4)
    for psi in np.linspace(-MC.SW_SWING, MC.SW_SWING, 9):
        ax, occ = field(MC.switch_assembly(psi), bbs)
        R = descend(ax, feasible(occ), [seed], (0.5, 121.5))
        idx = np.argwhere(R)
        if len(idx) == 0:
            print('   switch push: ball pinched at rocker angle %.1f' % np.degrees(psi)); break
        lo = idx[idx[:, 2].argmin()]; seed = (ax[0][lo[0]], ax[1][lo[1]], ax[2][lo[2]])
        print('   switch push: rocker %+5.1f deg -> ball gets to x=%5.1f y=%5.1f' % (np.degrees(psi), seed[0], seed[1]), flush=True)
    # helix, vortex, hopper
    f, bb = sb(FT.helix()); run('helix', f, bb, 120, [(0, 2, 6 * HU + 8 - 0.6 + 8)], {'outlet': (-3, 3, 19)})
    f, bb = sb(FT.vortex_funnel()); run('vortex', f, bb, 120, [(0, 2, 63.4 + 8)], {'outlet': (37, 43, 19)})
    f, bb = sb(FT.hopper())
    run('hopper far corner', f, bb, 80, [(84, 14, 34)], {'outlet': (-3, 3, 19)})
    run('hopper feed notch', f, bb, 80, [(80, 2, 31.4 + 8)], {'outlet': (-3, 3, 19)})
    # paddle tile (wheel removed) + wheel/tile interference over a full blade pitch
    f, bb = sb(MC.paddle_tile()); run('paddle tile (no wheel)', f, bb, 80, [(0, 2, 23.4 + 8)], {'outlet': (-3, 3, 19)})
    ax, occ = field(f, bb); X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    za = HU + (2 * HU - 0.6) / 2 + MC.PW_AX; fw = MC.paddle_wheel().sdf; worst = 0
    for ang in np.radians(np.arange(0, 72, 6)):
        yy, zz = Y - 40, Z - za
        wy, wz = yy * np.cos(ang) + zz * np.sin(ang), -yy * np.sin(ang) + zz * np.cos(ang)
        worst = max(worst, int((occ & (np.broadcast_to(fw(wy, wz, X + 9.0), occ.shape) < -0.1)).sum()))
    print(f'{"paddle wheel vs tile":34s} interfering voxels over a rotation: {worst}')
    # tipper
    ff = MC.tipper_frame().sdf
    lc3 = MC.tray_for(3)[0]; ft = MC.tray_sdf(lc3)[0]

    def asm(th):
        c, s = np.cos(th), np.sin(th)

        def g(X, Y, Z):
            yw, zw = Y - MC.TP_YP, Z - MC.TP_ZP
            return np.minimum(ff(X, Y, Z), ft(X, yw * c - zw * s, yw * s + zw * c))
        return g
    bbt = (-31, 31, 0, 160, 0, 75)
    ax, occf = field(ff, bbt); X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    for deg in (5.0, 9, 13, 17, 21):
        th = np.radians(deg); c, s = np.cos(th), np.sin(th); yw, zw = Y - MC.TP_YP, Z - MC.TP_ZP
        ov = int((occf & (np.broadcast_to(ft(X, yw * c - zw * s, yw * s + zw * c), occf.shape) < -0.15)).sum())
        print(f'{"tipper tray vs frame at %4.1f deg" % deg:34s} interfering voxels: {ov}')
    ax, R = run('tipper at rest (tray holds ball)', asm(np.radians(5.0)), bbt, 160, [(0, 2, 39.4 + 8)], {'outlet': (-3, 3, 19)})
    idx = np.argwhere(R); far = idx[idx[:, 1].argmax()]
    print(f'{"":34s} ball stops against the gate at y={ax[1][far[1]]:.1f}, z={ax[2][far[2]]:.1f}')
    run('tipper dumped (tray at 21 deg)', asm(np.radians(21.0)), bbt, 160, [(0, 120, 40)], {'outlet': (-3, 3, 19)})
    run('tipper bypass under tray (rest)', asm(np.radians(5.0)), bbt, 160, [(0, 30, 16.2 + 8)], {'outlet': (-3, 3, 19)})


if __name__ == '__main__':
    main()
