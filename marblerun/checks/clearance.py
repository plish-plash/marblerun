"""Ball-clearance checks for the special track, features and mechanisms.

For each part, a 16 mm ball is released at the inlet and may only move level
or downhill through the real geometry (no momentum). Each check states which
outlets the ball must (or must not) reach. The moving parts are also checked
for collisions with their frames through their range of motion.

The helpers (field, feasible, descend, ball_run, sweep_interference) are
reusable for new checks and for one-off probing.
"""
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi

from . import Result, check
from ..assemblies import SWITCH, PADDLE, TIPPER, HOPPER
from ..config import HU
from ..parts import features as FT, mechanisms as MC, track as TR

h = 0.5        # voxel size, mm
THR = 7.9      # ball radius minus a little slack, mm
OUT = (-3, 3, 19)      # usual outlet goal: x range at the outlet end, and the ball centre below z = 19


def field(f, bb, h=h):
    """Occupancy grid around bbox, with headroom above it for the ball. Returns (axes, occupied)."""
    ax = [np.arange(bb[2 * i] - 3, bb[2 * i + 1] + 3 + h, h, dtype=np.float32) for i in range(3)]
    ax[2] = np.arange(bb[4] - 1, bb[5] + 22, h, dtype=np.float32)
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    shape = tuple(len(a) for a in ax)
    occ = np.broadcast_to(f(X, Y, Z), shape) < 0
    return ax, occ


def feasible(occ, h=h):
    """Voxels where the ball centre fits."""
    return ndi.distance_transform_edt(~occ) * h >= THR


def descend(ax, F, seeds, ylim, h=h):
    """Reachable set moving only sideways or down. seeds: list of (x, y, z)."""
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


def reached(ax, R, L, goal):
    """Does the reachable set R get to the outlet end (y >= L-1) within goal = (xmin, xmax, zmax)?"""
    x0, x1, zmax = goal
    yi = np.searchsorted(ax[1], L - 1.0)
    xi0, xi1 = np.searchsorted(ax[0], x0), np.searchsorted(ax[0], x1)
    return bool(R[xi0:xi1, yi:, :np.searchsorted(ax[2], zmax)].any())


def lowest(ax, R):
    idx = np.argwhere(R)
    if not len(idx):
        return None
    lo = idx[idx[:, 2].argmin()]
    return tuple(float(ax[k][lo[k]]) for k in range(3))


def ball_run(name, f, bb, L, seed, expect, ylim=None):
    """Release a ball at seed and compare which outlets it reaches with expect.

    expect: {label: (goal, must_reach)}, goal = (xmin, xmax, zmax) at the outlet end.
    Returns (Result, axes, reachable set)."""
    ax, occ = field(f, bb)
    R = descend(ax, feasible(occ), [seed], ylim or (0.5, L + 1.5))
    got = {lab: reached(ax, R, L, g) for lab, (g, _) in expect.items()}
    ok = all(got[lab] == want for lab, (_, want) in expect.items())
    lo = lowest(ax, R)
    detail = '; '.join(f'{lab} {"reached" if got[lab] else "not reached"}'
                       + ('' if got[lab] == want else f' (expected {"reached" if want else "not reached"})')
                       for lab, (_, want) in expect.items())
    if lo:
        detail += f'  [lowest point ({lo[0]:.0f}, {lo[1]:.0f}, {lo[2]:.1f})]'
    return Result(name, ok, detail), ax, R


def outlet(name, f, bb, L, seed, goal=OUT, **kw):
    """The common case: the ball must reach the single outlet."""
    return ball_run(name, f, bb, L, seed, {'outlet': (goal, True)}, **kw)[0]


def sweep_interference(name, fixed_sdf, moving, qs, bb, tol=0.1, h=0.4):
    """Count voxels where a moving part overlaps a fixed one (both deeper than tol) at each q in qs.
    moving: q -> SDF. Passes when the worst count is 0."""
    ax = [np.arange(bb[2 * i], bb[2 * i + 1] + h, h, dtype=np.float32) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    shape = tuple(len(a) for a in ax)
    occ = np.broadcast_to(fixed_sdf(X, Y, Z), shape) < -tol
    counts = [int((occ & (np.broadcast_to(moving(q)(X, Y, Z), shape) < -tol)).sum()) for q in qs]
    worst = int(np.argmax(counts))
    return Result(name, counts[worst] == 0,
                  f'worst {counts[worst]} overlapping voxels ({h} mm) at q = {qs[worst]:.3f}' if counts[worst]
                  else f'no overlap at {len(qs)} positions')


# --- track ------------------------------------------------------------------
@check('stairs', 'tracks')
def stairs(verbose):
    f, bb = TR.track_stairs().sdf, TR.track_stairs().bbox
    return [outlet('inlet to outlet', f, bb, 80, (0, 2, 23.4 + 8), goal=(-3, 3, 8 + 8 + 3))]


@check('wave', 'tracks')
def wave(verbose):
    # the wave needs momentum over its crests, so check plain connectivity instead
    s = TR.track_wave(); ax, occ = field(s.sdf, s.bbox); F = feasible(occ)
    lab, _ = ndi.label(F[:, np.searchsorted(ax[1], 1):np.searchsorted(ax[1], 159), :np.searchsorted(ax[2], 36)])
    a = lab[np.searchsorted(ax[0], 0), 4, np.searchsorted(ax[2], 31.6)]
    b = lab[np.searchsorted(ax[0], 0), -4, np.searchsorted(ax[2], 16.2)]
    return [Result('inlet and outlet connected', bool(a == b and a > 0))]


@check('merge', 'tracks')
def merge(verbose):
    s = TR.track_merge('left')
    return [outlet('main inlet', s.sdf, s.bbox, 120, (0, 2, 31.4)),
            outlet('side inlet', s.sdf, s.bbox, 120, (-57, 20, 31.4), ylim=(-5, 121.5))]


# --- features ---------------------------------------------------------------
@check('helix', 'tracks')
def helix(verbose):
    s = FT.helix()
    return [outlet('inlet to outlet', s.sdf, s.bbox, 120, (0, 2, 6 * HU + 8 - 0.6 + 8))]


@check('vortex', 'tracks')
def vortex(verbose):
    s = FT.vortex_funnel()
    return [outlet('inlet to outlet', s.sdf, s.bbox, 120, (0, 2, 63.4 + 8), goal=(37, 43, 19))]


@check('hopper', 'tracks')
def hopper(verbose):
    s = FT.hopper()
    shut = HOPPER.sdf()
    blocked = lambda name, seed: ball_run(name, shut, s.bbox, 80, seed, {'outlet': (OUT, False)})[0]
    return [outlet('far corner to outlet', s.sdf, s.bbox, 80, (84, 14, 34)),
            outlet('feed notch to outlet', s.sdf, s.bbox, 80, (80, 2, 31.4 + 8)),
            # the gate must drop into its hole and lift straight out without touching the hopper
            sweep_interference('gate vs hopper, inserting and lifting out', HOPPER.sdf(only='hopper'),
                               lambda q: HOPPER.sdf(q, only='gate'), np.linspace(*HOPPER.motion, 12),
                               (-10, 10, 72, 80, 0, 42), tol=0.05, h=0.2),
            blocked('gate in: far corner held back', (84, 14, 34)),
            blocked('gate in: feed notch held back', (80, 2, 31.4 + 8)),
            blocked('gate in: marble beside the gate held back', (6, 66, 18))]


# --- mechanisms -------------------------------------------------------------
SW_OUTS = {'left': (-44, -36, 19), 'right': (36, 44, 19)}


@check('switch', 'tracks')
def switch(verbose):
    bb = MC.switch_tile().bbox
    # the rocker must swing freely: no part of the tile may enter its swept volume
    out = [sweep_interference('rocker vs tile over the full swing', SWITCH.sdf(only='tile'),
                              lambda q: SWITCH.sdf(q, only='rocker'), np.linspace(*SWITCH.motion, 25),
                              (-32, 32, 26, 86, 14, 34), tol=0.05, h=0.25)]
    # nose guidance (arms removed so they don't block the ball)
    for psi, closed, open_ in ((-MC.SW_SWING, 'left', 'right'), (MC.SW_SWING, 'right', 'left')):
        r, _, _ = ball_run(f'nose closes {closed} branch', SWITCH.sdf(psi, variant=True), bb, 120, (0, 2, 31.4),
                           {closed: (SW_OUTS[closed], False), open_: (SW_OUTS[open_], True)})
        out.append(r)
    # push sequence: the ball pushes an arm and turns the rocker step by step; it must not get
    # pinched, and it must only reach an outlet once the rocker has fully flipped
    seed = (0, 2, 31.4); qs = np.linspace(-MC.SW_SWING, MC.SW_SWING, 9)
    early, ok = None, True
    for k, psi in enumerate(qs):
        ax, occ = field(SWITCH.sdf(psi), bb)
        R = descend(ax, feasible(occ), [seed], (0.5, 121.5))
        lo = lowest(ax, R)
        if lo is None:
            out.append(Result('push sequence', False, f'ball pinched at rocker {np.degrees(psi):+.1f} deg'))
            ok = False; break
        seed = lo
        if verbose:
            print(f'      rocker {np.degrees(psi):+5.1f} deg -> ball at x={seed[0]:5.1f} y={seed[1]:5.1f}')
        if seed[1] >= 119 and k < len(qs) - 1 and early is None:
            early = psi
    if ok:
        done = seed[1] >= 119
        out.append(Result('push sequence', done and early is None,
                          'released only once fully flipped' if done and early is None else
                          f'ball reached the outlet early, at {np.degrees(early):+.1f} deg' if early is not None else
                          f'ball stuck at y={seed[1]:.1f} with the rocker fully flipped'))
    return out


@check('paddle', 'tracks')
def paddle(verbose):
    s = MC.paddle_tile()
    return [outlet('tile (no wheel) inlet to outlet', s.sdf, s.bbox, 80, (0, 2, 23.4 + 8)),
            sweep_interference('wheel vs tile over one blade pitch', PADDLE.sdf(only='tile'),
                               lambda q: PADDLE.sdf(q, only='wheel'), np.radians(np.arange(0, 72, 6)),
                               (-14, 14, 15, 65, 8, 60), h=0.5)]


TP_BB = (-31, 31, 0, 160, 0, 75)


def _furthest_y(ax, R):
    idx = np.argwhere(R)
    return float(ax[1][idx[:, 1].max()]) if len(idx) else None


@check('tipper', 'tracks')
def tipper(verbose):
    rest, dump = TIPPER.motion
    seed_in = (0, 2, MC.TP_IN + 0.9 + 8)
    out = []
    # every tray the generator makes (2 = the catalog seesaw) must swing clear, and rest on
    # something at both ends of its swing (the block at rest, the floor when dumped)
    for n in (2, 3, 4):
        asm = replace(TIPPER, variants={'tray': ('tipper_tray', dict(marbles=n))})
        frame, tray = asm.sdf(only='frame'), lambda th: asm.sdf(th, only='tray', variant=True)
        out.append(sweep_interference(f'{n}-marble tray vs frame, rest to dumped', frame, tray,
                                      np.linspace(rest, dump, 6), TP_BB, tol=0.15, h=0.5))
        stops = [sweep_interference('', frame, tray, [th], TP_BB, tol=0.15, h=0.5).ok
                 for th in (rest - np.radians(2), dump + np.radians(2))]
        out.append(Result(f'{n}-marble tray has a rest stop and a dump stop', not any(stops),
                          'tray meets the frame 2 deg beyond each end' if not any(stops) else
                          f'tray swings free past {"rest" if stops[0] else "dumped"}'))
    # the ball runs use the whole assembly, trunnions included
    r, ax, R = ball_run('at rest the tray holds the ball at the gate', TIPPER.sdf(rest), TP_BB, 160, seed_in,
                        {'outlet': (OUT, False)})
    far = _furthest_y(ax, R)
    wide = float(np.abs(ax[0][np.argwhere(R)[:, 0]]).max())
    r.ok = r.ok and far is not None and far > 145 and wide < 12
    r.detail += f'  [rolls to y={far:.1f} (the gate is at y=156), at most {wide:.1f} mm off centre]'
    out.append(r)
    yb, zb = MC.tray_point(-MC.TP_BACK + 8, 0, dump)
    out.append(outlet('dumped, a ball from the back of the tray rolls out', TIPPER.sdf(dump), TP_BB, 160, (0, yb, zb)))
    # while the tray is tipped, its raised back end must hold incoming marbles on the inlet
    # (they must not get into the tray, or under it where it would come down on them)
    _, zu = MC.tray_point(-MC.TP_BACK, -10, dump)
    for th in np.linspace(rest, dump, 5)[1:]:
        r, ax, R = ball_run(f'tray at {np.degrees(th):.1f} deg: incoming ball does not get through',
                            TIPPER.sdf(th), TP_BB, 160, seed_in, {'outlet': (OUT, False)})
        far = _furthest_y(ax, R)
        if th == dump:
            r.name = 'dumped: incoming ball waits on the inlet'
            r.ok = r.ok and far is not None and far < 27
            r.detail += f'  [stops at y={far:.1f}; gap under the tray end {zu - MC.TP_IN:.1f} mm]'
        out.append(r)
    return out
