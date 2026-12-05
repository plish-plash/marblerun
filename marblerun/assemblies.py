"""Assemblies: parts posed together, defined once for both the checks and the renders.

An Assembly is a list of Placed parts. Each placement is a rigid transform
(rotation R, translation t) that may depend on one motion parameter q, such as
the rocker angle of the switch or the tilt of a tipper tray. A part-frame point
p goes to R @ p + t in the assembly frame.

    a = ASSEMBLIES['switch']
    f = a.sdf(q)                 # union SDF in the assembly frame (checks)
    f = a.sdf(q, only='rocker')  # one member, posed
    for p, R, t in a.poses(q):   # per-member transforms (renders)

A member names a catalog part (its mesh is what render.py draws) and, when the
checks need a variant, a generator call for the SDF (e.g. the rocker without its
turnstile arms).
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

from .config import CELL, HU
from .parts import features as FT, lift as L, mechanisms as MC


@lru_cache(maxsize=None)
def _shape(generator, params):
    from . import shape
    return shape(generator, **dict(params))


def part_shape(name):
    """Shape of a catalog part."""
    from . import catalog_entry
    _, gen, params = catalog_entry(name)
    return _shape(gen, tuple(sorted(params.items())))


@dataclass
class Placed:
    role: str                        # member name within the assembly
    part: str                        # catalog part name (mesh for renders, default SDF)
    pose: Callable                   # q -> (R 3x3, t 3)
    color: str = 'part'              # render colour role: part, moving, axle, plate, ...

    def sdf(self, q, generator=None):
        """This member's SDF in the assembly frame. generator: optional (name, params) variant."""
        s = _shape(generator[0], tuple(sorted(generator[1].items()))) if generator else part_shape(self.part)
        R, t = self.pose(q)
        R = np.asarray(R, float); t = np.asarray(t, float)
        f = s.sdf

        def g(X, Y, Z):
            x, y, z = X - t[0], Y - t[1], Z - t[2]          # R^T (p - t)
            return f(R[0, 0] * x + R[1, 0] * y + R[2, 0] * z,
                     R[0, 1] * x + R[1, 1] * y + R[2, 1] * z,
                     R[0, 2] * x + R[1, 2] * y + R[2, 2] * z)
        return g


@dataclass
class Assembly:
    name: str
    members: list
    rest: float = 0.0                # default motion parameter
    motion: tuple = (0.0, 0.0)       # range of the motion parameter, for sweeps
    variants: dict = field(default_factory=dict)   # role -> (generator, params) used by sdf(variant=True)

    def member(self, role):
        for m in self.members:
            if m.role == role:
                return m
        raise KeyError(f'{self.name} has no member {role!r}')

    def poses(self, q=None):
        q = self.rest if q is None else q
        return [(m, *(np.asarray(a, float) for a in m.pose(q))) for m in self.members]

    def sdf(self, q=None, only=None, variant=False):
        """Union SDF of the members (or of the roles listed in only) at motion parameter q."""
        q = self.rest if q is None else q
        roles = [only] if isinstance(only, str) else only
        fs = [m.sdf(q, self.variants.get(m.role) if variant else None)
              for m in self.members if roles is None or m.role in roles]

        def f(X, Y, Z):
            return np.minimum.reduce([np.broadcast_arrays(g(X, Y, Z), X, Y, Z)[0] for g in fs])
        return f


I3 = np.eye(3)


def fixed(t=(0, 0, 0), R=I3):
    return lambda q: (R, t)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --- switch: rocker on the pin, turned by psi about the pin axis --------------
def _rocker_pose(psi):
    nn = np.hypot(MC.SW_SLOPE, 1.0); ny, nz = MC.SW_SLOPE / nn, 1 / nn
    R2 = np.array([[1, 0, 0], [0, nz, ny], [0, -ny, nz]])     # rocker Z -> pin axis (normal to the floor)
    t = np.array([0, MC.SW_PY, MC._sw_floor(MC.SW_PY)]) + R2 @ np.array([0, 0, 0.6])
    return R2 @ rot_z(psi), t


SWITCH = Assembly('switch', [
    Placed('tile', 'switch_tile', fixed()),
    Placed('rocker', 'switch_rocker', _rocker_pose, 'moving'),
], rest=-MC.SW_SWING, motion=(-MC.SW_SWING, MC.SW_SWING),
    variants={'rocker': ('switch_rocker', dict(tails=False))})


# --- paddle wheel: wheel on its axle, turned by ang --------------------------
PW_ZA = HU + (2 * HU - 0.6) / 2 + MC.PW_AX     # axle height in paddle_tile


def _wheel_pose(ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[0, 0, 1], [c, -s, 0], [s, c, 0]]), (-9.0, 40.0, PW_ZA)


PADDLE = Assembly('paddle', [
    Placed('tile', 'paddle_tile', fixed()),
    Placed('wheel', 'paddle_wheel', _wheel_pose, 'moving'),
    Placed('axle', 'axle_pin', fixed((0, 40.0, PW_ZA - 1.5)), 'axle'),
], rest=0.0, motion=(0.0, 2 * np.pi / 5))


# --- tipper / seesaw: tray on its axle, tilted th (positive tips it forward) -
def _tray_pose(th):
    return rot_x(-th), (0, MC.TP_YP, MC.TP_ZP)


def _tipper(name, tray):
    return Assembly(name, [
        Placed('frame', 'tipper_frame', fixed()),
        Placed('tray', tray, _tray_pose, 'moving'),
        Placed('axle', 'axle_pin', fixed((0, MC.TP_YP, MC.TP_ZP - 1.5)), 'axle'),
    ], rest=MC.TP_REST, motion=(MC.TP_REST, np.radians(21.0)))


TIPPER = _tipper('tipper', 'tipper_tray_3')
SEESAW = _tipper('seesaw', 'tipper_tray_2_seesaw')


# --- hopper with its gate in (q = how far the gate is lifted out of its hole, mm) -
def _gate_pose(lift):
    # print frame: pin along +Y, thickness along +Z  ->  pin pointing down along -Z into the hole
    R = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])          # x -> x, y -> z, z -> y
    return R, (0, FT.HG_Y - FT.HG_A, FT.HG_Z0 + lift)


HOPPER = Assembly('hopper_gated', [
    Placed('hopper', 'hopper', fixed()),
    Placed('gate', 'hopper_gate', _gate_pose, 'moving'),
], rest=0.0, motion=(0.0, FT.HG_TOP - FT.HG_Z0))


# --- lift: base, tower and screw (q turns the screw) --------------------------
LIFT = Assembly('lift', [
    Placed('base', 'lift_base', fixed(), 'lift_base'),
    Placed('tower', 'lift_tower', fixed(), 'lift_tower'),
    Placed('screw', 'lift_screw', lambda a: (rot_z(a), (L.AX, 0, L.Z_SEAT)), 'axle'),
])


# --- base: two baseplates and a clip lying plugs-down across the seam --------
BASEPLATES = Assembly('baseplates', [
    Placed('plate_a', 'baseplate_4x4', fixed((-2 * CELL, 0, 0)), 'plate'),
    Placed('plate_b', 'baseplate_4x4', fixed((2 * CELL, 0, 0)), 'plate'),
    Placed('clip', 'baseplate_clip', fixed((0, 0, 5.0), rot_x(np.pi))),
])


ASSEMBLIES = {a.name: a for a in (SWITCH, PADDLE, TIPPER, SEESAW, HOPPER, LIFT, BASEPLATES)}
