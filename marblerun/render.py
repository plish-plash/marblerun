"""Preview images: a simple orthographic point-splat renderer, the demo-loop
layout, and one image per part category. Needs Pillow.

    python -m marblerun render              # everything in images/
    python -m marblerun render demo         # images/demo_loop.png, images/demo_top.png
    python -m marblerun render mechanisms   # one category: base, track, features, mechanisms, lift

Parts are meshed on demand from the catalog and cached in cache/. The cache is
keyed on the geometry source, so it never serves a mesh from older code.
"""
import collections
import glob
import hashlib
import os

import numpy as np
from PIL import Image

from . import ROOT, catalog_entry, shape
from .config import CELL, HU
from .mesh import mesh
from .parts import lift as L, mechanisms as MC

PKG = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(ROOT, 'images')


def _source_key():
    """Hash of every module that shapes the geometry (everything except this file and the checks)."""
    h = hashlib.sha1()
    files = sorted(glob.glob(os.path.join(PKG, '*.py')) + glob.glob(os.path.join(PKG, 'parts', '*.py')))
    for p in files:
        if os.path.basename(p) != 'render.py':
            with open(p, 'rb') as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


CACHE = os.path.join(ROOT, 'cache', _source_key())


def load(name):
    """(vertices, vertex normals) of a catalog part, in its design frame."""
    path = os.path.join(CACHE, f'{name}.npz')
    if not os.path.exists(path):
        _, gen, params = catalog_entry(name)
        s = shape(gen, **params)
        v, fc, vn, _ = mesh(s.sdf, s.bbox, s.voxel)
        if not os.path.isdir(CACHE):                       # new geometry: drop meshes from older code
            import shutil
            shutil.rmtree(os.path.dirname(CACHE), ignore_errors=True)
            os.makedirs(CACHE)
        np.savez(path, v=v, f=fc, n=vn)
    d = np.load(path)
    return d['v'], d['n']


def place(v, n, rot_deg=0, t=(0, 0, 0)):
    """Rotate about Z by rot_deg, then translate by t."""
    a = np.radians(rot_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float32)
    return v @ R.T + np.array(t, dtype=np.float32), n @ R.T


def render(items, path, az=-55, el=28, px=0.35, splat=3, clip=None, bg=250):
    """items: list of (verts, normals, rgb). Orthographic point-splat render; saved to path if
    given. Returns the image as an (H, W, 3) array."""
    V = np.concatenate([i[0] for i in items]); N = np.concatenate([i[1] for i in items])
    C = np.concatenate([np.tile(np.array(i[2], dtype=np.float32), (len(i[0]), 1)) for i in items])
    if clip is not None:
        m = clip(V); V, N, C = V[m], N[m], C[m]
    a, e = np.radians(az), np.radians(el)
    right = np.array([np.cos(a), np.sin(a), 0]); fwd0 = np.array([-np.sin(a), np.cos(a), 0])
    fwd = fwd0 * np.cos(e) - np.array([0, 0, 1]) * np.sin(e)
    up = np.cross(right, fwd)
    u, w, dep = V @ right, V @ up, V @ fwd
    light = right * -0.4 + up * 0.6 - fwd * 0.7; light /= np.linalg.norm(light)
    sh = np.clip(N @ light, 0, 1) * 0.75 + 0.25
    sh = np.where(N @ fwd > 0.2, sh * 0.55, sh)       # back faces (cutaways) darker
    col = (C * sh[:, None]).clip(0, 255).astype(np.uint8)
    W = int((u.max() - u.min()) / px) + 20; H = int((w.max() - w.min()) / px) + 20
    ui = ((u - u.min()) / px).astype(int) + 10; wi = H - 10 - ((w - w.min()) / px).astype(int)
    pid, dd, cc = [], [], []
    for du in range(-(splat // 2), splat - splat // 2):
        for dv in range(-(splat // 2), splat - splat // 2):
            pid.append(np.clip(wi + dv, 0, H - 1) * W + np.clip(ui + du, 0, W - 1)); dd.append(dep); cc.append(col)
    pid = np.concatenate(pid); dd = np.concatenate(dd); cc = np.concatenate(cc)
    order = np.lexsort((dd, pid))
    pid, cc = pid[order], cc[order]
    first = np.r_[True, pid[1:] != pid[:-1]]
    img = np.full((H * W, 3), bg, np.uint8)
    img[pid[first]] = cc[first]
    img = img.reshape(H, W, 3)
    if path:
        Image.fromarray(img).save(path)
    return img


# --- demo loop ----------------------------------------------------------------
DEMO_SEQUENCE = ['track_curve_right', 'track_steep_80', 'track_straight_80', 'track_curve_right',
                 'track_steep_80', 'track_curve_right', 'track_steep_80', 'track_straight_80',
                 'track_curve_right', 'track_short_40']


def demo(sequence=DEMO_SEQUENCE):
    """Lay the track sequence out from the lift outlet, stack risers under every
    socket, check that the loop closes at the lift inlet, print the parts list
    and render it."""
    pos = np.array([0., 20.]); head = 90; floor = L.Z_OUT
    items = []; bom = collections.Counter(); cells = set()

    def rot(a):
        a = np.radians(a); return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    for name in sequence:
        _, gen, params = catalog_entry(name)
        info = shape(gen, **params).info
        R = rot(head - 90)
        base = floor - (HU + HU * info['drop'])             # height of this tile's underside
        assert abs(base / HU - round(base / HU)) < 1e-6, base
        v, n = place(*load(name), rot_deg=head - 90, t=(pos[0], pos[1], base))
        items.append((v, n, (235, 180, 60))); bom[name] += 1
        for s in info['sockets']:
            w = R @ np.array(s) + pos
            c = tuple(np.round(w / CELL).astype(int)); assert np.allclose(w / CELL, c, atol=1e-6), w
            cells.add(c); u = int(round(base / HU)); z = 0
            for k in (8, 4, 2, 1):                          # tallest risers first
                while u >= k:
                    rv, rn = place(*load(f'riser_{k}u'), t=(w[0], w[1], z))
                    items.append((rv, rn, (150, 155, 165))); bom[f'riser_{k}u'] += 1
                    z += k * HU; u -= k
        pos = pos + R @ np.array(info['exit']); head += info['turn']; floor -= HU * info['drop']
    print('loop ends at', pos, 'heading', head % 360, 'floor', floor,
          f'(lift inlet: (0, -20), heading 90, floor {L.IN_U * HU})')
    for nm, col, t in (('lift_base', (110, 150, 215), (0, 0, 0)), ('lift_tower', (225, 225, 232), (0, 0, 0)),
                       ('lift_screw', (240, 130, 50), (L.AX, 0, L.Z_SEAT))):
        v, n = place(*load(nm), t=t); items.append((v, n, col)); bom[nm] += 1
    cells |= {(-1, -1), (-1, 0), (-1, 1), (0, 0)}
    ci = [c[0] for c in cells]; cj = [c[1] for c in cells]
    for a in range(min(ci), max(ci) + 1, 4):
        for b in range(min(cj), max(cj) + 1, 4):
            v, n = place(*load('baseplate_4x4'), t=((a + 1.5) * CELL, (b + 1.5) * CELL, -3))
            items.append((v, n, (95, 100, 110))); bom['baseplate_4x4'] += 1
    for k, v in sorted(bom.items()):
        print(f'  {v:3d} x {k}')
    os.makedirs(IMAGES, exist_ok=True)
    render(items, os.path.join(IMAGES, 'demo_loop.png'), az=-35, el=32, px=0.45)
    render(items, os.path.join(IMAGES, 'demo_top.png'), az=0, el=89.9, px=0.6)
    print('wrote images/demo_loop.png, images/demo_top.png')


# --- category images ----------------------------------------------------------
# Every panel in an image is drawn at the same scale, so sizes compare directly.
GOLD, BLUE, ORANGE = (235, 180, 60), (95, 135, 205), (225, 110, 50)
LIFT_BLUE, LIFT_GREY, PLATE = (110, 150, 215), (225, 225, 232), (95, 100, 110)


def pose(v, n, R, t):
    """Apply rotation matrix R, then translation t."""
    R = np.asarray(R, dtype=np.float32)
    return v @ R.T + np.asarray(t, dtype=np.float32), n @ R.T


def part(name, col=GOLD):
    return (*load(name), col)


def switch_assembly(psi=-MC.SW_SWING):
    """switch_tile with switch_rocker on its pin, turned by psi (the inverse of MC.switch_assembly)."""
    nn = np.hypot(MC.SW_SLOPE, 1.0); ny, nz = MC.SW_SLOPE / nn, 1 / nn
    c, s = np.cos(psi), np.sin(psi)
    R2 = np.array([[1, 0, 0], [0, nz, ny], [0, -ny, nz]])
    R = R2 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    t = np.array([0, MC.SW_PY, MC._sw_floor(MC.SW_PY)]) + R2 @ np.array([0, 0, 0.6])
    return [part('switch_tile'), (*pose(*load('switch_rocker'), R, t), BLUE)]


def tipper_assembly(tray='tipper_tray_3', deg=np.degrees(MC.TP_REST)):
    """tipper_frame with a tray on its axle, tilted deg (as in checks/clearance.py)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = [[1, 0, 0], [0, c, s], [0, -s, c]]
    return [part('tipper_frame'), (*pose(*load(tray), R, (0, MC.TP_YP, MC.TP_ZP)), BLUE),
            (*place(*load('axle_pin'), t=(0, MC.TP_YP, MC.TP_ZP - 1.5)), ORANGE)]


def paddle_assembly(ang=0.0):
    """paddle_tile with the wheel on its axle (as in checks/clearance.py)."""
    za = HU + (2 * HU - 0.6) / 2 + MC.PW_AX
    c, s = np.cos(ang), np.sin(ang)
    R = [[0, 0, 1], [c, -s, 0], [s, c, 0]]
    return [part('paddle_tile'), (*pose(*load('paddle_wheel'), R, (-9.0, 40, za)), BLUE),
            (*place(*load('axle_pin'), t=(0, 40, za - 1.5)), ORANGE)]


def lift_assembly():
    return [part('lift_base', LIFT_BLUE), part('lift_tower', LIFT_GREY),
            (*place(*load('lift_screw'), t=(L.AX, 0, L.Z_SEAT)), ORANGE)]


def baseplate_assembly():
    """Two baseplates joined by a clip, lying plugs-down across the seam."""
    a = place(*load('baseplate_4x4'), t=(-2 * CELL, 0, 0))
    b = place(*load('baseplate_4x4'), t=(2 * CELL, 0, 0))
    clip = pose(*load('baseplate_clip'), [[1, 0, 0], [0, -1, 0], [0, 0, -1]], (0, 0, 5.0))
    return [(*a, PLATE), (*b, PLATE), (*clip, GOLD)]


def panel(items, az=-50, el=35, clip=None):
    return dict(items=items, az=az, el=el, clip=clip)


def compose(rows, out, px=0.25, gap=40):
    """Render rows of panels at one scale and lay them out, each row centred."""
    ims = [[Image.fromarray(render(p['items'], None, az=p['az'], el=p['el'], px=px, clip=p['clip']))
            for p in row] for row in rows]
    widths = [sum(i.width for i in r) + gap * (len(r) - 1) for r in ims]
    heights = [max(i.height for i in r) for r in ims]
    W = max(widths) + 2 * gap; H = sum(heights) + gap * (len(rows) + 1)
    o = Image.new('RGB', (W, H), (250, 250, 250))
    y = gap
    for r, w, h in zip(ims, widths, heights):
        x = (W - w) // 2
        for im in r:
            o.paste(im, (x, y + (h - im.height) // 2)); x += im.width + gap
        y += h + gap
    os.makedirs(IMAGES, exist_ok=True)
    o.save(os.path.join(IMAGES, out)); print(f'wrote images/{out}', o.size, flush=True)


def img_base():
    compose([[panel(baseplate_assembly(), az=-30, el=40),
              panel([part('baseplate_clip')], az=-30, el=40)]], 'base.png')


def img_track():
    p = lambda n: panel([part(n)])
    compose([[p('track_short_40'), p('track_straight_80'), p('track_straight_160'), p('track_steep_80')],
             [p('track_curve_left'), p('track_curve_right'), p('track_wave_160'), p('track_stairs_80')],
             [p('track_merge_left'), p('track_merge_right')]], 'track.png')


def img_features():
    compose([[panel([part('helix')]), panel([part('vortex_funnel')]),
              panel([part('vortex_funnel')], az=-50, el=-30), panel([part('hopper')], az=200, el=40)]], 'features.png')


def img_mechanisms():
    compose([[panel(switch_assembly(), az=-140, el=40), panel(tipper_assembly()), panel(paddle_assembly())]], 'mechanisms.png')


def img_lift():
    asm = lift_assembly()
    compose([[panel(asm, az=-35, el=25), panel(asm, az=145, el=25),
              panel(asm, az=0, el=12, clip=lambda V: V[:, 1] > 0),
              panel([part('lift_base', LIFT_BLUE)], az=-35, el=40),
              panel([part('lift_base', LIFT_BLUE)], az=-35, el=-40)]], 'lift.png')


CATEGORIES = dict(base=img_base, track=img_track, features=img_features,
                  mechanisms=img_mechanisms, lift=img_lift)


def images(which='all'):
    """Regenerate images/: every category image plus the demo loop, or just one of them."""
    if which in ('all', 'demo'):
        demo()
    for k, fn in CATEGORIES.items():
        if which in ('all', k):
            fn()
