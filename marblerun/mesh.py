"""Turn a distance field into a triangle mesh and write it as a binary STL."""
import struct

import numpy as np
from skimage import measure


def mesh(f, bb, h):
    """Sample f on a grid covering bounding box bb = (x0, x1, y0, y1, z0, z1) with
    voxel size h (a number or an (hx, hy, hz) tuple) and run marching cubes.

    Returns (vertices, faces, vertex_normals, volume_mm3). Faces are oriented
    outward.
    """
    pad = 2
    hs = h if isinstance(h, tuple) else (h, h, h)
    ax = [np.arange(bb[2 * i] - pad * hs[i], bb[2 * i + 1] + pad * hs[i] + hs[i], hs[i], dtype=np.float32) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing='ij', sparse=True)
    vol = np.array(np.broadcast_to(f(X, Y, Z), (len(ax[0]), len(ax[1]), len(ax[2]))), dtype=np.float32, order='C')
    v, fc, n, _ = measure.marching_cubes(vol, 0.0, spacing=hs)
    v += np.array([ax[0][0], ax[1][0], ax[2][0]], dtype=np.float32)
    a, b, c = v[fc[:, 0]], v[fc[:, 1]], v[fc[:, 2]]
    vol6 = np.einsum('ij,ij->i', a, np.cross(b, c)).sum()
    if vol6 < 0:
        fc = fc[:, ::-1].copy()
    nn = np.cross(b - a, c - a) * (1 if vol6 > 0 else -1)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, fc[:, k], nn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    return v, fc, vn, abs(vol6) / 6.0


def watertight(fc):
    """True if every edge is shared by exactly two faces."""
    e = np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]])
    e.sort(axis=1)
    key = e[:, 0].astype(np.int64) * (fc.max() + 1) + e[:, 1]
    _, cnt = np.unique(key, return_counts=True)
    return bool((cnt == 2).all())


def write_stl(path, v, fc):
    a, b, c = v[fc[:, 0]], v[fc[:, 1]], v[fc[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(fc), dtype=[('n', '<f4', 3), ('a', '<f4', 3), ('b', '<f4', 3), ('c', '<f4', 3), ('x', '<u2')])
    rec['n'], rec['a'], rec['b'], rec['c'] = n, a, b, c
    with open(path, 'wb') as fh:
        fh.write(b'marble run'.ljust(80, b' '))
        fh.write(struct.pack('<I', len(fc)))
        fh.write(rec.tobytes())
