"""Parametric generator for the modular marble run.

Every part is a signed-distance function (SDF) meshed with marching cubes.
It needs only numpy and scikit-image. The command line is in __main__.py
(`python -m marblerun --help`). From Python:

    import marblerun as mr
    mr.make('riser', width=2, length=3, height=5)        # writes stl/risers/riser_2x3_5u.stl
    shape = mr.shape('track_straight', length=3, drop=2)  # Shape(sdf, bbox, voxel, info)
    mr.build_catalog()                                    # the whole standard set

Layout:
    config.py    system-wide dimensions (grid, marble, track section, fit)
    sdf.py       SDF primitives: boxes, pegs, sockets, channel profiles
    mesh.py      marching cubes and STL writing
    registry.py  Shape, the @generator decorator and the registry
    parts/       the generators, one module per stl/ subfolder
    catalog.py   the list of standard parts
    assemblies.py  parts posed together (mechanisms, lift, baseplates), shared by checks and renders
    checks/      geometry checks (lift simulation, ball clearance)
    render.py    preview images (demo loop, one image per part category, quick looks)
    probe.py     inspection: thin features, floor heights per cell, where a ball gets to
"""
import os
import time

import numpy as np

from . import parts  # noqa: F401  (registers the generators)
from .catalog import CATALOG
from .mesh import mesh, watertight, write_stl
from .registry import GENERATORS, Shape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_DIR = os.path.join(ROOT, 'stl')


def shape(generator, **params) -> Shape:
    """Run a generator and return its Shape (no meshing)."""
    if generator not in GENERATORS:
        raise KeyError(f'unknown generator {generator!r}; see `python -m marblerun list`')
    return GENERATORS[generator](**params)


def catalog_entry(name):
    """(file name, generator, params) for a standard part."""
    for entry in CATALOG:
        if entry[0] == name:
            return entry
    raise KeyError(f'{name!r} is not in the catalog')


def write_part(name, shp, folder, out=STL_DIR, voxel=None, quiet=False):
    """Mesh a Shape and write <out>/<folder>/<name>.stl. Returns the path.

    The mesh is moved so that its lowest point sits at z = 0 (on the print bed);
    X and Y keep the design frame.
    """
    t0 = time.time()
    v, fc, vn, vol = mesh(shp.sdf, shp.bbox, voxel or shp.voxel)
    d = os.path.join(out, folder)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'{name}.stl')
    vz = v.copy(); vz[:, 2] -= v[:, 2].min()
    write_stl(path, vz, fc)
    if not quiet:
        ext = v.max(0) - v.min(0)
        ok = 'watertight' if watertight(fc) else 'NOT WATERTIGHT'
        print(f'{folder + "/" + name:34s} {ext[0]:6.1f} x {ext[1]:6.1f} x {ext[2]:6.1f} mm  '
              f'{vol / 1000:6.1f} cm3  {len(fc):7d} tris  {ok}  ({time.time() - t0:.0f} s)', flush=True)
    return path


def make(generator, name=None, out=STL_DIR, voxel=None, **params):
    """Generate one part with custom parameters and write it to its folder."""
    g = GENERATORS[generator]
    return write_part(name or g.stem(**params), g(**params), g.folder, out, voxel)


def build_catalog(names=None, out=STL_DIR):
    """Build standard parts. names: file names or fnmatch patterns (default: all)."""
    import fnmatch
    entries = [e for e in CATALOG
               if not names or any(fnmatch.fnmatch(e[0], p) or GENERATORS[e[1]].folder == p for p in names)]
    if not entries:
        raise KeyError(f'nothing in the catalog matches {names}')
    for name, gen, params in entries:
        write_part(name, shape(gen, **params), GENERATORS[gen].folder, out)
    return len(entries)
