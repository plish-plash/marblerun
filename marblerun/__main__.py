"""Command line for the marble run generator. Run from the project folder:

    python -m marblerun list                         # generators, their options, and the standard set
    python -m marblerun build                        # every standard part into stl/<folder>/
    python -m marblerun build track "riser_1x2_*"    # a folder, names or wildcard patterns
    python -m marblerun make riser --width 2 --length 3 --height 5
    python -m marblerun make track_straight --length 3 --drop 2
    python -m marblerun make riser --help            # options for one generator
    python -m marblerun check                        # every check, PASS/FAIL (exit status 1 on failure)
    python -m marblerun check vortex switch          # named groups; suites: tracks, lift (--list for all)
    python -m marblerun render                       # regenerate every image in images/
    python -m marblerun render mechanisms            # one set: demo, base, track, features, mechanisms, lift
    python -m marblerun render part switch --cut y>56   # quick look at a part or assembly (cache/preview_*.png)
    python -m marblerun probe thin switch_tile       # features thinner than 1.2 mm
    python -m marblerun probe floor vortex_funnel    # per cell, how high the underside could go
    python -m marblerun probe ball vortex_funnel --seed 0,2,71.4   # where a released ball gets to
"""
import argparse
import sys

from . import GENERATORS, CATALOG, STL_DIR, build_catalog, make
from .registry import fmt


def _voxel(s):
    v = tuple(float(x) for x in s.split(','))
    if len(v) == 1:
        return v[0]
    if len(v) == 3:
        return v
    raise argparse.ArgumentTypeError('voxel is one number or three comma-separated numbers')


def _add_make(sub):
    p = sub.add_parser('make', help='generate one part with custom parameters',
                       description='Generate one part with custom parameters. The file goes to '
                                   'stl/<folder>/ and is named after the parameters unless --name is given.')
    gens = p.add_subparsers(dest='generator', metavar='GENERATOR', required=True)
    for g in GENERATORS.values():
        gp = gens.add_parser(g.name, help=g.summary, description=g.doc,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
        for prm in g.params:
            flag = '--' + prm.name.replace('_', '-')
            hlp = f'{prm.help} (default: {fmt(prm.default)})'
            if prm.type is bool:
                gp.add_argument(flag, dest=prm.name, action=argparse.BooleanOptionalAction,
                                default=prm.default, help=hlp)
            elif isinstance(prm.type, tuple):
                gp.add_argument(flag, dest=prm.name, choices=prm.type, default=prm.default, help=hlp)
            else:
                gp.add_argument(flag, dest=prm.name, type=prm.type, default=prm.default, help=hlp,
                                metavar=prm.type.__name__.upper())
        gp.add_argument('--name', help='file name without .stl (default: from the parameters)')
        gp.add_argument('--out', default=STL_DIR, help='output root; the folder is added (default: stl/)')
        gp.add_argument('--voxel', type=_voxel,
                        help='mesh resolution in mm, e.g. 0.4 or 0.6,0.6,0.5 (default: per part). '
                             'Smaller is smoother but slower and uses more memory.')


def cmd_list():
    by_folder = {}
    for g in GENERATORS.values():
        by_folder.setdefault(g.folder, []).append(g)
    print('GENERATORS  (python -m marblerun make <generator> [options])\n')
    for folder, gens in by_folder.items():
        print(f'{folder}/')
        for g in gens:
            opts = ' '.join(f'--{p.name.replace("_", "-")}/--no-{p.name.replace("_", "-")}' if p.type is bool
                            else f'--{p.name.replace("_", "-")} {fmt(p.default)}' for p in g.params)
            print(f'  {g.name:16s} {g.summary}')
            if opts:
                print(f'  {"":16s} options: {opts}')
        print()
    print('STANDARD SET  (python -m marblerun build)\n')
    for name, gen, params in CATALOG:
        args = ', '.join(f'{k}={fmt(v)}' for k, v in params.items())
        print(f'  {GENERATORS[gen].folder + "/" + name:32s} {gen}({args})')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m marblerun', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', metavar='COMMAND', required=True)
    sub.add_parser('list', help='list generators, their options and the standard set')
    b = sub.add_parser('build', help='build the standard set (or part of it)')
    b.add_argument('names', nargs='*', help='file names, wildcard patterns or folder names (default: all)')
    b.add_argument('--out', default=STL_DIR, help='output root (default: stl/)')
    _add_make(sub)
    c = sub.add_parser('check', help='run geometry checks (PASS/FAIL; exit status 1 on failure)')
    c.add_argument('names', nargs='*', help='suites (tracks, lift) or groups such as vortex, switch (default: all)')
    c.add_argument('-v', '--verbose', action='store_true', help='show step-by-step progress and timings')
    c.add_argument('--list', action='store_true', help='list the check groups and exit')
    r = sub.add_parser('render', help='render preview images',
                       description='Regenerate images/ (all, or one set), or "render part NAME" for a quick '
                                   'look at one part or assembly, written to cache/preview_NAME.png.')
    r.add_argument('which', nargs='?', default='all',
                   choices=['all', 'demo', 'base', 'track', 'features', 'mechanisms', 'lift', 'part'],
                   help='one image set (default: all of images/), or part')
    r.add_argument('name', nargs='?', help='with part: a catalog part or an assembly (switch, tipper, lift, ...)')
    r.add_argument('--az', type=float, default=-50, help='view azimuth, degrees (default -50)')
    r.add_argument('--el', type=float, default=35, help='view elevation, degrees; negative looks from below (default 35)')
    r.add_argument('--cut', help='keep one side of a plane for a section, e.g. y>0 or x<40')
    r.add_argument('--q', type=float, help='assembly motion parameter (default: rest position)')
    r.add_argument('--out', help='output PNG path (default: cache/preview_NAME.png)')
    pr = sub.add_parser('probe', help='inspect one part or assembly',
                        description='thin: features thinner than --min mm. floor: per cell, the top of the bottom '
                                    'solid layer (how far the underside could be raised). ball: where a ball '
                                    'released at --seed gets to, band by band along Y.')
    pr.add_argument('mode', choices=['thin', 'floor', 'ball'])
    pr.add_argument('name', help='a catalog part or an assembly (switch, tipper, ...)')
    pr.add_argument('--min', type=float, default=1.2, help='thin: minimum thickness, mm (default 1.2)')
    pr.add_argument('--seed', help='ball: release point x,y,z')
    pr.add_argument('--q', type=float, help='assembly motion parameter (default: rest position)')
    a = ap.parse_args(argv)

    if a.cmd == 'list':
        cmd_list()
    elif a.cmd == 'build':
        n = build_catalog(a.names, a.out)
        print(f'{n} parts written')
    elif a.cmd == 'make':
        params = {p.name: getattr(a, p.name) for p in GENERATORS[a.generator].params}
        try:
            make(a.generator, name=a.name, out=a.out, voxel=a.voxel, **params)
        except ValueError as e:
            sys.exit(f'error: {e}')
    elif a.cmd == 'check':
        from . import checks
        if a.list:
            checks.groups_for([])
            for suite, groups in checks.SUITES.items():
                print(f'{suite}: {" ".join(groups)}')
            return
        try:
            ok = checks.run_checks(a.names, a.verbose)
        except KeyError as e:
            sys.exit(f'error: {e.args[0]}')
        sys.exit(0 if ok else 1)
    elif a.cmd == 'render':
        from . import render
        if a.which == 'part':
            if not a.name:
                sys.exit('error: render part needs a part or assembly name')
            render.preview(a.name, az=a.az, el=a.el, cut=a.cut, q=a.q, out=a.out)
        else:
            render.images(a.which)
    elif a.cmd == 'probe':
        from . import probe
        try:
            if a.mode == 'thin':
                probe.thin(a.name, a.min, q=a.q)
            elif a.mode == 'floor':
                probe.floor(a.name)
            else:
                if not a.seed:
                    sys.exit('error: probe ball needs --seed x,y,z')
                probe.ball(a.name, tuple(float(v) for v in a.seed.split(',')), q=a.q)
        except KeyError as e:
            sys.exit(f'error: {e.args[0]}')


if __name__ == '__main__':
    main()
