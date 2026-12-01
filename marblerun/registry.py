"""Part generators and the registry that collects them.

A *generator* is a function decorated with @generator. It takes keyword
parameters and returns a Shape. Each parameter needs a default value and a type
annotation, optionally with help text via typing.Annotated:

    @generator(folder='risers', filename=lambda width, length, height: ...)
    def riser(width: Annotated[int, 'cells along X'] = 1, ...) -> Shape:
        '''One-line summary shown in `python -m marblerun list`.'''
        ...

Registering is all it takes: the generator then appears in `list`, and `make`
gets a subcommand for it with one --option per parameter. Supported parameter
types are int, float, str, bool and typing.Literal[...] (shown as choices).
"""
import inspect
import typing
from dataclasses import dataclass, field
from typing import Callable

BBox = tuple  # (x0, x1, y0, y1, z0, z1)


@dataclass
class Shape:
    """What a generator returns.

    sdf    f(X, Y, Z) -> signed distance (negative inside), in the part's design frame.
    bbox   region to sample: (x0, x1, y0, y1, z0, z1). Must contain the whole part.
    voxel  sampling step in mm: a number, or (hx, hy, hz). Smaller is finer and slower.
    info   optional layout data for tools such as the demo builder, e.g.
           sockets=[(x, y), ...], exit=(x, y), turn=degrees, drop=units.
    """
    sdf: Callable
    bbox: BBox
    voxel: object = 0.5
    info: dict = field(default_factory=dict)


@dataclass
class Param:
    name: str
    type: object      # int, float, str, bool, or a tuple of allowed values (Literal)
    default: object
    help: str = ''


@dataclass
class Generator:
    name: str
    func: Callable
    folder: str
    filename: Callable = None   # params -> file stem; defaults to name + changed params

    @property
    def summary(self):
        return (inspect.getdoc(self.func) or '').split('\n\n')[0].replace('\n', ' ')

    @property
    def doc(self):
        return inspect.getdoc(self.func) or ''

    @property
    def params(self):
        hints = typing.get_type_hints(self.func, include_extras=True)
        out = []
        for p in inspect.signature(self.func).parameters.values():
            t, hlp = hints.get(p.name, str), ''
            if typing.get_origin(t) is typing.Annotated:
                t, hlp = typing.get_args(t)[0], typing.get_args(t)[1]
            if typing.get_origin(t) is typing.Literal:
                t = typing.get_args(t)
            out.append(Param(p.name, t, p.default, hlp))
        return out

    def stem(self, **kw):
        """File name (without .stl) for these parameters."""
        full = {p.name: p.default for p in self.params}
        full.update(kw)
        if self.filename:
            return self.filename(**full)
        changed = [f'{k}{fmt(v)}' for k, v in full.items()
                   if v != next(p.default for p in self.params if p.name == k)]
        return '_'.join([self.name] + changed)

    def __call__(self, **kw) -> Shape:
        return self.func(**kw)


def fmt(x):
    """Compact number formatting for file names: 2.0 -> '2', 1.5 -> '1.5'."""
    return f'{x:g}' if isinstance(x, float) else str(x)


GENERATORS: dict = {}


def generator(folder, name=None, filename=None):
    """Register a part generator. `folder` is the stl/ subfolder its output goes to."""
    def deco(func):
        n = name or func.__name__
        if n in GENERATORS:
            raise ValueError(f'duplicate generator name {n!r}')
        GENERATORS[n] = Generator(n, func, folder, filename)
        return func
    return deco
