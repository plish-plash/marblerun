"""Geometry checks. They need scipy as well as numpy.

    python -m marblerun check                  # everything
    python -m marblerun check tracks           # every ball-clearance and moving-part check (clearance.py)
    python -m marblerun check lift             # lift fit and screw simulation (lift_sim.py)
    python -m marblerun check vortex switch    # just the named groups
    python -m marblerun check --list           # the group names

Each check states what it expects and prints PASS or FAIL with the measured
value. The command exits with status 1 if anything fails.

A check is a function decorated with @check('group'). It returns a list of
Result objects (or yields them).
"""
import time
from dataclasses import dataclass

CHECKS = {}          # group -> list of check functions, in registration order
SUITES = {}          # suite name ('tracks', 'lift') -> list of groups


@dataclass
class Result:
    name: str
    ok: bool
    detail: str = ''


def check(group, suite):
    """Register a check function under a group (part name) and a suite."""
    def deco(fn):
        CHECKS.setdefault(group, []).append(fn)
        groups = SUITES.setdefault(suite, [])
        if group not in groups:
            groups.append(group)
        return fn
    return deco


def _load():
    from . import clearance, lift_sim  # noqa: F401  (registers the checks)


def groups_for(names):
    """Expand suite names and group names into a list of groups."""
    _load()
    if not names:
        return [g for gs in SUITES.values() for g in gs]
    out = []
    for n in names:
        if n in SUITES:
            out += SUITES[n]
        elif n in CHECKS:
            out.append(n)
        else:
            raise KeyError(f'unknown check {n!r}; groups: {", ".join(CHECKS)}; suites: {", ".join(SUITES)}')
    return list(dict.fromkeys(out))


def run_checks(names=(), verbose=False):
    """Run the named checks; print PASS/FAIL lines and a summary. Returns True if all passed."""
    results = []
    for g in groups_for(names):
        for fn in CHECKS[g]:
            t0 = time.time()
            for r in fn(verbose) or []:
                results.append(r)
                print(f'{"PASS" if r.ok else "FAIL"}  {g + ": " + r.name:46s} {r.detail}', flush=True)
            if verbose:
                print(f'      ({fn.__name__}: {time.time() - t0:.0f} s)', flush=True)
    bad = [r for r in results if not r.ok]
    print(f'\n{len(results) - len(bad)} passed, {len(bad)} failed')
    return not bad
