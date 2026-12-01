"""Part generators, one module per stl/ subfolder.

Importing this package registers every generator. A new module needs adding
to the import list below.
"""
from . import base, risers, track, features, mechanisms, lift  # noqa: F401
