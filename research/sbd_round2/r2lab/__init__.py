"""Round 2 research library (PERSIST verification, optical-flow and gradual-transition features, segment evaluation).

Research-only: nothing in the application imports it. The round-1 library (research/sbd_improvement/sbdlab) is used
read-only through r2lab.paths, which is imported first so that sbdlab is importable from every module."""
from . import paths  # noqa: F401
