import os, sys
from pathlib import Path
import pytest

ROUND2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND2))
from r2lab import paths  # noqa: E402  (puts the read-only round-1 library on sys.path)

needs_data = pytest.mark.skipif(not os.environ.get("SBD_RESEARCH_DATA"), reason="SHOT200 research data not available (set SBD_RESEARCH_DATA)")
