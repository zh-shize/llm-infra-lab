"""
pytest configuration: make the scripts under test importable.
"""

import os
import sys

_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))

for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
