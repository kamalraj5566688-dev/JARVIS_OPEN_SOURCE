"""Entry point: run J.A.R.V.I.S. without installing the package."""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from jarvis.main import main

if __name__ == '__main__':
    main()
