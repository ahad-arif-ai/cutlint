"""Allow running cutlint via `python -m cutlint`."""

import sys

from cutlint.cli import main

if __name__ == "__main__":
    sys.exit(main())
