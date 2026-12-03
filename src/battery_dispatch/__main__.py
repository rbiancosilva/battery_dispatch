"""Allow running the package via `python -m battery_dispatch`."""

from battery_dispatch.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
