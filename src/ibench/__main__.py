"""Allow invoking `python3 -m ibench ...` directly without installation."""

from ibench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
