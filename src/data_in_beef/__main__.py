"""Entry point for ``python -m data_in_beef``."""

from data_in_beef.cli import main

# Worker processes are started with "spawn", which imports this module again under
# another name; the guard keeps them from running the command line a second time.
if __name__ == "__main__":
    raise SystemExit(main())
