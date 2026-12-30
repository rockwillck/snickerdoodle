"""Allow `python -m snickerdoodle ...` invocation."""
from snickerdoodle.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
