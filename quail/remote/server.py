"""The `quail-server` program: Quail Server, which the Rust module runs."""

import os
import sys

import _quail_native


def main() -> None:
    """Run Quail Server with the command line's arguments until it is stopped."""
    if sys.prefix != sys.base_prefix:
        os.environ["VIRTUAL_ENV"] = sys.prefix
    try:
        _quail_native.serve(sys.argv[1:])
    except ValueError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
