"""Run the command-line interface with `python -m is_it_slop`."""

import sys

from is_it_slop._is_it_slop_rust_bindings import cli_main

if __name__ == "__main__":
    # The CLI reads `sys.argv[0]` as its program name.
    sys.argv[0] = "is-it-slop"
    cli_main()
