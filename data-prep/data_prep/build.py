"""Build the data files consumed by the dustmaps-api service."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import bayestar, csfd, sfd

# Named as in the server's DUSTMAPS_MAPS variable.
BUILDERS = {
    "csfd": csfd.build,
    "sfd": sfd.build,
    "bayestar2019": bayestar.build,
}


def parse_maps(value: str) -> list[str]:
    """Parse a comma-separated list of map names; empty selects every map."""
    if not value.strip():
        return list(BUILDERS)
    names = [name.strip() for name in value.split(",")]
    for name in names:
        if name not in BUILDERS:
            raise argparse.ArgumentTypeError(
                f"unknown map {name!r}, expected a comma-separated list of: "
                + ", ".join(BUILDERS)
            )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output data directory")
    parser.add_argument(
        "--maps",
        type=parse_maps,
        default="",
        help="comma-separated maps to build, every map if empty",
    )
    args = parser.parse_args()

    for name in args.maps:
        BUILDERS[name](args.out)
        print(f"ready: {name}")


if __name__ == "__main__":
    main()
