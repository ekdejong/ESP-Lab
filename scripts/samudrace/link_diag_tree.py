#!/usr/bin/env python3
"""Private S2D_DIAG_ROOT seeded with the team's caches: python link_diag_tree.py <out> [sources...]

Real directories, one symlink per readable team file. ESP-Lab writes caches to
a temporary file and ``os.replace``s it, which replaces a symlink rather than
writing through it; run the notebooks under ``ro_exec.sh`` as well so the
team tree is read-only even if something writes in place.
Use with ``ESP_LAB_TRUST_CACHE_SOURCES`` to reuse caches built from another
archive path.
"""

import os
import sys

TEAM = "/global/cfs/cdirs/e3sm/S2S2D/s2d_diag"
DEFAULT_SOURCES = ("JRA55_FOSIRL", "CESM-SMYLE", "observations", "NMME")
SKIP = (".lock", ".tmp", "Reanalysis")


def main(out, sources=DEFAULT_SOURCES):
    linked = unreadable = 0
    for source in sources:
        for directory, _, files in os.walk(os.path.join(TEAM, source)):
            target_dir = out + directory[len(TEAM):]
            os.makedirs(target_dir, exist_ok=True)
            for name in files:
                if any(token in name for token in SKIP):
                    continue
                path = os.path.join(directory, name)
                if not os.access(path, os.R_OK):
                    unreadable += 1
                    continue
                link = os.path.join(target_dir, name)
                if not os.path.lexists(link):
                    os.symlink(path, link)
                    linked += 1
    print(f"linked {linked} files, skipped {unreadable} unreadable")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], tuple(sys.argv[2:]) or DEFAULT_SOURCES)
