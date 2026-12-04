#!/usr/bin/env python3
"""Build an E3SM-layout archive containing SamudrACE and an E3SM reference case.

The ESP-Lab E3SM loaders read every case from one ``data_dir``. This script
builds such a directory so that SamudrACE is just one more case:

``--common-grid e3sm`` (default)
    SamudrACE is conservatively remapped onto the E3SM ``180x360_aave`` grid,
    and the E3SM case directories are symlinked in unchanged.
``--common-grid samudrace``
    SamudrACE is written on its native Gaussian grid (grid directory
    ``180x360_gaussian``), and the requested E3SM fields are conservatively
    remapped onto it. Notebooks must then use ``grid="180x360_gaussian"``; the
    stored OHC700 is already in J m-2 on this grid.

Members from a separate run of one start (e.g. EN01-EN03 of 2011-05) are added
without touching the others with ``--source-root <run root> --starts 201105
--members 1 2 3 --overwrite --skip-e3sm``.

Example (one CPU node)::

    python scripts/convert_samudrace_archive.py \\
        --source-root /pscratch/.../s2d/hc/A-B4e3-S \\
        --out-root $PSCRATCH/esp-lab-output/archive/e3sm_grid --workers 32
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from esp_lab import data_access_samudrace as sa  # noqa: E402
from esp_lab import env_paths  # noqa: E402

DEFAULT_SOURCE = (
    "/pscratch/sd/m/mahf708/ace/configs/experiments/2026-10-30-e3sm-hist-v2026.10.0/"
    "runs/s2d/hc/A-B4e3-S"
)
DEFAULT_PHIS = (
    "/pscratch/sd/e/edejong/samudrace/e3smv3-lr-hist-samudrace/forcing_data/"
    "atmosphere-forcing-1980.nc"
)
DEFAULT_E3SM_PREFIX = "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL"


def _convert_one(args, year, month):
    phis = sa.load_phis(args.phis_file)
    paths = sa.convert_start(
        args.source_root, args.out_root, args.case_prefix, year, month,
        grid=args.common_grid, fields=args.fields, phis=phis, overwrite=args.overwrite,
        members=args.members, fill_missing=args.members is None,
    )
    return f"SamudrACE {year}{month:02d}: {len(paths)} files"


def _regrid_e3sm_one(args, case_dir: Path):
    count = 0
    out_case = Path(args.out_root) / case_dir.name
    for member_dir in sorted(case_dir.glob("EN[0-9][0-9]")):
        for field in args.fields:
            realm = sa.FIELDS[field].realm
            src_dir = member_dir / "post" / realm / sa.GRID_DIRNAME["e3sm"] / "ts" / "monthly" / "2yr"
            for src in sorted(src_dir.glob(f"{field}_[0-9]*_[0-9]*.nc")):
                dst = (out_case / member_dir.name / "post" / realm / sa.GRID_DIRNAME["samudrace"]
                       / "ts" / "monthly" / "2yr" / src.name)
                if dst.is_file() and not args.overwrite:
                    continue
                sa.regrid_e3sm_file(src, dst, field)
                count += 1
    return f"E3SM {case_dir.name}: {count} files"


def _link_e3sm_cases(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    linked = 0
    for case_dir in sorted(Path(args.e3sm_root).glob(f"{args.e3sm_prefix}_[0-9]*")):
        link = out_root / case_dir.name
        if link.is_symlink() or link.exists():
            continue
        link.symlink_to(case_dir, target_is_directory=True)
        linked += 1
    print(f"Linked {linked} E3SM case directories into {out_root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", default=DEFAULT_SOURCE, help="SamudrACE run root with <YYYYMM>/ dirs")
    parser.add_argument("--out-root", required=True, help="archive root (the notebooks' E3SM data_dir)")
    parser.add_argument("--case-prefix", default="SamudrACE_A-B4e3-S")
    parser.add_argument("--common-grid", choices=sa.COMMON_GRIDS, default="e3sm")
    parser.add_argument("--fields", nargs="+", default=list(sa.DEFAULT_FIELDS), choices=list(sa.FIELDS))
    parser.add_argument("--phis-file", default=DEFAULT_PHIS, help="file with PHIS on the SamudrACE grid")
    parser.add_argument("--e3sm-root", default=str(env_paths.raw_model_root()))
    parser.add_argument("--e3sm-prefix", default=DEFAULT_E3SM_PREFIX)
    parser.add_argument("--starts", nargs="*", help="YYYYMM starts (default: all available)")
    parser.add_argument(
        "--members", type=int, nargs="+",
        help="E3SM member of each sample (default: from the IC file); with this, other members are left as they are",
    )
    parser.add_argument("--skip-e3sm", action="store_true", help="do not link/regrid the E3SM case")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    starts = sa.available_starts(args.source_root)
    if args.starts:
        wanted = {(int(s[:4]), int(s[4:])) for s in args.starts}
        missing = wanted - set(starts)
        if missing:
            parser.error(f"starts not available: {sorted(missing)}")
        starts = sorted(wanted)
    print(f"{len(starts)} SamudrACE starts -> {args.out_root} (common grid: {args.common_grid})")

    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs += [pool.submit(_convert_one, args, y, m) for y, m in starts]
        if not args.skip_e3sm and args.common_grid == "samudrace":
            cases = sorted(Path(args.e3sm_root).glob(f"{args.e3sm_prefix}_[0-9]*"))
            jobs += [pool.submit(_regrid_e3sm_one, args, case) for case in cases]
        failures = 0
        for future in as_completed(jobs):
            try:
                print(future.result(), flush=True)
            except Exception as exc:  # report every failure, then exit nonzero
                failures += 1
                print(f"FAILED: {exc!r}", flush=True)
    if not args.skip_e3sm and args.common_grid == "e3sm":
        _link_e3sm_cases(args)
    if failures:
        sys.exit(f"{failures} conversion jobs failed")


if __name__ == "__main__":
    main()
