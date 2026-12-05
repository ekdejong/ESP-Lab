#!/usr/bin/env python3
"""Make a SamudrACE run copy of this checkout: E3SM-FOSIRL vs SamudrACE vs CESM-SMYLE.

Every workflow notebook and module compares E3SM-FOSIRL with a second E3SM case
(E3SM-Reanalysis) and CESM-SMYLE. This script copies the checkout and puts
SamudrACE in the second case's place everywhere, so every figure keeps its
layout, and the case-difference figures (``*_DIFFERENCE_CONTROL``) become
SamudrACE minus E3SM-FOSIRL. Scoring code is not changed; the committed
notebooks stay as they are, so upstream updates merge cleanly.

Options:

``--common-grid {e3sm,samudrace}``
    Grid the archive was written on by ``scripts/convert_samudrace_archive.py``.
    ``samudrace`` reads ``180x360_gaussian`` files and skips the MPAS OHC
    conversion (the converter stored OHC700 in J m-2 on that grid).
``--analysis-grid DEG``
    Common analysis grid of the skill maps (default 5; 1 for 1x1 degree).
    Diagnostics that fix their own grid (indices, modes, sample-size checks)
    are unchanged.

Run the copy with ``ESP_LAB_RAW_MODEL_ROOT=<archive>``,
``ESP_LAB_S2D_DIAG_ROOT=<diag>`` and ``ESP_LAB_FIGURE_ROOT=<figures>``.

Example::

    python scripts/samudrace/prepare_run_tree.py $PSCRATCH/esp-lab-output/run/esp-lab \\
        --archive-root $PSCRATCH/esp-lab-output/archive/e3sm_grid \\
        --diag-root $PSCRATCH/esp-lab-output/s2d_diag
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEAM_DIAG_ROOT = "/global/cfs/cdirs/e3sm/S2S2D/s2d_diag"
TEAM_RAW_ROOT = "/global/cfs/cdirs/e3sm/S2S2D/post_process"
REANALYSIS_PREFIX = "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_BruteForce"
CASE_KEY = "E3SM-SamudrACE"
CACHE_TAG = "SamudrACE"
DISPLAY_NAME = "SamudrACE"
PATCHED_GLOBS = ("jupyter/*.ipynb", "esp_lab/**/*.py", "workflows/**/*.py", "scripts/*.py")


def substitutions(args) -> list[tuple[str, str]]:
    subs = [
        (re.escape(REANALYSIS_PREFIX), args.case_prefix),
        (r"E3SMv3-Reanalysis", DISPLAY_NAME),
        (r"E3SM-(?:Reanalysis|BruteForce)", CASE_KEY),
        (r"(\\?[\"'])(?:Reanalysis|BruteForce)(\\?[\"'])", rf"\g<1>{CACHE_TAG}\g<2>"),
        (r"(\\?[\"'])Reanalysis_init", rf"\g<1>{CACHE_TAG}_init"),
        (r"(_CONTROL\s*=\s*\\?[\"'])" + re.escape(CASE_KEY), r"\g<1>E3SM-FOSIRL"),
        # SamudrACE has May/Nov starts only (the Reanalysis case also has Feb/Aug).
        (r"(\\?\"" + re.escape(CASE_KEY) + r"\\?\":\s*)\{2: range\(1980, 2016, 5\), 5: None, 8: range\(1980, 2016, 5\), 11: None\}",
         r"\g<1>{5: None, 11: None}"),
        # SamudrACE has no native MPAS output: compute ELI for every case from regridded TS.
        (r"(\\?\"eli_grid\\?\":\s*\\?\")native(\\?\")", r"\g<1>regridded\g<2>"),
        (r"(ELI_INPUT_GRID\s*=\s*\\?\")native(\\?\")", r"\g<1>regridded\g<2>"),
        # Also score SamudrACE against the E3SM ensemble (nRMSE normalized by EN00's sigma).
        (r"MODEL_REFERENCE_COMPARISON = None", lambda _: "MODEL_REFERENCE_COMPARISON = " + json.dumps({
            "test": CASE_KEY, "reference": "E3SM-FOSIRL",
            "test_tag": CACHE_TAG, "reference_tag": "JRA55_FOSIRL",
            "test_label": DISPLAY_NAME, "reference_label": "E3SMv3-FOSIRL",
            "sigma_member": args.sigma_member,
        }).replace('"', '\\"')),
        (re.escape(TEAM_DIAG_ROOT), str(args.diag_root)),
        (re.escape(TEAM_RAW_ROOT), str(args.archive_root)),
    ]
    if args.analysis_grid != 5.0:
        deg = repr(float(args.analysis_grid))
        subs += [
            (r"(\\?\"target_dlat\\?\":\s*)5\.0", rf"\g<1>{deg}"),
            (r"(\\?\"target_dlon\\?\":\s*)5\.0", rf"\g<1>{deg}"),
            (r"(grid_degrees:\s*float\s*=\s*)5\.0", rf"\g<1>{deg}"),
        ]
    if args.common_grid == "samudrace":
        subs += [
            (r"(\\?[\"'])180x360_aave(\\?[\"'])", r"\g<1>180x360_gaussian\g<2>"),
            # OHC700 is already J m-2 in a Gaussian-grid archive.
            (r"(\\?\"pre_regrid_convert\\?\":\s*)convert_mpas_ohc_to_jm2", r"\g<1>no_unit_conversion"),
            (r"return convert_mpas_ohc_to_jm2\(data\)", "return data"),
        ]
    return subs


def patch_text(text: str, subs) -> str:
    for pattern, replacement in subs:
        text = re.sub(pattern, replacement, text)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="run copy to (re)create")
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--diag-root", type=Path, required=True)
    parser.add_argument("--case-prefix", default="SamudrACE_A-B4e3-S")
    parser.add_argument("--common-grid", choices=("e3sm", "samudrace"), default="e3sm")
    parser.add_argument("--analysis-grid", type=float, default=5.0)
    parser.add_argument("--sigma-member", default="EN00",
                        help="E3SM member whose sigma normalizes nRMSE against E3SM")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if out == REPO or REPO in out.parents:
        parser.error("the run copy must be outside the checkout")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO, out, ignore=shutil.ignore_patterns(".git", "samudrace-eval", "__pycache__", "*.egg-info"))

    subs = substitutions(args)
    changed = 0
    for pattern in PATCHED_GLOBS:
        for path in out.glob(pattern):
            text = original = path.read_text()
            text = patch_text(text, subs)
            if path.suffix == ".ipynb":
                notebook = json.loads(text)
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        cell["outputs"], cell["execution_count"] = [], None
                text = json.dumps(notebook, indent=1) + "\n"
            if text != original:
                path.write_text(text)
                changed += 1
    (out / "SAMUDRACE_RUN_TREE.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=1) + "\n")
    print(f"Run copy {out}: {changed} files patched")


if __name__ == "__main__":
    main()
