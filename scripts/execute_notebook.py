#!/usr/bin/env python3
"""Execute a workflow notebook with its "change one line" settings overridden.

Workflow notebooks select what they run with plain assignments in their setup
cell (``field = "TS"``, ``HEMISPHERE = "NH"``). ``--set NAME=VALUE`` rewrites the
first uncommented ``NAME = ...`` line of the notebook to ``NAME = VALUE`` (VALUE
is a Python literal; a bare word is quoted), so batch jobs can run every field
without editing the committed notebook. The executed copy is written to
``--output``; the source notebook is left untouched.

Example::

    python scripts/execute_notebook.py jupyter/1d_atm_leadtime_prob_skill.ipynb \\
        --set field=PSL --output $SCRATCH/1d_atm_PSL.ipynb
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import nbformat


def _literal(value: str) -> str:
    try:
        ast.literal_eval(value)
        return value
    except (ValueError, SyntaxError):
        return repr(value)


def apply_overrides(notebook, overrides: dict[str, str]) -> None:
    """Rewrite the first uncommented assignment of each name; raise if one is missing."""
    remaining = dict(overrides)
    for cell in notebook.cells:
        if cell.cell_type != "code" or not remaining:
            continue
        lines = cell.source.splitlines()
        for i, line in enumerate(lines):
            for name in list(remaining):
                match = re.match(rf"^(\s*){re.escape(name)}\s*=(?!=)", line)
                if match:
                    lines[i] = f"{match.group(1)}{name} = {_literal(remaining.pop(name))}"
                    break
        cell.source = "\n".join(lines)
    if remaining:
        raise ValueError(f"No assignment found for {sorted(remaining)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--output", type=Path, required=True, help="Executed notebook to write")
    parser.add_argument("--timeout", type=int, default=7200, help="Per-cell timeout in seconds")
    parser.add_argument(
        "--startup-timeout", type=int, default=900,
        help="Kernel start-up timeout in seconds (busy shared file systems can take minutes)",
    )
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.overrides:
        name, sep, value = item.partition("=")
        if not sep or not name.isidentifier():
            parser.error(f"--set expects NAME=VALUE, got {item!r}")
        overrides[name] = value

    from nbconvert.preprocessors import ExecutePreprocessor

    notebook = nbformat.read(args.notebook, as_version=4)
    apply_overrides(notebook, overrides)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    executor = ExecutePreprocessor(
        timeout=args.timeout, startup_timeout=args.startup_timeout, kernel_name=args.kernel
    )
    try:
        executor.preprocess(notebook, {"metadata": {"path": str(args.notebook.resolve().parent)}})
    finally:
        nbformat.write(notebook, args.output)
    print(f"Executed {args.notebook} with {overrides or 'defaults'} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
