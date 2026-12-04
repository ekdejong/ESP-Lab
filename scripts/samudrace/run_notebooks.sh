#!/bin/bash
# Run workflow notebooks of a SamudrACE run copy in parallel on one node, under ro_exec.sh.
#   bash run_notebooks.sh <tag> <max parallel> <spec> ...
#   spec = notebook-prefix[:NAME=VALUE[:NAME=VALUE]], e.g. 1a_atm:field=TS 3b:sst_index=IOD:tel_var=PRECT
# Environment (defaults under $PSCRATCH/esp-lab-output):
#   RUN_TREE   run copy made by prepare_run_tree.py        OUT   executed notebooks and logs (<OUT>/<tag>/)
#   ESP_LAB_S2D_DIAG_ROOT, ESP_LAB_RAW_MODEL_ROOT, ESP_LAB_FIGURE_ROOT, ESP_LAB_TRUST_CACHE_SOURCES
#   CELL_TIMEOUT  per-cell timeout (s, default 7200)
set -u
BASE=${PSCRATCH:?}/esp-lab-output
RUN_TREE=${RUN_TREE:-$BASE/run/esp-lab}
OUT=${OUT:-$BASE/nbout}
EPY=${EPY:-/global/common/software/e3sm/zhan391/e3sm_analysis}
RO=$(dirname "$(readlink -f "$0")")/ro_exec.sh

export ESP_LAB_S2D_DIAG_ROOT=${ESP_LAB_S2D_DIAG_ROOT:-$BASE/s2d_diag}
export ESP_LAB_RAW_MODEL_ROOT=${ESP_LAB_RAW_MODEL_ROOT:-$BASE/archive/e3sm_grid}
export ESP_LAB_FIGURE_ROOT=${ESP_LAB_FIGURE_ROOT:-$BASE/samudrace-s2d/figures}
export ESP_LAB_TRUST_CACHE_SOURCES=${ESP_LAB_TRUST_CACHE_SOURCES:-JRA55_FOSIRL,CESM-SMYLE,NMME}
export PATH=$EPY/bin:$PATH PYTHONPATH=$RUN_TREE PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PROJ_DATA=$EPY/share/proj PROJ_LIB=$EPY/share/proj ESMFMKFILE=$EPY/lib/esmf.mk
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export RUN_TREE OUT RO CELL_TIMEOUT=${CELL_TIMEOUT:-7200}

tag=$1; par=$2; shift 2
mkdir -p "$OUT/$tag" "$ESP_LAB_FIGURE_ROOT"
one() {
    local spec=$1 tag=$2 name nb t rc
    IFS=: read -ra parts <<< "$spec"
    nb=$(ls "$RUN_TREE"/jupyter/"${parts[0]}"_*.ipynb | head -1)
    name=$(echo "$spec" | tr ':=/ ,' '_____')
    local sets=()
    for kv in "${parts[@]:1}"; do sets+=(--set "$kv"); done
    export JUPYTER_RUNTIME_DIR=/tmp/jrt_$name MPLCONFIGDIR=/tmp/mpl_$name DASK_TEMPORARY_DIRECTORY=/tmp/dask_$name IPYTHONDIR=/tmp/ipy_$name
    mkdir -p "$JUPYTER_RUNTIME_DIR" "$MPLCONFIGDIR" "$DASK_TEMPORARY_DIRECTORY"
    t=$(date +%s)
    "$RO" python "$RUN_TREE/scripts/execute_notebook.py" "$nb" "${sets[@]}" \
        --output "$OUT/$tag/$name.ipynb" --timeout "$CELL_TIMEOUT" > "$OUT/$tag/$name.log" 2>&1
    rc=$?
    echo "$(date +%T) rc=$rc $(( $(date +%s) - t ))s $spec"
    [ $rc = 0 ] || tail -5 "$OUT/$tag/$name.log" | cut -c1-300
}
export -f one
echo "start $(date) $(hostname) tag=$tag par=$par: $*"
printf '%s\n' "$@" | xargs -P "$par" -I{} bash -c 'one "$1" "$2"' _ {} "$tag"
echo "done $(date)"
