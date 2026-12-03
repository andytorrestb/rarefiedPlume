#!/bin/bash
#PBS -S /bin/bash
#PBS -q normalq
#PBS -l walltime=24:00:00
#PBS -l nodes=1:ppn=16
#PBS -N unigas-fields
#
# Pack EVERY time step of every uniGas case, one .tar.gz per step plus the
# mesh once per case, for downloading and opening in ParaView. Submit from cases/:
#
#     msub packFields.sh                       # pack into ~/unigas-fields
#     msub -v DRYRUN=1 packFields.sh           # list what it would do + total size, write nothing
#     msub -v DEST=/home2/torresfa/other packFields.sh
#   or queue it through the sweep submitter:
#     echo "$PWD packFields.sh" > cai2012-unigas/sweep/extra/fields.job
#
# For each <family>/Cases/<case> of cai2012-unigas and plate-unigas:
#
#     $DEST/<family>/<case>/<case>_mesh.tar.gz    constant/, system/, <case>.foam
#     $DEST/<family>/<case>/<case>_t<time>.tar.gz <time>/ without lagrangian/
#
#   every archive unpacks to <case>/, so extracting all of a case's archives
#   into one folder gives a case ParaView opens with every time step.
#
#   - <time> = every numeric directory in the case root (0 included; never
#     processor*). Skipped: a case with no time dirs, a case with only 0
#     (Allmesh may still re-mesh it), a case with REBALANCE_FAILED.
#   - a step whose processor0/<t> holds fields the root <t> lacks is a partial
#     reconstruction: skipped this run, counted as inprogress
#   - an archive that already exists is skipped; the mesh is packed once
#   - a step (or constant/ for the mesh) with any file modified in the last
#     SETTLE_MIN minutes (default 30) is still being written: skipped this
#     run, counted as inprogress, picked up by the next run
#   - archives are written as .partial and renamed when complete; a run cut off
#     by the walltime just resumes when submitted again
#   - a failing step warns, the rest continue, the job exits 1 at the end
#   - each real run appends one line to $DEST/pack.log
#   - old latest-only archives ($DEST/<family>/<case>_t*.tar.gz) are left
#     alone; a NOTE says they can be deleted by hand
#
# Writes only under $DEST. Results files are synced separately (syncResults.sh).
# Locally (tests): SRC_ROOT=... DEST=... SETTLE_MIN=0 bash packFields.sh
set -eo pipefail
on_err='status=$?; printf "FAILED: exit=%d line=%d command=%s\n" "$status" "$LINENO" "$BASH_COMMAND" >&2; exit "$status"'
trap "$on_err" ERR

FAMILIES=(cai2012-unigas plate-unigas)

if [ -z "${SRC_ROOT:-}" ]; then
    if [ -n "${PBS_O_WORKDIR:-}" ]; then SRC_ROOT=$PBS_O_WORKDIR
    else SRC_ROOT=$(cd "$(dirname "$0")" && pwd); fi
fi
if [ ! -d "$SRC_ROOT/${FAMILIES[0]}" ] && [ -d "$SRC_ROOT/cases/${FAMILIES[0]}" ]; then
    SRC_ROOT=$SRC_ROOT/cases
fi
DEST=${DEST:-$HOME/unigas-fields}
DRYRUN=${DRYRUN:-0}
SETTLE_MIN=${SETTLE_MIN:-30}
NP=${PBS_NP:-4}

[ "$DRYRUN" = 1 ] && echo "DRY RUN: nothing will be written"
echo "source: $SRC_ROOT"
echo "dest:   $DEST"

time_dirs() {   # case dir -> every numeric time dir name, numerically sorted
    find "$1" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
        | grep -E '^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$' | sort -g || true
}

settled() {     # dir -> 0 when nothing in it changed in the last SETTLE_MIN minutes
    [ "$SETTLE_MIN" = 0 ] && return 0
    [ -z "$(find "$1" -newermt "-${SETTLE_MIN} minutes" -print -quit 2>/dev/null)" ]
}

complete() {    # case time -> 0 unless processor0/<t> holds entries the root <t> lacks
    local p=$1/processor0/$2 n
    [ -d "$p" ] || return 0
    for n in "$p"/*; do
        n=$(basename "$n")
        [ "$n" = lagrangian ] || [ "$n" = '*' ] || [ -e "$1/$2/$n" ] || return 1
    done
    return 0
}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

found=0; errors=0; archived=0; skipped=0; inprogress=0; bytes=0; dry_bytes=0

# pack KEY OUTFILE TAR_ARGS... : tar | pigz into OUTFILE via .partial
pack() {
    local key=$1 file=$2; shift 2
    rm -f "$file.partial"
    set +e; trap - ERR   # this pipeline's failure is handled here
    tar "$@" 2>"$TMP/tar.err" | pigz -p "$NP" > "$file.partial"
    local st=("${PIPESTATUS[@]}")
    set -e; trap "$on_err" ERR
    if [ "${st[0]}" -ne 0 ] || [ "${st[1]}" -ne 0 ]; then
        printf 'WARNING: %s: %s: tar exit %s, pigz exit %s: %s\n' "$key" "$(basename "$file")" \
            "${st[0]}" "${st[1]}" "$(head -c 300 "$TMP/tar.err" | tr '\n' ' ')" >&2
        rm -f "$file.partial"; errors=$((errors + 1)); return 0
    fi
    mv "$file.partial" "$file"
    local sz; sz=$(stat -c %s "$file"); bytes=$((bytes + sz))
    archived=$((archived + 1))
    echo "$key: archived $(basename "$file") ($sz bytes)"
}

# would KEY FILE PATHS... : dry-run line with the source size (lagrangian excluded)
would() {
    local key=$1 file=$2; shift 2
    local b; b=$(du -scb --exclude=lagrangian "$@" 2>/dev/null | tail -n 1 | cut -f1)
    dry_bytes=$((dry_bytes + ${b:-0}))
    echo "$key: would pack $(basename "$file") ($(numfmt --to=iec "${b:-0}"))"
}

for fam in "${FAMILIES[@]}"; do
    if [ ! -d "$SRC_ROOT/$fam" ]; then
        printf 'WARNING: %s not found under %s, skipped\n' "$fam" "$SRC_ROOT" >&2
        continue
    fi
    found=$((found + 1))
    nold=0
    [ -d "$DEST/$fam" ] && nold=$(find "$DEST/$fam" -maxdepth 1 -type f -name '*_t*.tar.gz' | wc -l)
    [ "$nold" -gt 0 ] && echo "NOTE: $nold old latest-only archive(s) in $DEST/$fam/ duplicate the new layout; delete by hand when satisfied"
    cases=$SRC_ROOT/$fam/Cases
    for case in "$cases"/*/; do
        [ -d "$case" ] || continue
        case=${case%/}; name=$(basename "$case"); key=$fam/$name
        mapfile -t times < <(time_dirs "$case")
        if [ "${#times[@]}" -eq 0 ]; then
            echo "$key: no time directories, skipped"; continue
        fi
        if [ -e "$case/REBALANCE_FAILED" ]; then   # may hold a partial reconstruction
            echo "$key: REBALANCE_FAILED present, skipped"; continue
        fi
        if [ "${times[*]}" = 0 ]; then   # Allmesh may still re-mesh / re-init 0/
            echo "$key: no results yet, skipped"; continue
        fi
        out=$DEST/$fam/$name
        [ "$DRYRUN" = 1 ] || mkdir -p "$out"

        # mesh, once per case
        file=$out/${name}_mesh.tar.gz
        if [ -f "$file" ]; then
            skipped=$((skipped + 1))
        elif ! settled "$case/constant"; then
            echo "$key: mesh in progress, skipped this run"; inprogress=$((inprogress + 1))
        elif [ "$DRYRUN" = 1 ]; then
            would "$key" "$file" "$case/constant" "$case/system"
        else
            mkdir -p "$TMP/$name"; : > "$TMP/$name/$name.foam"
            pack "$key" "$file" -C "$cases" -cf - "$name/constant" "$name/system" \
                -C "$TMP" "$name/$name.foam"
        fi

        # every time step
        for t in "${times[@]}"; do
            file=$out/${name}_t${t}.tar.gz
            if [ -f "$file" ]; then
                skipped=$((skipped + 1))
            elif ! settled "$case/$t"; then
                echo "$key: $t in progress, skipped this run"; inprogress=$((inprogress + 1))
            elif ! complete "$case" "$t"; then
                echo "$key: $t incomplete (fewer fields than processor0/$t), skipped this run"
                inprogress=$((inprogress + 1))
            elif [ "$DRYRUN" = 1 ]; then
                would "$key" "$file" "$case/$t"
            else
                pack "$key" "$file" -C "$cases" -cf - --exclude="$name/$t/lagrangian" "$name/$t"
            fi
        done
    done
done

if [ "$found" -eq 0 ]; then
    printf 'FAILED: no family found under %s\n' "$SRC_ROOT" >&2
    exit 1
fi
if [ "$DRYRUN" = 1 ]; then
    echo "dry-run total: $(numfmt --to=iec "$dry_bytes") uncompressed (skipped=$skipped inprogress=$inprogress)"
else
    mkdir -p "$DEST"
    printf '%s job=%s archived=%d skipped=%d inprogress=%d bytes=%d\n' "$(date -Iseconds)" \
        "${PBS_JOBID:-local}" "$archived" "$skipped" "$inprogress" "$bytes" >> "$DEST/pack.log"
fi
echo "total: archived=$archived skipped=$skipped inprogress=$inprogress bytes=$bytes"
if [ "$errors" -gt 0 ]; then
    printf 'FAILED: %d archive(s) could not be packed, see warnings above\n' "$errors" >&2
    exit 1
fi
