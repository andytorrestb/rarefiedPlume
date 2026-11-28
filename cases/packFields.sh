#!/bin/bash
#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=2:00:00
#PBS -l nodes=1:ppn=16
#PBS -N unigas-fields
#
# Pack the latest time step of every uniGas case into one .tar.gz per case,
# for downloading and opening in ParaView. Submit from cases/:
#
#     msub packFields.sh                       # pack into ~/unigas-fields
#     msub -v DRYRUN=1 packFields.sh           # list what it would do, write nothing
#     msub -v DEST=/home2/torresfa/other packFields.sh
#   or queue it through the sweep submitter:
#     echo "$PWD packFields.sh" > cai2012-unigas/sweep/extra/fields.job
#
# For each <family>/Cases/<case> of cai2012-unigas and plate-unigas:
#
#     $DEST/<family>/<case>_t<time>.tar.gz   unpacks to <case>/ with
#         <time>/ (without lagrangian/), constant/, system/, <case>.foam
#
#   - <time> = the largest numeric directory in the case root (not processor*);
#     a case still at 0 is skipped
#   - an archive that already exists for that case and time is skipped
#   - a newer time gives a new archive; the older <case>_t*.tar.gz then moves
#     to $DEST/_replaced/<YYYY-MM-DD_HHMM>/<family>/ (delete by hand when done)
#   - archives are written as .partial and renamed when complete
#   - a failing case warns, the rest continue, the job exits 1 at the end
#   - each real run appends one line to $DEST/pack.log
#
# Writes only under $DEST. Results files are synced separately (syncResults.sh).
# Locally (tests): SRC_ROOT=... DEST=... STAMP=... bash packFields.sh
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
STAMP=${STAMP:-$(date +%F_%H%M)}
DRYRUN=${DRYRUN:-0}
NP=${PBS_NP:-4}

[ "$DRYRUN" = 1 ] && echo "DRY RUN: nothing will be written"
echo "source: $SRC_ROOT"
echo "dest:   $DEST"

latest_time() {   # case dir -> largest numeric time dir name (empty if none)
    find "$1" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
        | grep -E '^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$' | sort -g | tail -n 1 || true
}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

found=0; errors=0; archived=0; skipped=0; replaced=0; bytes=0
for fam in "${FAMILIES[@]}"; do
    if [ ! -d "$SRC_ROOT/$fam" ]; then
        printf 'WARNING: %s not found under %s, skipped\n' "$fam" "$SRC_ROOT" >&2
        continue
    fi
    found=$((found + 1))
    out=$DEST/$fam
    for case in "$SRC_ROOT/$fam"/Cases/*/; do
        [ -d "$case" ] || continue
        case=${case%/}; name=$(basename "$case"); key=$fam/$name
        t=$(latest_time "$case")
        if [ -z "$t" ] || awk -v t="$t" 'BEGIN{exit !(t+0 == 0)}'; then
            echo "$key: no time step beyond 0, skipped"; continue
        fi
        file=${name}_t${t}.tar.gz
        if [ -f "$out/$file" ]; then
            echo "$key: skipped $file (already packed)"; skipped=$((skipped + 1)); continue
        fi
        olds=()
        for o in "$out/${name}"_t*.tar.gz; do [ -f "$o" ] && olds+=("$o"); done
        if [ "$DRYRUN" = 1 ]; then
            size=$(du -sh --exclude=lagrangian "$case/$t" "$case/constant" 2>/dev/null \
                   | awk '{print $1}' | paste -sd+ -)
            echo "$key: would pack $file (time $t, fields+mesh: $size)${olds:+, replacing ${#olds[@]} older}"
            continue
        fi
        mkdir -p "$out" "$TMP/$name"
        : > "$TMP/$name/$name.foam"
        rm -f "$out/$file.partial"
        set +e; trap - ERR   # this pipeline's failure is handled per case below
        tar -C "$SRC_ROOT/$fam/Cases" -cf - --exclude="$name/$t/lagrangian" \
            "$name/$t" "$name/constant" "$name/system" \
            -C "$TMP" "$name/$name.foam" 2>"$TMP/tar.err" \
            | pigz -p "$NP" > "$out/$file.partial"
        st=("${PIPESTATUS[@]}")
        set -e; trap "$on_err" ERR
        if [ "${st[0]}" -ne 0 ] || [ "${st[1]}" -ne 0 ]; then
            printf 'WARNING: %s: tar exit %s, pigz exit %s: %s\n' "$key" "${st[0]}" "${st[1]}" \
                "$(head -c 300 "$TMP/tar.err" | tr '\n' ' ')" >&2
            rm -f "$out/$file.partial"; errors=$((errors + 1)); continue
        fi
        mv "$out/$file.partial" "$out/$file"
        sz=$(stat -c %s "$out/$file"); bytes=$((bytes + sz))
        archived=$((archived + 1))
        if [ "${#olds[@]}" -gt 0 ]; then
            mkdir -p "$DEST/_replaced/$STAMP/$fam"
            mv "${olds[@]}" "$DEST/_replaced/$STAMP/$fam/"
            replaced=$((replaced + 1))
            echo "$key: replaced -> $file ($sz bytes; older moved to _replaced/$STAMP)"
        else
            echo "$key: archived $file ($sz bytes)"
        fi
    done
done

if [ "$found" -eq 0 ]; then
    printf 'FAILED: no family found under %s\n' "$SRC_ROOT" >&2
    exit 1
fi
if [ "$DRYRUN" != 1 ]; then
    mkdir -p "$DEST"
    printf '%s job=%s archived=%d skipped=%d replaced=%d bytes=%d\n' "$(date -Iseconds)" \
        "${PBS_JOBID:-local}" "$archived" "$skipped" "$replaced" "$bytes" >> "$DEST/pack.log"
fi
echo "total: archived=$archived skipped=$skipped replaced=$replaced bytes=$bytes"
if [ "$errors" -gt 0 ]; then
    printf 'FAILED: %d case(s) could not be packed, see warnings above\n' "$errors" >&2
    exit 1
fi
