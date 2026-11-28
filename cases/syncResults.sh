#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=0:30:00
#PBS -l nodes=1:ppn=1
#PBS -N unigas-sync
#
# Copy the results of the uniGas families into the home directory.
# Submit from cases/:
#
#     msub syncResults.sh                          # sync into ~/unigas-results
#     msub -v DRYRUN=1 syncResults.sh              # list what would change, write nothing
#     msub -v DEST=/home2/torresfa/other syncResults.sh
#
# Copies <family>/results/** and <family>/Cases/*/results/** for
# cai2012-unigas and plate-unigas, keeping the source paths:
#
#     $DEST/<family>/results/...
#     $DEST/<family>/Cases/<case>/results/...
#
#   - files already in $DEST with the same content (checksum) are skipped
#   - a file that changed on scratch replaces the home copy; the old home copy
#     moves to $DEST/_replaced/<YYYY-MM-DD_HHMM>/<family>/<same path>
#   - nothing is ever deleted from $DEST (no --delete)
#   - *.lock files, logs, time and processor dirs are not copied
#   - each real run appends one line to $DEST/sync.log
#
# Writes only under $DEST, so it is safe while sweep jobs are running.
# Locally (tests): SRC_ROOT=... DEST=... STAMP=... bash syncResults.sh
set -eo pipefail
trap 'status=$?; printf "FAILED: exit=%d line=%d command=%s\n" "$status" "$LINENO" "$BASH_COMMAND" >&2; exit "$status"' ERR

FAMILIES=(cai2012-unigas plate-unigas)

if [ -z "${SRC_ROOT:-}" ]; then
    if [ -n "${PBS_O_WORKDIR:-}" ]; then SRC_ROOT=$PBS_O_WORKDIR
    else SRC_ROOT=$(cd "$(dirname "$0")" && pwd); fi
fi
# allow submitting from the repo root as well as from cases/
if [ ! -d "$SRC_ROOT/${FAMILIES[0]}" ] && [ -d "$SRC_ROOT/cases/${FAMILIES[0]}" ]; then
    SRC_ROOT=$SRC_ROOT/cases
fi
DEST=${DEST:-$HOME/unigas-results}
STAMP=${STAMP:-$(date +%F_%H%M)}
DRYRUN=${DRYRUN:-0}

dry=()
if [ "$DRYRUN" = 1 ]; then dry=(-n); echo "DRY RUN: nothing will be written"; fi
echo "source: $SRC_ROOT"
echo "dest:   $DEST"

found=0; errors=0; total_copied=0; total_replaced=0
for fam in "${FAMILIES[@]}"; do
    if [ ! -d "$SRC_ROOT/$fam" ]; then
        printf 'WARNING: %s not found under %s, skipped\n' "$fam" "$SRC_ROOT" >&2
        continue
    fi
    found=$((found + 1))
    [ "$DRYRUN" = 1 ] || mkdir -p "$DEST/$fam"
    # --checksum: a byte-identical rewrite (e.g. re-running post) is not a
    # replacement, so it neither counts nor lands in _replaced/
    changes=$(rsync -a -m --checksum --itemize-changes "${dry[@]}" \
        --backup --backup-dir="$DEST/_replaced/$STAMP/$fam" \
        --exclude='*.lock' \
        --include='/results/***' \
        --include='/Cases/' --include='/Cases/*/' --include='/Cases/*/results/***' \
        --exclude='*' \
        "$SRC_ROOT/$fam/" "$DEST/$fam/") && rc=0 || rc=$?
    # 24 = a file vanished mid-copy (a sweep job rewriting results): harmless.
    # Anything else: warn, keep going with the other family, fail at the end.
    if [ "$rc" -ne 0 ]; then
        printf 'WARNING: %s: rsync exit %d\n' "$fam" "$rc" >&2
        [ "$rc" -eq 24 ] || errors=$((errors + 1))
    fi
    copied=$(grep -c '^>f+++++++++ ' <<<"$changes" || true)
    replaced=$(grep '^>f' <<<"$changes" | grep -vc '^>f+++++++++ ' || true)
    grep '^>f' <<<"$changes" | sed "s|^|  $fam: |" || true
    echo "$fam: copied=$copied replaced=$replaced"
    total_copied=$((total_copied + copied)); total_replaced=$((total_replaced + replaced))
done

if [ "$found" -eq 0 ]; then
    printf 'FAILED: no family found under %s\n' "$SRC_ROOT" >&2
    exit 1
fi
if [ "$DRYRUN" != 1 ]; then
    printf '%s job=%s copied=%d replaced=%d\n' "$(date -Iseconds)" "${PBS_JOBID:-local}" \
        "$total_copied" "$total_replaced" >> "$DEST/sync.log"
fi
echo "total: copied=$total_copied replaced=$total_replaced"
if [ "$errors" -gt 0 ]; then
    printf 'FAILED: rsync errors in %d family(ies), see warnings above\n' "$errors" >&2
    exit 1
fi
