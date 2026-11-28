#!/bin/bash
# Local test for cases/syncResults.sh: builds a tiny fake family tree in a temp
# dir and runs the sync outside PBS.  Seconds on the login node.
#     bash cases/tests/test_syncResults.sh
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
SYNC="$HERE/syncResults.sh"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail() { printf 'FAIL: %s\n' "$1" >&2; exit 1; }
run() { SRC_ROOT="$T/src" DEST="$T/dst" STAMP="$1" bash "$SYNC" >"$T/out" 2>"$T/err"; }
lastlog() { tail -n 1 "$T/dst/sync.log"; }

S=$T/src
mkdir -p "$S/cai2012-unigas/results/family" "$S/plate-unigas/results/family" \
         "$S/cai2012-unigas/Cases/Kn1_np1x/results" "$S/cai2012-unigas/Cases/Kn1_np1x/processor0" \
         "$S/plate-unigas/Cases/Kn1_zD50/results"
echo cai-old  > "$S/cai2012-unigas/results/family/totals.csv"
echo plate    > "$S/plate-unigas/results/family/totals.csv"
echo c        > "$S/cai2012-unigas/Cases/Kn1_np1x/results/centerline.csv"
echo log      > "$S/cai2012-unigas/Cases/Kn1_np1x/log.uniGasFoam"
echo x        > "$S/cai2012-unigas/Cases/Kn1_np1x/processor0/x"
echo lock     > "$S/cai2012-unigas/results/cost-model.yaml.lock"
echo png      > "$S/plate-unigas/Cases/Kn1_zD50/results/my plot.png"

# 1. dry run writes nothing
DRYRUN=1 run s0 || fail "dry run exited non-zero: $(cat "$T/err")"
[ -z "$(find "$T/dst" -type f 2>/dev/null)" ] || fail "dry run wrote files"

# 2. first real run
run s1 || fail "first run exited non-zero: $(cat "$T/err")"
D=$T/dst
[ "$(cat "$D/cai2012-unigas/results/family/totals.csv")" = cai-old ] || fail "cai totals.csv wrong"
[ "$(cat "$D/plate-unigas/results/family/totals.csv")" = plate ] || fail "plate totals.csv wrong"
[ -f "$D/cai2012-unigas/Cases/Kn1_np1x/results/centerline.csv" ] || fail "per-case cai result missing"
[ -f "$D/plate-unigas/Cases/Kn1_zD50/results/my plot.png" ] || fail "file with space missing"
[ ! -e "$D/cai2012-unigas/Cases/Kn1_np1x/log.uniGasFoam" ] || fail "log copied"
[ ! -e "$D/cai2012-unigas/Cases/Kn1_np1x/processor0" ] || fail "processor dir copied"
[ -z "$(find "$D" -name '*.lock')" ] || fail "lock file copied"
[ "$(wc -l < "$D/sync.log")" -eq 1 ] || fail "sync.log should have 1 line"
lastlog | grep -q 'copied=4 replaced=0' || fail "first run counts: $(lastlog)"

# 3. no-change rerun
run s2 || fail "rerun exited non-zero"
lastlog | grep -q 'copied=0 replaced=0' || fail "rerun counts: $(lastlog)"
[ ! -e "$D/_replaced/s2" ] || fail "_replaced/s2 created on no-change run"

# 4. regenerated file is replaced, old copy kept
echo cai-new > "$S/cai2012-unigas/results/family/totals.csv"
touch -d '+1 min' "$S/cai2012-unigas/results/family/totals.csv"
run s3 || fail "replace run exited non-zero"
[ "$(cat "$D/cai2012-unigas/results/family/totals.csv")" = cai-new ] || fail "new content not copied"
[ "$(cat "$D/_replaced/s3/cai2012-unigas/results/family/totals.csv" 2>/dev/null)" = cai-old ] || fail "old copy not kept"
lastlog | grep -q 'replaced=1' || fail "replace counts: $(lastlog)"

# 4b. byte-identical rewrite (new mtime only) is not a replacement
touch -d '+2 min' "$S/plate-unigas/results/family/totals.csv"
run s3b || fail "mtime-only run exited non-zero"
lastlog | grep -q 'copied=0 replaced=0' || fail "mtime-only counts: $(lastlog)"
[ ! -e "$D/_replaced/s3b" ] || fail "mtime-only change made a backup"

# 4c. an rsync error in one family does not stop the other
if [ "$(id -u)" -ne 0 ]; then
    echo bad > "$S/cai2012-unigas/results/family/unreadable.csv"
    chmod 000 "$S/cai2012-unigas/results/family/unreadable.csv"
    echo new > "$S/plate-unigas/results/family/new.csv"
    if run s3c; then fail "rsync error should give non-zero exit"; fi
    chmod 600 "$S/cai2012-unigas/results/family/unreadable.csv"
    rm "$S/cai2012-unigas/results/family/unreadable.csv"
    [ -f "$D/plate-unigas/results/family/new.csv" ] || fail "plate not synced after cai rsync error"
    grep -q 'WARNING: cai2012-unigas: rsync exit 23' "$T/err" || fail "no rsync-error warning: $(cat "$T/err")"
    lastlog | grep -q 'copied=1' || fail "sync.log not written after rsync error: $(lastlog)"
fi

# 5. deleted on scratch stays in home
rm "$S/cai2012-unigas/Cases/Kn1_np1x/results/centerline.csv"
run s4 || fail "delete run exited non-zero"
[ -f "$D/cai2012-unigas/Cases/Kn1_np1x/results/centerline.csv" ] || fail "home copy deleted"

# 6. missing family warns, does not fail
rm -rf "$S/plate-unigas"
run s5 || fail "missing family made the run fail: $(cat "$T/err")"
grep -q 'WARNING: plate-unigas' "$T/err" || fail "no warning for missing family"

echo PASS
