#!/bin/bash
# Local test for cases/packFields.sh: builds a tiny fake family tree (with a
# space in its path) and runs the packer outside PBS. Seconds on the login node.
#     bash cases/tests/test_packFields.sh
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
PACK="$HERE/packFields.sh"
TT=$(mktemp -d)
trap 'chmod -R u+rwX "$TT" 2>/dev/null; rm -rf "$TT"' EXIT
S="$TT/src root"
D="$TT/dst"
fail() { printf 'FAIL: %s\n' "$1" >&2; exit 1; }
# run [SETTLE_MIN]: default 0 so freshly made fixtures count as settled
run() { SRC_ROOT="$S" DEST="$D" SETTLE_MIN="${1:-0}" bash "$PACK" >"$TT/out" 2>"$TT/err"; }
lastlog() { tail -n 1 "$D/pack.log"; }
old() { find "$1" -exec touch -d '2 hours ago' {} +; }

A="$S/cai2012-unigas/Cases/A"
mkdir -p "$A"/{0,0.10000001,1e-05,0.orig,0.9/lagrangian,0.9/uniform,constant/polyMesh,system,processor0/0.9}
echo p > "$A/0.9/p"; echo pos > "$A/0.9/lagrangian/pos"; echo t > "$A/0.9/uniform/time"
echo o > "$A/constant/polyMesh/owner"; echo c > "$A/system/controlDict"
echo x > "$A/processor0/0.9/p"; echo l > "$A/log.x"; echo z > "$A/0/p"
echo e > "$A/1e-05/p"; echo q > "$A/0.10000001/p"
B="$S/cai2012-unigas/Cases/B"
mkdir -p "$B"/{0,constant/polyMesh,system}; echo z > "$B/0/p"
C="$S/plate-unigas/Cases/C"
mkdir -p "$C"/{0,0.5,constant/polyMesh,system}
echo p > "$C/0.5/p"; echo o > "$C/constant/polyMesh/owner"; echo c > "$C/system/controlDict"
AD="$D/cai2012-unigas/A"

# 1. dry run writes nothing
DRYRUN=1 run || fail "dry run exited non-zero: $(cat "$TT/err")"
[ ! -e "$D" ] || fail "dry run created DEST"
for w in A_t0.9.tar.gz A_mesh.tar.gz 'dry-run total:'; do
    grep -q -- "$w" "$TT/out" || fail "dry run does not mention $w: $(cat "$TT/out")"
done

# 2. first real run: every step + mesh, per-case folder
run || fail "first run exited non-zero: $(cat "$TT/err")"
want="A_mesh.tar.gz A_t0.10000001.tar.gz A_t0.9.tar.gz A_t0.tar.gz A_t1e-05.tar.gz"
got=$(ls "$AD" | sort | tr '\n' ' ' | sed 's/ $//')
[ "$got" = "$want" ] || fail "A archives: got [$got] want [$want]"
[ ! -e "$D/cai2012-unigas/B" ] || fail "B packed though it has only 0 (mesh may still change)"
grep -q 'cai2012-unigas/B: no results yet, skipped' "$TT/out" || fail "no skip line for B"
L=$(tar -tzf "$AD/A_t0.9.tar.gz")
for f in A/0.9/p A/0.9/uniform/time; do grep -qx "$f" <<<"$L" || fail "A_t0.9 lacks $f"; done
for bad in lagrangian processor constant system; do
    ! grep -q -- "$bad" <<<"$L" || fail "A_t0.9 contains $bad"
done
M=$(tar -tzf "$AD/A_mesh.tar.gz")
for f in A/constant/polyMesh/owner A/system/controlDict A/A.foam; do
    grep -qx "$f" <<<"$M" || fail "A_mesh lacks $f"
done
! grep -qE '^A/(0|0\.9)/' <<<"$M" || fail "A_mesh contains a time dir"
lastlog | grep -q 'archived=8 skipped=0 inprogress=0' || fail "first run counts: $(lastlog)"
[ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left behind"

# 3. rerun skips everything
run || fail "rerun exited non-zero"
lastlog | grep -q 'archived=0 skipped=8' || fail "rerun counts: $(lastlog)"

# 4. a new step adds one archive, keeps the rest
mkdir -p "$A/1.5"; echo p > "$A/1.5/p"
run || fail "new-step run exited non-zero"
lastlog | grep -q 'archived=1 ' || fail "new-step counts: $(lastlog)"
[ -f "$AD/A_t1.5.tar.gz" ] && [ -f "$AD/A_t0.9.tar.gz" ] || fail "A_t1.5 missing or A_t0.9 removed"

# 5. a step still being written waits
mkdir -p "$C/0.7"; echo p > "$C/0.7/p"
run 30 || fail "settle run exited non-zero: $(cat "$TT/err")"
grep -q 'plate-unigas/C: 0.7 in progress' "$TT/out" || fail "no in-progress line: $(cat "$TT/out")"
[ ! -e "$D/plate-unigas/C/C_t0.7.tar.gz" ] || fail "unsettled step packed"
lastlog | grep -q 'inprogress=1' || fail "inprogress count: $(lastlog)"
old "$C/0.7"
run 30 || fail "settled run exited non-zero"
[ -f "$D/plate-unigas/C/C_t0.7.tar.gz" ] || fail "settled step not packed"

# 6. a mesh still being written waits
DC="$S/plate-unigas/Cases/D"
mkdir -p "$DC"/{0,0.1,constant/polyMesh,system}; echo o > "$DC/constant/polyMesh/owner"
echo p > "$DC/0.1/p"; old "$DC/0"; old "$DC/0.1"
run 30 || fail "mesh-settle run exited non-zero"
[ ! -e "$D/plate-unigas/D/D_mesh.tar.gz" ] || fail "unsettled mesh packed"
grep -q 'plate-unigas/D: mesh in progress' "$TT/out" || fail "no mesh in-progress line: $(cat "$TT/out")"

# 6b. a partly reconstructed step (fewer fields than processor0/<t>) waits
F="$S/plate-unigas/Cases/F"
mkdir -p "$F"/{0,0.2,constant/polyMesh,system,processor0/0.2/uniform}
echo p > "$F/0.2/p"; echo p > "$F/processor0/0.2/p"; echo T > "$F/processor0/0.2/T"
old "$F"
run 30 || fail "partial-reconstruct run exited non-zero"
grep -q 'plate-unigas/F: 0.2 incomplete' "$TT/out" || fail "no incomplete line: $(cat "$TT/out")"
[ ! -e "$D/plate-unigas/F/F_t0.2.tar.gz" ] || fail "incomplete step packed"
mkdir -p "$F/0.2/uniform"; echo T > "$F/0.2/T"; old "$F"
run 30 || fail "complete-reconstruct run exited non-zero"
[ -f "$D/plate-unigas/F/F_t0.2.tar.gz" ] || fail "complete step not packed"

# 6c. a case with a REBALANCE_FAILED marker is left alone
G="$S/plate-unigas/Cases/G"
mkdir -p "$G"/{0,0.3,constant/polyMesh,system}; echo p > "$G/0.3/p"; echo why > "$G/REBALANCE_FAILED"
run || fail "rebalance-failed run exited non-zero"
grep -q 'plate-unigas/G: REBALANCE_FAILED present, skipped' "$TT/out" || fail "no REBALANCE_FAILED line"
[ ! -e "$D/plate-unigas/G" ] || fail "case with REBALANCE_FAILED packed"

# 7. stale partial is redone
rm "$D/plate-unigas/C/C_t0.5.tar.gz"; echo junk > "$D/plate-unigas/C/C_t0.5.tar.gz.partial"
run || fail "stale-partial run exited non-zero"
gzip -t "$D/plate-unigas/C/C_t0.5.tar.gz" || fail "rebuilt C archive corrupt"
[ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left after rebuild"

# 8. one step failing does not stop the rest
if [ "$(id -u)" -ne 0 ]; then
    mkdir -p "$A/2"; echo p > "$A/2/p"; chmod 000 "$A/2"
    mkdir -p "$C/0.8"; echo p > "$C/0.8/p"
    if run; then fail "failing step should give non-zero exit"; fi
    chmod 755 "$A/2"
    grep -q 'WARNING: cai2012-unigas/A' "$TT/err" || fail "no warning for failing step: $(cat "$TT/err")"
    [ ! -e "$AD/A_t2.tar.gz" ] || fail "failed archive kept"
    [ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left after failure"
    [ -f "$D/plate-unigas/C/C_t0.8.tar.gz" ] || fail "other family not packed after failure"
fi

# 9. old flat latest-only archives are left alone and noted
echo old > "$D/cai2012-unigas/A_t0.9.tar.gz"
run || fail "old-archive run exited non-zero: $(cat "$TT/err")"
[ "$(cat "$D/cai2012-unigas/A_t0.9.tar.gz")" = old ] || fail "old flat archive modified"
grep -q 'NOTE: 1 old latest-only archive(s)' "$TT/out" || fail "no NOTE for old archive: $(cat "$TT/out")"

# 10. a case with no time dirs is skipped, not an error
mkdir -p "$S/plate-unigas/Cases/E"
run || fail "empty-case run exited non-zero: $(cat "$TT/err")"
grep -q 'plate-unigas/E: no time directories, skipped' "$TT/out" || fail "no skip line for E"

# 11. missing family warns, does not fail
rm -rf "$S/plate-unigas"
run || fail "missing family made the run fail: $(cat "$TT/err")"
grep -q 'WARNING: plate-unigas' "$TT/err" || fail "no warning for missing family"

echo PASS
