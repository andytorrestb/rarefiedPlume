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
run() { SRC_ROOT="$S" DEST="$D" STAMP="$1" bash "$PACK" >"$TT/out" 2>"$TT/err"; }
lastlog() { tail -n 1 "$D/pack.log"; }

A="$S/cai2012-unigas/Cases/A"
mkdir -p "$A"/{0,0.10000001,1e-05,0.orig,0.9/lagrangian,0.9/uniform,constant/polyMesh,system,processor0/0.9}
echo p > "$A/0.9/p"; echo pos > "$A/0.9/lagrangian/pos"; echo t > "$A/0.9/uniform/time"
echo o > "$A/constant/polyMesh/owner"; echo c > "$A/system/controlDict"
echo x > "$A/processor0/0.9/p"; echo l > "$A/log.x"; echo z > "$A/0/p"
mkdir -p "$S/cai2012-unigas/Cases/B/0"
C="$S/plate-unigas/Cases/C"
mkdir -p "$C"/{0,0.5,constant/polyMesh,system}
echo p > "$C/0.5/p"; echo o > "$C/constant/polyMesh/owner"; echo c > "$C/system/controlDict"

# 1. dry run writes nothing
DRYRUN=1 run s0 || fail "dry run exited non-zero: $(cat "$TT/err")"
[ ! -e "$D" ] || fail "dry run created DEST"
grep -q 'A_t0.9.tar.gz' "$TT/out" || fail "dry run does not list A_t0.9: $(cat "$TT/out")"

# 2. first real run
run s1 || fail "first run exited non-zero: $(cat "$TT/err")"
AR="$D/cai2012-unigas/A_t0.9.tar.gz"
[ -f "$AR" ] || fail "A_t0.9.tar.gz missing (latest-time pick wrong?): $(ls "$D/cai2012-unigas" 2>&1)"
[ -f "$D/plate-unigas/C_t0.5.tar.gz" ] || fail "C_t0.5.tar.gz missing"
L=$(tar -tzf "$AR")
for f in A/0.9/p A/0.9/uniform/time A/constant/polyMesh/owner A/system/controlDict A/A.foam; do
    grep -qx "$f" <<<"$L" || fail "archive lacks $f"
done
for bad in lagrangian processor log.x 0.orig '^A/0/'; do
    ! grep -q -- "$bad" <<<"$L" || fail "archive contains $bad"
done
[ -z "$(ls "$D/cai2012-unigas" | grep '^B_t')" ] || fail "B archived though only at 0"
grep -q 'B: no time step beyond 0' "$TT/out" || fail "no skip line for B"
lastlog | grep -q 'archived=2 skipped=0 replaced=0' || fail "first run counts: $(lastlog)"
[ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left behind"

# 3. rerun skips
run s2 || fail "rerun exited non-zero"
lastlog | grep -q 'archived=0 skipped=2' || fail "rerun counts: $(lastlog)"
[ ! -e "$D/_replaced/s2" ] || fail "_replaced/s2 on no-change run"

# 4. newer time replaces
mkdir -p "$A/1.5"; echo p > "$A/1.5/p"
run s3 || fail "newer-time run exited non-zero"
[ -f "$D/cai2012-unigas/A_t1.5.tar.gz" ] || fail "A_t1.5 missing"
[ ! -e "$AR" ] || fail "old A_t0.9 still in family dir"
[ -f "$D/_replaced/s3/cai2012-unigas/A_t0.9.tar.gz" ] || fail "old archive not in _replaced"
lastlog | grep -q 'replaced=1' || fail "replace counts: $(lastlog)"

# 5. stale partial is redone
rm "$D/plate-unigas/C_t0.5.tar.gz"; echo junk > "$D/plate-unigas/C_t0.5.tar.gz.partial"
run s4 || fail "stale-partial run exited non-zero"
gzip -t "$D/plate-unigas/C_t0.5.tar.gz" || fail "rebuilt C archive corrupt"
[ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left after rebuild"

# 6. one case failing does not stop the rest
if [ "$(id -u)" -ne 0 ]; then
    mkdir -p "$A/2"; echo p > "$A/2/p"; chmod 000 "$A/system"
    mkdir -p "$C/0.7"; echo p > "$C/0.7/p"
    if run s5; then fail "failing case should give non-zero exit"; fi
    chmod 755 "$A/system"
    grep -q 'WARNING: cai2012-unigas/A' "$TT/err" || fail "no warning for failing case: $(cat "$TT/err")"
    [ ! -e "$D/cai2012-unigas/A_t2.tar.gz" ] || fail "failed archive kept"
    [ -z "$(find "$D" -name '*.partial')" ] || fail ".partial left after failure"
    [ -f "$D/plate-unigas/C_t0.7.tar.gz" ] || fail "other family not packed after failure"
fi

# 7. missing family warns, does not fail
rm -rf "$S/plate-unigas"
run s6 || fail "missing family made the run fail: $(cat "$TT/err")"
grep -q 'WARNING: plate-unigas' "$TT/err" || fail "no warning for missing family"

echo PASS
