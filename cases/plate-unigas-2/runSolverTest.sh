#PBS -S /bin/bash
#PBS -q shortq
#PBS -l walltime=2:00:00
#PBS -l nodes=1:ppn=12
#PBS -M torresfa@my.erau.edu
#PBS -m abe
#PBS -N diag-solvertest
#
# Solver tests of uniGasPlateDiagnostics on the smoke mesh (Tests/, staged by
# `python generate_cases.py --smoke`), with the diagnostics build:
#
#     msub -v TEST=history+blocks,CASES="Kn100_zD25 Kn100_free" runSolverTest.sh
#     msub -v TEST=restart,CASES=Kn100_zD25 runSolverTest.sh     # the restart test
#     msub -v TEST=overhead,CASES=Kn100_zD25 runSolverTest.sh    # cost of the sampling
#     msub -v TEST=verify-near,CASES=Kn100_free runSolverTest.sh # the parcel skip is exact
#     msub -v TEST=fit,CASES=Kn100_free runSolverTest.sh         # R = 1000 m is refused
#     msub -v TEST=autostop,CASES=Kn100_zD25 runSolverTest.sh    # both legs auto-stop
#
# Variables: CASES (default "Kn100_zD25 Kn100_free"), TEST (diag-check tests joined
# by "+": msub -v splits its argument on commas), TRANSITS (default 2 = the whole
# smoke run).
# TEST=overhead (submit on a whole node: -l nodes=1:ppn=192) runs OVH_VARIANTS
# (default "diag nodiag diag") one after another, each on a cleaned copy of the case
# (Tests/<case>_ovh_<k>_<variant>; nodiag has no plate_diagnostics section), and
# prints wall and CPU times, the overhead and the spread of the repeated diag run.
# TEST=restart instead runs the restart sequence (plan Task 7): to 1 transit on 12
# ranks; on to 1.5 on 8 ranks (Allrun's re-split path: reconstruct, decompose); on to
# 2 (a plain restart); then diag-check restart, identity and wall-identity-raw.
# TEST=autostop runs Allrun uncapped on a cleaned copy (Tests/<case>_autostop) with
# caps raised to 4 + 3 domain transits and short auto-stop minimums (0.5 plate
# transits each, a check every minute), then
# autostop status, finished and Allpost; it fails unless both legs auto-stopped.
# Exits non-zero on the first failure.
if [ -z "${PBS_O_WORKDIR:-}" ]; then
    printf 'FAILED: PBS_O_WORKDIR is not set. Submit with msub from cases/plate-diagnostics\n' >&2
    exit 1
fi
cd "$PBS_O_WORKDIR"
source ./hpc_env.sh || exit 1      # before set -u: Lmod and OpenFOAM read unset variables
set -uo pipefail
CASES=${CASES:-"Kn100_zD25 Kn100_free"}
TEST=${TEST:-history}
TRANSITS=${TRANSITS:-2}
STATUS=0

fail() { printf 'FAILED: %s\n' "$*" >&2; STATUS=1; }

run_to() {   # run_to <transits> [np] [rebalance hours]
    printf '>>> Allrun to %s transit(s) on %s rank(s)\n' "$1" "${2:-12}"
    REBALANCE_HOURS=${3:-0} ./Allrun -np "${2:-12}" --stop-at-transits "$1" >> output.log 2>> error.log \
        || { tail -20 error.log >&2; return 1; }
}

checks() {   # checks <comma list>
    local t
    for t in ${1//[,+]/ }; do
        python -m plumetools.plateugf diag-check . --test "$t" || return 1
    done
}

overhead() {   # overhead <case>: wall and CPU time with and without the sampling
    # Run on a whole node (msub -l nodes=1:ppn=192): a shared node's other jobs
    # swing the timings by more than the effect. Variants run one after another;
    # the repeated "diag" run measures the run-to-run spread.
    local variant dir t0 t1 k=0
    : > "Tests/${1}_overhead.txt"
    for variant in ${OVH_VARIANTS:-diag nodiag diag}; do
        k=$((k + 1))
        dir=Tests/${1}_ovh_${k}_$variant
        rm -rf "$dir" && cp -r "Tests/$1" "$dir" || return 1
        (
            cd "$dir" || exit 1
            ./Allclean > /dev/null || exit 1
            rm -rf postProcessing output.log error.log log.uniGasFoam
            if [ "$variant" = nodiag ]; then
                python - <<'PY' || exit 1
import yaml
raw = yaml.safe_load(open("case.yaml"))
raw.pop("plate_diagnostics", None)
yaml.safe_dump(raw, open("case.yaml", "w"), sort_keys=False)
PY
            fi
            python -m plumetools.plateugf setup . > log.setup.test 2>&1 || exit 1
            if [ "$variant" = nodiag ] && grep -q uniGasPlateDiagnostics system/fieldPropertiesDict; then
                echo "nodiag still has the entry" >&2; exit 1
            fi
            t0=$(date +%s)
            run_to "$TRANSITS" || exit 1
            t1=$(date +%s)
            # rank-0 solver CPU summed over the legs (each mpirun restarts the clock)
            cpu=$(awk '/^ExecutionTime/ {last=$3} /^End/ {s+=last; last=0} END {print s+last}' log.uniGasFoam)
            echo "$variant $((t1 - t0)) $cpu" >> "../${1}_overhead.txt"
        ) || return 1
    done
    python - "Tests/${1}_overhead.txt" <<'PY'
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
for v, wall, cpu in rows:
    print(f"    {v:<7} wall {float(wall):7.0f} s   solver cpu (rank 0, all legs) {float(cpu):8.2f} s")
for k, name in ((1, "job wall"), (2, "solver cpu")):
    d = [float(r[k]) for r in rows if r[0] == "diag"]
    n = [float(r[k]) for r in rows if r[0] == "nodiag"]
    if d and n:
        print(f"    overhead ({name}) {100 * (sum(d) / len(d) / (sum(n) / len(n)) - 1):+.1f} %;"
              f" spread diag {100 * (max(d) - min(d)) / min(d):.1f} %,"
              f" nodiag {100 * (max(n) - min(n)) / min(n):.1f} %")
PY
}

verify_near() {   # verify_near <case>: no skipped parcel would have crossed
    local dir=Tests/${1}_verify
    rm -rf "$dir" && cp -r "Tests/$1" "$dir" || return 1
    (
        cd "$dir" || exit 1
        ./Allclean > /dev/null || exit 1
        rm -rf postProcessing output.log error.log log.uniGasFoam
        python -m plumetools.plateugf setup . > log.setup.test 2>&1 || exit 1
        sed -i 's/^\( *\)surfaceClearanceFraction\(.*\)$/&\n\1verifyNear true;/' system/fieldPropertiesDict
        grep -q "verifyNear true" system/fieldPropertiesDict || { echo "verifyNear not set" >&2; exit 1; }
        run_to "$TRANSITS" || exit 1
        grep "verifyNear:" log.uniGasFoam | tail -3
        n=$(grep -c "verifyNear:" log.uniGasFoam)
        bad=$(grep "verifyNear:" log.uniGasFoam | grep -vc "verifyNear: 0 crossing")
        [ "$n" -gt 0 ] && [ "$bad" -eq 0 ] || { echo "verifyNear: $bad of $n report(s) non-zero" >&2; exit 1; }
    )
}

autostop_run() {   # autostop_run <case>: both legs end on auto-stop, the run finishes
    local dir=Tests/${1}_autostop
    [ -d "Tests/$1/constant/polyMesh" ] || ( cd "Tests/$1" && ./Allmesh > log.Allmesh.test 2>&1 ) \
        || { tail -30 "Tests/$1/log.Allmesh.test" >&2; return 1; }
    rm -rf "$dir" && cp -r "Tests/$1" "$dir" || return 1
    (
        cd "$dir" || exit 1
        ./Allclean > /dev/null || exit 1
        rm -rf postProcessing processor* output.log error.log log.uniGasFoam autostop.log log.autostop \
            .autostop-* NO_AUTOSTOP
        python - <<'PY' || exit 1
import yaml
from pathlib import Path
p = Path("case.yaml")
raw = yaml.safe_load(p.read_text())
# caps well past the settling (~3 plate transits at Kn100), so a stop is a verdict
raw["dsmc"].update(transient_domain_transits=4.0, sampling_domain_transits=3.0)
raw.setdefault("autostop", {}).update(enabled=True, min_startup_plate_transits=0.5,
                                       settled_window_plate_transits=0.5,
                                       min_sampling_plate_transits=0.5, check_minutes=1)
p.write_text(yaml.safe_dump(raw, sort_keys=False))
PY
        python -m plumetools.plateugf setup . > log.setup.test 2>&1 || exit 1
        printf '>>> Allrun (uncapped) on 12 ranks, auto-stop on\n'
        REBALANCE_HOURS=0 ./Allrun -np 12 >> output.log 2>> error.log || { tail -20 error.log >&2; exit 1; }
        grep -E "autostop" output.log | tail -6
        python -m plumetools.plateugf autostop status . || exit 1
        python -m plumetools.plateugf finished . || { echo "not finished" >&2; exit 1; }
        n=$(grep -c "leg=" autostop.log 2>/dev/null || true)
        grep -q "leg=startup" autostop.log && grep -q "leg=sampling" autostop.log \
            || { echo "autostop: $n decision(s); expected startup and sampling" >&2; exit 1; }
        ./Allpost > log.Allpost.test 2>&1 || { tail -20 log.Allpost.test >&2; exit 1; }
        echo "PASS  autostop                 both legs auto-stopped; finished; Allpost done"
    )
}

fit() {   # fit <case>: a sphere that does not fit stops the run at start-up
    local dir=Tests/${1}_fit
    rm -rf "$dir" && cp -r "Tests/$1" "$dir" || return 1
    (
        cd "$dir" || exit 1
        ./Allclean > /dev/null || exit 1
        rm -rf postProcessing processor* output.log error.log log.uniGasFoam
        python -m plumetools.plateugf setup . > log.setup.test 2>&1 || exit 1
        sed -i 's/^\( *\)sphereRadii .*$/\1sphereRadii (1 1000);/' system/fieldPropertiesDict
        grep -q "sphereRadii (1 1000)" system/fieldPropertiesDict || { echo "radius not set" >&2; exit 1; }
        timeout 1200 uniGasFoam > log.uniGasFoam.fit 2>&1 && { echo "uniGasFoam did not stop" >&2; exit 1; }
        grep -A3 "FOAM FATAL" log.uniGasFoam.fit | head -6
        grep -q "sphere radius 1000 m does not fit the domain" log.uniGasFoam.fit \
            || { echo "no fit message" >&2; tail -20 log.uniGasFoam.fit >&2; exit 1; }
        echo "PASS  fit                      R = 1000 m refused at start-up"
    )
}

for case in $CASES; do
    if [ "$TEST" = fit ]; then
        printf '\n### %s (fit)\n' "$case"
        fit "$case" || fail "$case: fit"
        [ "$STATUS" -eq 0 ] || break
        continue
    fi
    if [ "$TEST" = verify-near ]; then
        printf '\n### %s (verify-near)\n' "$case"
        verify_near "$case" || fail "$case: verify-near"
        [ "$STATUS" -eq 0 ] || break
        continue
    fi
    if [ "$TEST" = autostop ]; then
        printf '\n### %s (autostop)\n' "$case"
        [ -d "Tests/$case" ] || { fail "no Tests/$case: run python generate_cases.py --smoke"; break; }
        autostop_run "$case" || fail "$case: autostop"
        [ "$STATUS" -eq 0 ] || break
        continue
    fi
    if [ "$TEST" = overhead ]; then
        printf '\n### %s (overhead)\n' "$case"
        overhead "$case" || fail "$case: overhead"
        [ "$STATUS" -eq 0 ] || break
        continue
    fi
    dir=Tests/$case
    [ -d "$dir" ] || { fail "no $dir: run python generate_cases.py --smoke"; break; }
    printf '\n### %s (%s)\n' "$case" "$TEST"
    (
        cd "$dir" || exit 1
        if [ ! -d constant/polyMesh ]; then
            ./Allmesh > log.Allmesh.test 2>&1 || { tail -30 log.Allmesh.test >&2; exit 1; }
        fi
        if [ "$TEST" = restart ]; then
            ./Allclean > /dev/null || exit 1          # from t = 0; the mesh is kept
            rm -rf postProcessing output.log error.log log.uniGasFoam
            # 0 -> 1 transit (startup leg) on 12 ranks; then a re-split onto 8 ranks
            # at the start of the sampling leg (Allrun's own path: reconstruct, then
            # decompose) to 1.5; then a plain restart, same 8 ranks, to 2.
            # The re-split is at 1 transit, before averages accumulate: Allrun's
            # rank-count change copies processor0's uniGasVolFields state to every
            # rank, which is only safe while that state is not yet in use.
            run_to 1 || exit 1
            # As Allrun's resplit does (rebalance clear): drop the uniGasVolFields
            # state, sized for the old split. At 1 transit the averages restart
            # anyway (resetAtOutputUntilTime); Allrun's rank-count path skips this
            # step unless the measured-weights decision says go.
            t1=$(ls -d processor0/[0-9]* | sed 's#processor0/##' | sort -g | tail -1)
            python -m plumetools.cai2012ugf.rebalance clear . --time "$t1" || exit 1
            printf '>>> re-split at t = %s: resume on 8 ranks\n' "$t1"
            run_to 1.5 8 1000 || exit 1
            run_to 2 8 || exit 1
            grep -E "rebalance|decompos" output.log | tail -4
            checks restart,identity,wall-identity-raw,wallhits-field,first-hits
        else
            run_to "$TRANSITS" || exit 1
            checks "$TEST"
        fi
    ) || fail "$case: $TEST"
    [ "$STATUS" -eq 0 ] || break
done
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: solver tests %s on %s\n' "$TEST" "$CASES"
exit "$STATUS"
