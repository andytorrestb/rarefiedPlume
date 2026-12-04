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
#
# Variables: CASES (default "Kn100_zD25 Kn100_free"), TEST (diag-check tests joined
# by "+": msub -v splits its argument on commas), TRANSITS (default 2 = the whole
# smoke run).
# TEST=overhead copies each case twice (Tests/<case>_ovh_diag, _ovh_nodiag; the mesh
# is kept, the run output cleaned), removes plate_diagnostics from the nodiag copy's
# case.yaml, runs both to TRANSITS one after the other on this node and prints the
# wall times and the overhead.
# TEST=restart instead runs the restart sequence (plan Task 7): to 1 transit, on to
# 2, a forced re-split (reconstructPar + decomposePar), on to 3, then
# diag-check restart and identity. Exits non-zero on the first failure.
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

run_to() {   # run_to <transits>
    printf '>>> Allrun to %s transit(s)\n' "$1"
    REBALANCE_HOURS=0 ./Allrun -np 12 --stop-at-transits "$1" >> output.log 2>> error.log \
        || { tail -20 error.log >&2; return 1; }
}

checks() {   # checks <comma list>
    local t
    for t in ${1//[,+]/ }; do
        python -m plumetools.plateugf diag-check . --test "$t" || return 1
    done
}

overhead() {   # overhead <case>: wall time with and without the sampling
    local variant dir t0 t1 diag=
    for variant in diag nodiag; do
        dir=Tests/${1}_ovh_$variant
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
            echo $((t1 - t0)) > wall.test
        ) || return 1
        printf '    %-7s wall %s s\n' "$variant" "$(cat "$dir/wall.test")"
    done
    python - "Tests/${1}_ovh_diag/wall.test" "Tests/${1}_ovh_nodiag/wall.test" <<'PY'
import sys
d, n = (float(open(p).read()) for p in sys.argv[1:])
print(f"    overhead {100 * (d / n - 1):+.1f} % (diag {d:.0f} s, nodiag {n:.0f} s)")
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
            run_to 1 && run_to 2 || exit 1
            latest=$(ls -d processor0/[0-9]* | sed 's#processor0/##' | sort -g | tail -1)
            printf '>>> forced re-split at t = %s\n' "$latest"
            reconstructPar -latestTime > log.reconstructPar.test 2>&1 || exit 1
            # decomposeParDict balances <t>/decompositionWeight, as Allrun's re-split does
            python -m plumetools.plateugf weights . --time "$latest" > log.weights.test 2>&1 || exit 1
            decomposePar -force -latestTime > log.decomposePar.test 2>&1 || exit 1
            run_to 3 || exit 1
            checks restart,identity,wall-identity-raw
        else
            run_to "$TRANSITS" || exit 1
            checks "$TEST"
        fi
    ) || fail "$case: $TEST"
    [ "$STATUS" -eq 0 ] || break
done
[ "$STATUS" -eq 0 ] && printf '\n<<< Completed: solver tests %s on %s\n' "$TEST" "$CASES"
exit "$STATUS"
