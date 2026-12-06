#!/bin/bash
#
# Submit the cai2012-unigas Kn sweep AND the 21-case plate-unigas sweep
# unattended, within VEGA's 4-queued-jobs-per-user limit. Runs on the LOGIN
# node in the background; it only sleeps and calls showq/msub every POLL
# seconds (default 5 min; negligible CPU). Start it from here:
#
#     cd cases/cai2012-unigas
#     nohup setsid bash runSweep.sh > sweep/sweep.out 2>&1 < /dev/null &
#
#     tail -f sweep/sweep.log                 # progress, both families
#     cat sweep/*.state sweep/plate/*.state   # per-case state
#     kill "$(cat sweep/sweep.pid)"           # stop submitting (queued jobs stay queued)
#
# Each poll, in order (both families share the 4 slots; cai2012 goes first):
#   cai2012-unigas (Cases/<case>, state sweep/<case>.state):
#     1. runMeshAll.sh once (generate, validate, mesh all seven); abort if it fails
#     2. runCase.sh per case, in CASES order (Kn0p1 on normalq 24 h, the rest
#        on the script's longq 120 h)
#     3. a run job that left the queue: finished -> runPost.sh (normalq, 32
#        cores); not finished (walltime) -> resubmit, at most MAX_TRIES runs
#   plate-unigas ($PLATE/Cases/<case>, state sweep/plate/<case>.state), in
#   PLATE_CASES order (cheapest first), one job per case at a time:
#     pending -> meshing (runMesh.sh) -> ready -> running (runCase.sh, resubmitted
#     on walltime up to MAX_TRIES) -> needpost -> post (runPost.sh) -> done;
#     terminal failures: meshfailed, failed, postfailed. Queue, nodes and
#     walltime come from each script's #PBS lines.
#   extras (sweep/extra/<name>.job, one line "<dir> <msub args...>") go BEFORE
#   both families: submitted once when a slot is free, renamed <name>.job.<id>:
#     echo "$PWD/.. syncResults.sh" > sweep/extra/sync.job
#   plate-diagnostics (PLATE=../plate-diagnostics PLATE_STATE=diag): the same
#   per-case chain, state in sweep/diag/; a free-plume twin <Kn>_free (when
#   Cases/<Kn>_free exists) runs just before <Kn>_zD25, and once both of a Kn
#   are done, runCompare.sh (PAIRS=<Kn>, job dc-<Kn>, state compare-<Kn>) goes in
#   ahead of the next case: done on its '<<< Completed: diagnostics compare <Kn>'
#   line, else comparefailed;
#   skipped if either run of the pair failed.
# Exits when neither family has anything left.
#
# Safe to restart: state lives in sweep/; a re-run picks up where it stopped.
# Never touches a job it did not submit. A poll whose showq fails is skipped
# (an empty queue would otherwise make every running job look ended).
#
# Environment knobs (tests and the pre-restart check):
#   DRY_RUN=1            print 'DRY msub <dir> <args>' and log to stdout; write no
#                        state, ignore the pid file; one pass (implies ONESHOT)
#   ONESHOT=1            one poll pass, then exit
#   PRINT_PLATE_CASES=1  print the plate case order and exit
#
# Plate runs on more than one node (runCase.sh '#PBS -l nodes=2...') are held
# until sweep/plate/2node.ok exists: create it once a 2-node mpirun is shown to
# work (cases/plate-unigas/runTwoNodeProbe.sh). A run whose pr-<case>.e<id>
# holds a FAILED line is marked failed at once, never resubmitted.
#   SWEEP_ENV  (./hpc_env.sh)              file sourced for msub/showq/python
#   PYTHON     (python)                    interpreter for the 'finished' checks
#   PLATE      (<this dir>/../plate-unigas) the plate family root
#   PLATE_STATE (plate)                    sweep/<PLATE_STATE>/: the plate family's
#                                          state, held files and 2node.ok
#   SWEEP_PLATE_CASES ("")                 space/comma separated plate cases, in
#                                          order, instead of the full list (tests)
set -o pipefail   # not -u: hpc_env.sh (Lmod, OpenFOAM) refuses it
cd "$(dirname "$0")" || exit 1
FAMILY=$PWD
PLATE=${PLATE:-$FAMILY/../plate-unigas}
PLATE_STATE=${PLATE_STATE:-plate}
USER_NAME=$(id -un)
POLL=${POLL:-300}   # seconds between queue checks (5 min since 2026-11-25)
MAX_QUEUED=${MAX_QUEUED:-4}
MAX_TRIES=${MAX_TRIES:-15}   # Kn0p0001 needs ~10 x 120 h runs (2026-11-24 estimate)
GRACE=180   # seconds after msub before a job missing from showq counts as ended
DRY_RUN=${DRY_RUN:-0}
ONESHOT=${ONESHOT:-0}
[ "$DRY_RUN" = 1 ] && ONESHOT=1
CASES=(Kn0p1_np1x Kn1_np1x Kn10_np1x Kn100_np1x Kn0p01_np1x Kn0p001_np1x Kn0p0001_np1x)
PLATE_CASES=()
if [ -n "${SWEEP_PLATE_CASES:-}" ]; then
    read -ra PLATE_CASES <<< "${SWEEP_PLATE_CASES//,/ }"
else
    for kn in Kn100 Kn10 Kn1 Kn0p1 Kn0p01 Kn0p001 Kn0p0001; do   # cheapest first
        [ -d "$PLATE/Cases/${kn}_free" ] && PLATE_CASES+=("${kn}_free")
        for zd in 25 50 100; do PLATE_CASES+=("${kn}_zD${zd}"); done
    done
fi
if [ "${PRINT_PLATE_CASES:-0}" = 1 ]; then printf '%s\n' "${PLATE_CASES[@]}"; exit 0; fi

exec 3>&1   # the real stdout, for DRY_RUN lines printed inside $(submit ...)
STATE=$FAMILY/sweep
LOG=$STATE/sweep.log
log() {
    if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "$*"; else printf '%s  %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; fi
}

if [ "$DRY_RUN" != 1 ]; then
    mkdir -p "$STATE/$PLATE_STATE"
    if [ -f "$STATE/sweep.pid" ] && kill -0 "$(cat "$STATE/sweep.pid")" 2>/dev/null; then
        echo "runSweep: already running as PID $(cat "$STATE/sweep.pid")" >&2; exit 1
    fi
    echo $$ > "$STATE/sweep.pid"
    trap 'log "submitter stopped (signal)"; rm -f "$STATE/sweep.pid"; exit 1' INT TERM
fi
stop() { [ "$DRY_RUN" = 1 ] || rm -f "$STATE/sweep.pid"; exit "${1:-0}"; }

# The environment, once (python + venv for the 'finished' check; msub/showq).
# shellcheck disable=SC1090
source "${SWEEP_ENV:-./hpc_env.sh}" >> "$STATE/env.log" 2>&1 || { log "FAILED: ${SWEEP_ENV:-./hpc_env.sh}"; stop 1; }
PYTHON=${PYTHON:-python}

# ---- helpers ---------------------------------------------------------------
# state file per job key: "phase jobid tries submitted_epoch"
get()  { [ -f "$STATE/$1.state" ] && cat "$STATE/$1.state" || echo "pending - 0 0"; }
put()  { [ "$DRY_RUN" = 1 ] || echo "$2 $3 $4 $5" > "$STATE/$1.state"; }

# showq is read once per poll into QUEUE; refresh_queue fails if showq did.
QUEUE=""
refresh_queue() {
    local out
    out=$(showq -u "$USER_NAME" 2>/dev/null) || return 1
    grep -q '^Total job' <<< "$out" || return 1   # 'Total job:' when exactly one
    QUEUE=$(awk -v u="$USER_NAME" '$2==u {print $1}' <<< "$out")
}
n_queued() { [ -z "$QUEUE" ] && echo 0 || wc -l <<< "$QUEUE"; }
in_queue() { grep -qx "$1" <<< "$QUEUE"; }
num() { [[ $1 =~ ^[0-9]+$ ]] && echo "$1" || echo 0; }   # a hand-edited state field -> a number
ended() {    # jobid submitted_epoch
    [ "$1" = "-" ] && return 1
    in_queue "$1" && return 1
    [ $(( $(date +%s) - $(num "$2") )) -ge $GRACE ]
}

submit() {   # dir, msub args... ; prints the job id
    local dir=$1; shift
    if [ "$DRY_RUN" = 1 ]; then echo "DRY msub $dir $*" >&3; echo dry; return; fi
    local out
    out=$(cd "$dir" && msub "$@" 2>>"$STATE/msub.err" | tr -d '[:space:]')
    if [[ $out =~ ^[0-9]+$ ]]; then echo "$out"
    else printf '%s  msub in %s printed no job id: %s\n' "$(date '+%F %T')" "$dir" "$out" >> "$STATE/msub.err"; fi
}

# ---- cai2012: 1. mesh (once) --------------------------------------------------
read -r phase id tries t0 < <(get mesh)
if [ "$phase" = pending ]; then
    id=$(submit "$FAMILY" runMeshAll.sh)
    [ -n "$id" ] || { log "FAILED: msub runMeshAll.sh (see msub.err)"; stop 1; }
    put mesh running "$id" 1 "$(date +%s)"; t0=$(date +%s); phase=running
    log "submitted runMeshAll.sh as $id"
fi
while [ "$phase" = running ]; do
    if refresh_queue && ended "$id" "$t0"; then
        if grep -q '^FAILED' "$FAMILY"/ugf-meshall.e"$id" 2>/dev/null || [ ! -f manifest-unigas.yaml ]; then
            put mesh failed "$id" 1 "$t0"; log "FAILED: runMeshAll.sh $id; see ugf-meshall.e$id. Stopping."
            stop 1
        fi
        put mesh done "$id" 1 "$t0"; phase=done; log "mesh $id done"
    else
        [ "$ONESHOT" = 1 ] && stop 0
        sleep "$POLL"
    fi
done
[ "$phase" = done ] || { log "mesh is '$phase'; stopping"; stop 1; }

# ---- cai2012: 2-3. runs and posts ----------------------------------------------
run_args() {  # case -> msub args for runCase.sh
    local short=${1%_np1x}
    if [ "$1" = Kn0p1_np1x ]; then
        echo "-q normalq -l walltime=24:00:00 -N ugf-$short runCase.sh"
    else
        echo "-N ugf-$short runCase.sh"
    fi
}
post_args() { echo "-q normalq -l nodes=1:ppn=32,walltime=24:00:00 -N ugf-post-${1%_np1x} runPost.sh"; }
finished() { "$PYTHON" -m plumetools.cai2012ugf.hpc finished "$FAMILY/Cases/$1" >/dev/null 2>&1; }

cai_pass() {   # uses and updates nq, remaining
    local c phase id tries t0 dir new
    for c in "${CASES[@]}"; do
        read -r phase id tries t0 < <(get "$c")
        tries=$(num "$tries")
        dir=$FAMILY/Cases/$c
        case "$phase" in
            done|failed|postfailed) continue ;;
        esac
        remaining=1
        # 1. a job that left the queue: decide what comes next
        case "$phase" in
            running)
                ended "$id" "$t0" || continue
                if finished "$c"; then
                    phase=needpost; put "$c" needpost - "$tries" 0; log "$c: run $id finished"
                elif [ "$tries" -lt "$MAX_TRIES" ]; then
                    phase=resume; put "$c" resume - "$tries" 0; log "$c: run $id ended unfinished (walltime?); will resubmit"
                else
                    put "$c" failed "$id" "$tries" "$t0"; log "$c: FAILED after $tries run(s); see $dir/error.log and ugf-*.e$id"
                    continue
                fi ;;
            post)
                ended "$id" "$t0" || continue
                if grep -qs '^FAILED' "$dir"/*.e"$id"; then
                    put "$c" postfailed "$id" "$tries" "$t0"; log "$c: runPost $id FAILED; see $dir/error_post.log"
                else
                    put "$c" done "$id" "$tries" "$t0"; log "$c: done; results in $dir/results"
                fi
                continue ;;
        esac
        # 2. pending, resume or needpost: submit in this same pass, ahead of the plate cases
        [ "$nq" -lt "$MAX_QUEUED" ] || continue
        case "$phase" in
            needpost)
                # shellcheck disable=SC2046
                new=$(submit "$dir" $(post_args "$c"))
                [ -n "$new" ] && { put "$c" post "$new" "$tries" "$(date +%s)"; log "$c: submitted runPost.sh as $new"; } ;;
            pending|resume)
                # shellcheck disable=SC2046
                new=$(submit "$dir" $(run_args "$c"))
                [ -n "$new" ] && { put "$c" running "$new" $((tries + 1)) "$(date +%s)"; log "$c: submitted runCase.sh as $new (try $((tries + 1)))"; } ;;
            *)
                log "$c: unknown phase '$phase'; left alone"; continue ;;
        esac
        if [ -n "$new" ]; then nq=$((nq + 1)); else log "$c: msub failed in phase $phase (see msub.err); will retry"; fi
    done
}

# ---- plate-unigas: mesh -> run -> post per case ------------------------------
plate_finished() { "$PYTHON" -m plumetools.plateugf finished "$1" >/dev/null 2>&1; }
plate_meshed() {   # dir case jobid
    ! grep -qs '^FAILED' "$1/pm-$2.e$3" \
        && [ -f "$1/constant/polyMesh/owner" ] && [ -f "$1/0/decompositionWeight" ]
}

plate_step() {   # case: advance an ended job, then submit the next job if a slot is free
    local c=$1 key=$PLATE_STATE/$1 dir=$PLATE/Cases/$1 phase id tries t0 new
    read -r phase id tries t0 < <(get "$key")
    tries=$(num "$tries")
    case "$phase" in
        done|meshfailed|failed|postfailed) return ;;
    esac
    remaining=1
    case "$phase" in
        meshing)
            ended "$id" "$t0" || return
            if plate_meshed "$dir" "$c" "$id"; then
                phase=ready; put "$key" ready - "$tries" 0; log "$key: mesh $id done"
            else
                put "$key" meshfailed "$id" "$tries" "$t0"
                log "$key: mesh $id FAILED (no polyMesh/owner or 0/decompositionWeight, or FAILED in pm-$c.e$id); see $dir/log.*"
                return
            fi ;;
        running)
            ended "$id" "$t0" || return
            if grep -qs '^FAILED' "$dir/pr-$c.e$id"; then   # a refusal or crash, not walltime: never retried
                put "$key" failed "$id" "$tries" "$t0"; log "$key: run $id FAILED; see $dir/error.log and pr-$c.e$id"
                return
            elif plate_finished "$dir"; then
                phase=needpost; put "$key" needpost - "$tries" 0; log "$key: run $id finished"
            elif [ "$tries" -lt "$MAX_TRIES" ]; then
                phase=resume; put "$key" resume - "$tries" 0; log "$key: run $id ended unfinished (walltime?); will resubmit"
            else
                put "$key" failed "$id" "$tries" "$t0"; log "$key: FAILED after $tries run(s); see $dir/error.log and pr-$c.e$id"
                return
            fi ;;
        post)
            ended "$id" "$t0" || return
            if grep -qs '^FAILED' "$dir/pp-$c.e$id"; then
                put "$key" postfailed "$id" "$tries" "$t0"; log "$key: runPost $id FAILED; see $dir/pp-$c.e$id"
            else
                put "$key" done "$id" "$tries" "$t0"
                case "$c" in
                    *_free) log "$key: done; free twin: its loads and fields stay in $dir for the compare" ;;
                    *)      log "$key: done; results in $dir/results" ;;
                esac
            fi
            return ;;
    esac
    # phase is now pending, ready, resume or needpost: one job to submit
    [ "$nq" -lt "$MAX_QUEUED" ] || return
    # multi-node runs wait until the 2-node launch is known to work (sweep/<PLATE_STATE>/2node.ok)
    if [[ $phase =~ ^(ready|resume)$ ]] && grep -qE '^#PBS -l nodes=([2-9]|[1-9][0-9])' "$dir/runCase.sh" \
            && [ ! -f "$STATE/$PLATE_STATE/2node.ok" ]; then
        if [ ! -f "$STATE/$PLATE_STATE/$c.held" ]; then
            log "$key: multi-node run held until $STATE/$PLATE_STATE/2node.ok exists"
            [ "$DRY_RUN" = 1 ] || touch "$STATE/$PLATE_STATE/$c.held"
        fi
        return
    fi
    case "$phase" in
        pending)
            new=$(submit "$dir" -N "pm-$c" runMesh.sh)
            [ -n "$new" ] && { put "$key" meshing "$new" "$tries" "$(date +%s)"; log "$key: submitted runMesh.sh as $new"; } ;;
        ready|resume)
            new=$(submit "$dir" -N "pr-$c" runCase.sh)
            [ -n "$new" ] && { put "$key" running "$new" $((tries + 1)) "$(date +%s)"; log "$key: submitted runCase.sh as $new (try $((tries + 1)))"; } ;;
        needpost)
            new=$(submit "$dir" -N "pp-$c" runPost.sh)
            [ -n "$new" ] && { put "$key" post "$new" "$tries" "$(date +%s)"; log "$key: submitted runPost.sh as $new"; } ;;
        *)
            log "$key: unknown phase '$phase'; left alone"; return ;;
    esac
    if [ -n "$new" ]; then nq=$((nq + 1)); else log "$key: msub failed in phase $phase (see msub.err); will retry"; fi
}

# ---- plate-diagnostics: per-Kn matched comparison --------------------------------
# For every <Kn>_free in PLATE_CASES whose <Kn>_zD25 is listed too, when the
# family has runCompare.sh: once both are done, msub -v PAIRS=<Kn> runCompare.sh
# (job dc-<Kn>, output in $PLATE). Done when dc-<Kn>.o<id> has its own
# '<<< Completed: diagnostics compare <Kn>' line (hpc_env.sh prints others).
# Skipped (so the sweep can end) if either run failed.
plate_phase() { get "$PLATE_STATE/$1" | cut -d' ' -f1; }
listed() { local c; for c in "${PLATE_CASES[@]}"; do [ "$c" = "$1" ] && return 0; done; return 1; }
compare_pass() {   # uses and updates nq, remaining
    [ -f "$PLATE/runCompare.sh" ] || return 0
    local c kn key phase id tries t0 pf pp new
    for c in "${PLATE_CASES[@]}"; do
        [[ $c == *_free ]] || continue
        kn=${c%_free}; key=$PLATE_STATE/compare-$kn
        listed "${kn}_zD25" || continue
        read -r phase id tries t0 < <(get "$key")
        case "$phase" in done|comparefailed|skipped) continue ;; esac
        if [ "$phase" = running ]; then
            remaining=1
            ended "$id" "$t0" || continue
            if grep -qsx "<<< Completed: diagnostics compare $kn" "$PLATE/dc-$kn.o$id"; then   # not hpc_env.sh's own lines
                put "$key" done "$id" 1 "$t0"; log "$key: done; results in $PLATE/results/diagnostics/$kn"
            else
                put "$key" comparefailed "$id" 1 "$t0"; log "$key: runCompare $id FAILED; see $PLATE/dc-$kn.e$id"
            fi
            continue
        fi
        pf=$(plate_phase "$c"); pp=$(plate_phase "${kn}_zD25")
        if [[ $pf =~ ^(failed|meshfailed|postfailed)$ || $pp =~ ^(failed|meshfailed|postfailed)$ ]]; then
            put "$key" skipped - 0 0; log "$key: skipped ($c $pf, ${kn}_zD25 $pp)"; continue
        fi
        remaining=1
        [ "$pf" = done ] && [ "$pp" = done ] || continue
        [ "$nq" -lt "$MAX_QUEUED" ] || continue
        new=$(submit "$PLATE" -N "dc-$kn" -v "PAIRS=$kn" runCompare.sh)
        if [ -n "$new" ]; then
            nq=$((nq + 1)); put "$key" running "$new" 1 "$(date +%s)"; log "$key: submitted runCompare.sh as $new"
        else
            log "$key: msub failed (see msub.err); will retry"
        fi
    done
}

plate_pass() {
    local c
    for c in "${PLATE_CASES[@]}"; do plate_step "$c"; done
}

# ---- one-off extra jobs ---------------------------------------------------------
# sweep/extra/<name>.job holds one line, "<dir> <msub args...>". It is submitted
# once, ahead of both families, when a slot is free, then renamed
# <name>.job.<jobid>. A refused msub leaves it for the next poll. Pending extras
# do not keep the submitter alive once both families are finished.
extra_pass() {   # uses and updates nq
    local job name dir args new
    for job in "$STATE"/extra/*.job; do
        [ -f "$job" ] || continue
        [ "$nq" -lt "$MAX_QUEUED" ] || return
        name=$(basename "$job" .job)
        read -r dir args < "$job"
        if [ -z "$dir" ] || [ ! -d "$dir" ]; then
            log "extra/$name: directory '$dir' not found; left alone"; continue
        fi
        # shellcheck disable=SC2086   # args are msub words, split on purpose
        new=$(submit "$dir" $args)
        if [ -n "$new" ]; then
            nq=$((nq + 1))
            [ "$DRY_RUN" = 1 ] || mv "$job" "$job.$new"
            log "extra/$name: submitted $args as $new"
        else
            log "extra/$name: msub failed (see msub.err); will retry"
        fi
    done
}

# ---- main loop ----------------------------------------------------------------
while :; do
    if refresh_queue; then
        remaining=0
        nq=$(n_queued)   # counted once per poll; showq can lag a fresh msub
        extra_pass
        cai_pass
        compare_pass
        plate_pass
        [ "$remaining" -eq 1 ] || break
    else
        remaining=1
        log "showq failed; skipping this poll"
    fi
    [ "$ONESHOT" = 1 ] && stop 0
    sleep "$POLL"
done
summary() {   # family-prefixed final phase of every case
    local c
    for c in "${CASES[@]}"; do printf '%s=%s ' "${c%_np1x}" "$(get "$c" | cut -d' ' -f1)"; done
    for c in "${PLATE_CASES[@]}"; do printf '%s/%s=%s ' "$PLATE_STATE" "$c" "$(plate_phase "$c")"; done
    for c in "${PLATE_CASES[@]}"; do
        [[ $c == *_free ]] && listed "${c%_free}_zD25" && [ -f "$PLATE/runCompare.sh" ] \
            && printf '%s/compare-%s=%s ' "$PLATE_STATE" "${c%_free}" "$(plate_phase "compare-${c%_free}")"
    done
}
log "sweep complete: $(summary)"
stop 0
