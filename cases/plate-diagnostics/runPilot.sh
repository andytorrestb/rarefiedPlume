#!/bin/bash
# Submit the pilot (login node: this only calls msub). Four jobs, the VEGA limit:
#
#   1. Kn100_zD25 then Kn100_free (one job: ~1 h together)
#   2. Kn0p01_zD25
#   3. Kn0p01_free
#   4. runCompare.sh, after 1-3 all succeed
#
#     cd cases/plate-diagnostics && bash runPilot.sh
#
# Refuses if fewer than 4 queue slots are free, or if the pilot cases are missing.
set -euo pipefail
cd "$(dirname "$0")"
for c in Kn100_zD25 Kn100_free Kn0p01_zD25 Kn0p01_free; do
    [ -f "Cases/$c/case.yaml" ] || { echo "no Cases/$c: run python generate_cases.py" >&2; exit 1; }
done
queued=$(qstat -u "$USER" 2>/dev/null | awk '$10 ~ /^[QRHE]$/' | wc -l)
if [ "$queued" -gt 0 ]; then
    echo "$queued job(s) of yours queued or running; the pilot needs 4 free slots (limit 4)" >&2
    exit 1
fi
j1=$(msub -N dp-Kn100 -v CASES="Kn100_zD25 Kn100_free" runPilotCase.sh | tr -d '[:space:]')
j2=$(msub -N dp-Kn0p01-plate -v CASES=Kn0p01_zD25 runPilotCase.sh | tr -d '[:space:]')
j3=$(msub -N dp-Kn0p01-free -v CASES=Kn0p01_free runPilotCase.sh | tr -d '[:space:]')
j4=$(msub -l depend=afterok:${j1%%.*}:${j2%%.*}:${j3%%.*} runCompare.sh | tr -d '[:space:]')
printf 'pilot: Kn100 %s  Kn0p01 plate %s  Kn0p01 free %s  compare %s\n' "$j1" "$j2" "$j3" "$j4"
