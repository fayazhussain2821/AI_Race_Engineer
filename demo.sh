#!/usr/bin/env bash
# One-command demo. Runs the whole LLM-free pipeline on a real race.
#
#   ./demo.sh                          # 2024 Austrian GP, VER vs NOR
#   ./demo.sh 2024 Hungary VER LEC     # any race from 2018 onwards
#
# No API key needed. First run for a given race downloads timing data
# (30-60s); after that it is served from ./cache and takes ~2s.

set -euo pipefail
cd "$(dirname "$0")"

YEAR="${1:-2024}"
CIRCUIT="${2:-Austria}"
DRIVER_A="${3:-VER}"
DRIVER_B="${4:-NOR}"

# FastF1 is chatty on stderr; keep the demo output clean.
run() { uv run race-engineer "$@" 2>/dev/null; }

pause() { echo; read -rp "── press enter ──"; echo; }

clear
cat <<BANNER
╔═══════════════════════════════════════════════════════════════════╗
║  AI RACE ENGINEER — $YEAR $CIRCUIT GP, $DRIVER_A vs $DRIVER_B
╚═══════════════════════════════════════════════════════════════════╝
BANNER

echo
echo "▸ 1/3  MEASURE — fit tyre degradation from raw timing data"
echo
run analyse --year "$YEAR" --circuit "$CIRCUIT" --drivers "$DRIVER_A" "$DRIVER_B"
pause

echo "▸ 2/3  DECIDE — what the numbers say we should have done"
echo
run strategy --year "$YEAR" --circuit "$CIRCUIT" --drivers "$DRIVER_A" "$DRIVER_B"
pause

echo "▸ 3/3  SHOW — chart the measured laps against the fitted model"
echo
OUT="plots/${YEAR}_${CIRCUIT}_${DRIVER_A}.png"
run plot --year "$YEAR" --circuit "$CIRCUIT" --driver "$DRIVER_A" --out "$OUT"
command -v open >/dev/null && open "$OUT" || echo "  (open $OUT to view)"

echo
echo "Done. Every figure above was fitted from real timing data — no LLM involved."
