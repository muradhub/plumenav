#!/usr/bin/env bash
# Re-run every experiment reported in the README (~1 h on an 8-thread laptop CPU).
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=1000:1050

python experiments/benchmark.py --platform multirotor --seeds $SEEDS
python experiments/benchmark.py --platform fixedwing --seeds $SEEDS

# estimator ablations: multirotor, infotaxis, same 50 scenarios
ABL=results/ablations_multirotor.csv
run() { python experiments/benchmark.py --platform multirotor --strategies infotaxis --seeds $SEEDS --out $ABL "$@"; }
run --tag full
run --tag gaussian_likelihood --set likelihood=gaussian
run --tag no_mixture --set likelihood=asinh
run --tag no_tempering --set temper=1.0
run --tag fixed_source_height --set estimate_source_height=False
run --tag no_wind_bias_state --set estimate_wind_bias=False
run --tag no_lag_compensation --set lag_compensation=False

python experiments/validate_models.py
python experiments/make_figures.py
python experiments/render_examples.py
