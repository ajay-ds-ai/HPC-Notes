#!/usr/bin/env bash
# Regenerate every table and figure in the report from raw data, in dependency order, then build the PDF.
# Steps whose inputs do not exist yet (e.g. sessions not run) print a note and are skipped.
set -u
cd "$(dirname "$0")/.."
step() { echo "== $*"; "$@" > /dev/null 2>&1 || echo "   (skipped or failed: $*)"; }
step python3 scripts/analyze_runs.py
step python3 scripts/analyze_runs.py --runs results/local_rtx3050ti/runs --prefix laptop_
step python3 scripts/make_report_assets.py
# validate_transfer.py is NOT re-run: it writes the frozen calibration files that every prediction depends on.
step python3 scripts/mva_validation.py
step python3 scripts/plan_fleet.py
step python3 scripts/tail_anatomy.py
step python3 scripts/score_predictions.py results/predictions/frozen_*_E*.csv  # one call: one table for all sessions
step python3 scripts/planner_validation.py compare --platform laptop
step python3 scripts/planner_validation.py compare --platform laptop --tag _fe --posthoc
for t in _L15 _L15_fe; do
  step python3 scripts/planner_validation.py compare --platform laptop --tag $t --shares 0.1,0.35 \
       --runs results/local_rtx3050ti/runs/L15_planner_frontend
done
step python3 scripts/planner_validation.py compare --platform t4
step python3 scripts/fit_frontend.py --runs results/local_rtx3050ti/runs/L14_planner_mix/doc0 \
     --calibration results/local_rtx3050ti/calibration_RTX3050TiLaptop.json --out results/local_rtx3050ti/frontend_fit.json
step python3 scripts/frontend_diagnosis.py
step python3 scripts/kingman.py compare
step python3 scripts/roofline_ceilings.py
step python3 scripts/usl_analysis.py
step python3 scripts/utilisation.py
step ~/venvs/llmcap/bin/python learning/gpt/critical_batch_fit.py
step python3 learning/queueing/sjf.py compare
step python3 scripts/course_map.py
# timeline_patterns.py decoder needs the GPU; its figure is redrawn from the saved traces:
step python3 -c "import sys; sys.path.insert(0, \"scripts\"); import timeline_patterns as tp; from pathlib import Path; T = Path(\"results/local_rtx3050ti/timeline\"); tp.figure({\"eager (one launch per kernel)\": tp.load_events(T / \"trace_eager.json.gz\"), \"CUDA graph replay\": tp.load_events(T / \"trace_graph.json.gz\")}, \"f17_timeline_patterns\")"
step python3 scripts/scaling_analysis.py
(cd report && latexmk -pdf -interaction=nonstopmode -silent report.tex > /dev/null 2>&1) && echo "== report/report.pdf built"
