"""Expanded M2 integration acceptance: matched greedy-policy task seeds."""
from pathlib import Path

import run_m2_d6_risk_comparison as study

study.EVAL_SEEDS = list(range(6100, 6105))
study.ARRIVAL_HORIZON = 10
study.MAX_EVAL_STEPS = 150
study.OUTPUT_DIR = Path(
    "results/assignment_experiments/m2_d6_integrated_whca_expanded"
)
study.load_dqn_agents = lambda: ({}, {})

if __name__ == "__main__":
    study.main()
