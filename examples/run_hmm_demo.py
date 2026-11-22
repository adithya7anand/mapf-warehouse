"""Illustrative HMM demo. Run: uv run python examples/run_hmm_demo.py"""
from mapf_warehouse.probabilistic import HMMFilter, default_hmm_model


def main():
    estimator = HMMFilter(default_hmm_model())
    reports = ["CLEAR", "CLEAR", None, "BUSY", "BUSY", None, "STUCK", "STUCK"]
    print("Illustrative HMM demo (parameters are not measured warehouse data)")
    print(f"{'t':>2} {'report':<10} {'P(FREE)':>10} {'P(CONGESTED)':>14} {'P(BLOCKED)':>12}")
    for t, report in enumerate(reports, 1):
        p = estimator.update(report)
        print(f"{t:>2} {report or '<missing>'!s:<10} {p[0]:>10.3f} {p[1]:>14.3f} {p[2]:>12.3f}")

if __name__ == "__main__":
    main()
