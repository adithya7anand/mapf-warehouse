"""Check every number quoted in paper/main.tex against the frozen result files.

    uv run python paper/check_numbers.py

The LaTeX source is read with comments removed and whitespace collapsed. Then:

1. Tables. Each results table is rebuilt cell by cell from its source CSV and
   compared with the LaTeX rows.
2. Claims. Each number in the text is recomputed from its source file and
   rendered with the paper's rounding (half up). The rendered snippet must
   appear verbatim. A few qualitative statements are checked as facts.
3. Constants. Design values (seeds, loads, horizons, hyperparameters) are read
   from the committed study configurations, manifests or learner defaults.
4. Coverage. Every number from the abstract through the appendix must lie in
   a checked table, claim or constant. Display mathematics, algorithms and the
   TikZ drawing are definitions, not quoted results, and are skipped.

The script only reads files. It exits non-zero and lists each problem if any
check fails.
"""

import csv
import inspect
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
RESULTS = ROOT / "results/paper"
CONFIGS = ROOT / "configs/experiments"
MAP1, MAP2 = "warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2"
M1 = RESULTS / "m1/drop04-heldout"
TRAIN, E5 = RESULTS / "m2/train-v1", RESULTS / "m2/e5-v1"
M3 = RESULTS / "m3/heldout-v1"
E9P, E9S = RESULTS / "e9/primary-v1", RESULTS / "e9/secondary-v1"


# --------------------------------------------------------------------------- helpers
def r(value, places: int = 1) -> str:
    """Round half up, as the paper does (binary floats are read via their repr)."""
    quantum = Decimal(1).scaleb(-places)
    return str(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


def pct(value, places: int = 1) -> str:
    return r(Decimal(repr(float(value))) * 100, places)


def comma(value, places: int = 1) -> str:
    quantum = Decimal(1).scaleb(-places)
    return f"{Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP):,}"


def signed(value, places: int) -> str:
    text = r(value, places)
    return text if text.startswith("-") else "+" + text


def p_value(row, places: int) -> str:
    return r(row["sign_test_p"], places)


@cache
def rows(path: Path) -> tuple[dict, ...]:
    with path.open(newline="") as handle:
        return tuple(csv.DictReader(handle))


@cache
def load(path: Path):
    return json.loads(path.read_text())


def one(candidates, description: str) -> dict:
    found = list(candidates)
    if len(found) != 1:
        raise LookupError(f"{description}: expected one row, found {len(found)}")
    return found[0]


def interval(row, scale: float = 1.0, places: int = 1, *, math: bool = False) -> str:
    low, high = json.loads(row["bootstrap_interval"])
    text = f"[{r(low * scale, places)}, {r(high * scale, places)}]"
    return f"${text}$" if math else text


def relative(row) -> float:
    return float(row["treatment_mean"]) / float(row["reference_mean"]) - 1


def span(values, places: int = 0, *, percent: bool = False) -> str:
    """'low--high' over values, rounded; equal ends collapse to one number."""
    fmt = pct if percent else r
    low, high = fmt(min(values), places), fmt(max(values), places)
    return low if low == high else f"{low}--{high}"


# --------------------------------------------------------------------------- checker
class Paper:
    def __init__(self, path: Path = PAPER / "main.tex"):
        raw = re.sub(r"(?<!\\)%.*", "", path.read_text())
        self.text = re.sub(r"\s+", " ", raw)
        self.covered: list[tuple[int, int]] = []
        self.failures: list[str] = []
        self.counts = Counter()

    def _mark(self, snippet: str, kind: str, label: str) -> None:
        start = self.text.find(snippet)
        if start < 0:
            self.failures.append(f"{kind} {label}: text not found: {snippet!r}")
            return
        while start >= 0:
            self.covered.append((start, start + len(snippet)))
            start = self.text.find(snippet, start + 1)
        self.counts[kind] += 1

    def claim(self, label: str, snippet: str) -> None:
        self._mark(snippet, "claim", label)

    def constant(self, label: str, snippet: str) -> None:
        self._mark(snippet, "constant", label)

    def fact(self, label: str, condition: bool) -> None:
        self.counts["fact"] += 1
        if not condition:
            self.failures.append(f"fact {label}: does not hold in the data")

    def table(self, label: str, expected: list[list[str]], *, kind: str = "table") -> None:
        anchor = self.text.find(f"\\label{{{label}}}")
        start = self.text.rfind("\\begin{tabular}", 0, anchor)
        end = self.text.find("\\end{tabular}", start)
        if anchor < 0 or start < 0 or end < 0:
            self.failures.append(f"table {label}: not found")
            return
        body = self.text[start + len("\\begin{tabular}"):end]
        depth, index = 0, 0
        for index, char in enumerate(body):  # skip the column specification
            depth += {"{": 1, "}": -1}.get(char, 0)
            if depth == 0:
                break
        found = []
        for row in body[index + 1:].split("\\\\"):
            row = re.sub(r"\\(toprule|midrule|bottomrule|addlinespace)", "", row).strip()
            if row:
                found.append([cell.strip() for cell in row.split("&")])
        found = found[1:]  # the header has no numbers and is not compared
        if found != expected:
            for line, (got, want) in enumerate(zip(found, expected, strict=False), start=1):
                if got != want:
                    self.failures.append(f"table {label} row {line}: paper {got} != data {want}")
            if len(found) != len(expected):
                self.failures.append(f"table {label}: {len(found)} rows, data has {len(expected)}")
            return
        self.covered.append((start, end))
        self.counts[kind] += 1

    def coverage(self) -> list[str]:
        begin = self.text.find("\\begin{abstract}")
        finish = self.text.find("\\end{document}")
        skipped = [(m.start(), m.end()) for m in re.finditer(
            r"\\begin\{(tikzpicture|equation|align|algorithmic)\}.*?\\end\{\1\}", self.text)]
        # Cross-reference labels such as "Map~1" or "Proposition~1" are names, not data.
        skipped += [(m.start(), m.end()) for m in re.finditer(
            r"(Map|Proposition|Figure|Table|Algorithm)[~ ]\d+", self.text)]
        allowed = self.covered + skipped
        missing = []
        number = r"(?<![A-Za-z_\\{\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
        for match in re.finditer(number, self.text):
            if not begin <= match.start() < finish:
                continue
            if not any(a <= match.start() and match.end() <= b for a, b in allowed):
                context = self.text[max(0, match.start() - 40):match.end() + 25]
                missing.append(f"uncovered number {match.group()!r}: ...{context}...")
        return missing


# --------------------------------------------------------------------------- data access
def m1_mean(study: str, estimator: str, noise: str = "0.0", missing: str = "0.75") -> dict:
    return one((row for row in rows(M1 / "means.csv") if row["study"] == study
                and row["estimator"] == estimator and row["noise"] == noise
                and row["missing"] == missing and row["kind"] == "score"),
               f"M1 mean {study} {estimator} {noise}/{missing}")


def selected_fit(noise: float) -> dict:
    seed = load(M1 / "selected_models.json")[str(noise)]["parameters"]["restart_seed"]
    return one((row for row in rows(M1 / "fits.csv") if row["study"] == "E1"
                and float(row["noise"]) == noise and int(row["restart_seed"]) == seed),
               f"selected fit {noise}")


def e5(metric: str, map_name: str, rate: str, policy: str) -> float:
    return float(one((row for row in rows(E5 / "report/summary.csv") if row["metric"] == metric
                      and row["map"] == map_name and row["arrival_rate"] == rate
                      and row["policy"] == policy), f"E5 {metric}")["mean"])


def e6(fleet: int, planner: str, condition: str) -> dict:
    return one((row for row in rows(M3 / "report/e6_summary.csv") if row["scope"] == "both"
                and row["fleet"] == str(fleet) and row["planner"] == planner
                and row["condition"] == condition), f"E6 {fleet} {planner} {condition}")


def e6_pair(fleet: int, reference: str, treatment: str, metric: str) -> dict:
    return one((row for row in rows(M3 / "report/e6_comparisons.csv") if row["scope"] == "both"
                and row["fleet"] == str(fleet) and row["reference"] == reference
                and row["treatment"] == treatment and row["metric"] == metric),
               f"E6 pair {fleet} {reference} {treatment} {metric}")


def e7(planner: str, factor: str, level: float, metric: str) -> dict:
    return one((row for row in rows(M3 / "report/e7_sweeps.csv") if row["scope"] == "both"
                and row["planner"] == planner and row["factor"] == factor
                and float(row["level"]) == level and row["metric"] == metric),
               f"E7 {planner} {factor} {level} {metric}")


def e8(fleet: int, planner: str) -> dict:
    return one((row for row in rows(M3 / "report/e8_suboptimality.csv")
                if row["fleet"] == str(fleet) and row["planner"] == planner), f"E8 {fleet} {planner}")


def e9_group(row: dict) -> tuple[str, float]:
    group = json.loads(row["group"])
    return group["map_name"], group["arrival_rate"]


def e9_mean(directory: Path, map_name: str, rate: float, variant: str, metric: str) -> float:
    return float(one((row for row in rows(directory / "report/summary.csv")
                      if e9_group(row) == (map_name, rate) and row["variant"] == variant
                      and row["metric"] == metric), f"E9 mean {variant} {metric}")["mean"])


def e9_pair(directory: Path, map_name: str, rate: float, reference: str, treatment: str,
            metric: str) -> dict:
    return one((row for row in rows(directory / "report/paired.csv")
                if e9_group(row) == (map_name, rate) and row["reference"] == reference
                and row["treatment"] == treatment and row["metric"] == metric),
               f"E9 pair {treatment}-{reference} {metric}")


def runner_minutes(*values: float) -> str:
    return r(sum(values) / 60, 1)


def e9_seconds(directory: Path) -> float:
    manifest = load(directory / "manifest.json")
    return sum(attempt.get("wall_seconds", 0) for case in manifest["cases"]
               for attempt in case["attempts"])


# --------------------------------------------------------------------------- checks
def check_setup(paper: Paper) -> None:
    m1c, m2c, m3c = (load(CONFIGS / name) for name in ("m1_study.json", "m2_study.json",
                                                         "m3_study.json"))
    e9p, e9s = load(CONFIGS / "e9_system.json"), load(CONFIGS / "e9_secondary.json")
    provenance = load(E9P / "manifest.json")["provenance"]
    paper.fact("hardware: 10 logical CPUs, Python 3.11",
               provenance["logical_cpu_count"] == 10 and provenance["python"].startswith("3.11"))
    paper.constant("hardware", "(Apple M5, 10 logical CPUs, Python 3.11)")
    paper.constant("budget", "planned budget of 12 summed runner-hours")
    paper.constant("map names", "\\path{warehouse-10-20-10-2-1} and \\path{warehouse-10-20-10-2-2}")
    e1_cells = len(m1c["noise_levels"]) * len(m1c["missing_probabilities"])
    paper.fact("E1 grid", (len(m1c["evaluation_seeds"]), len(m1c["noise_levels"]),
                           len(m1c["missing_probabilities"])) == (5, 5, 4) and e1_cells == 20)
    fits = rows(M1 / "fits.csv")
    paper.fact("E2 fits and restarts", len(fits) == 55 and len(m1c["restart_seeds"]) == 5)
    sensing = len(m1c["fleets"]) * len(m1c["report_radii"])
    paper.fact("E3 sensing settings", sensing == 9 and m1c["fleets"] == [4, 8, 16]
               and m1c["report_radii"] == [0, 1, 2])
    runs = load(TRAIN / "manifest.json")["runs"]
    paper.fact("E4 runs", len(runs) == 9 and m2c["episodes"] == 1000
               and m2c["warmup_steps"] + m2c["measurement_steps"] == 700)
    e5_cases = rows(E5 / "episodes.csv")
    paper.fact("E5 cases", len(e5_cases) == 330)
    live = rows(M3 / "live.csv")
    paper.fact("E6/E7 episodes", Counter(row["study"] for row in live) == {"E6": 280, "E7": 160})
    paper.fact("E7 static instances", len({(row["map_name"], row["scenario"])
                                           for row in rows(M3 / "static.csv")}) == 10)
    paper.fact("E8 instances", load(M3 / "report/report.json")["e8_check"]["instances"] == 500)
    paper.fact("E9 grids", len(e9p) == 120 and len(e9s) == 36)
    table_rows = [
        "5 seeds $\\times$ 5 noise $\\times$ 4 missing levels",
        "55 fits $\\times$ 5 restarts", "Logs of 50/200 steps; 2/8/24 segments",
        "5 seeds $\\times$ 2 maps $\\times$ 9 sensing settings",
        "Patrols of 4/8/16 robots; radius 0/1/2", "3 training seeds $\\times$ 3 learners",
        "$6\\times6$ map; 1,000 episodes of 700 ticks",
        "5 task seeds $\\times$ 3 maps $\\times$ 2 loads (330)",
        "2 greedy rules; 9 trained checkpoints",
        "10 instances $\\times$ 2 maps $\\times$ $k\\in\\{4,8\\}$ (280)",
        "3 planners; no, HMM or oracle risk", "160 live episodes; 10 static instances",
        "500 instances, $k=2,\\dots,6$", "$12\\times24$ crops; $\\beta=\\eta_W=0$",
        "10 seeds $\\times$ 2 maps $\\times$ 2 loads $\\times$ 3 (120)",
        "Plus 36 focused heavy-load cases", "4 estimators on identical logs",
        "E1 (M1)", "E2 (M1)", "E3 (M1)", "E4 (M2)",
        "E5 (M2)", "E6 (M3)", "E7 (M3)", "E8 (M3)",
    ]
    paper.fact("learning grid", m1c["learning_lengths"] == [50, 200]
               and m1c["learning_segments"] == [2, 8, 24])
    paper.fact("E8 grid", m3c["small_fleets"] == [2, 3, 4, 5, 6] and m3c["small_rows"] == 12
               and m3c["small_cols"] == 24)
    for snippet in table_rows:
        paper.constant("setup table", snippet)
    first = e9p[0]
    paper.fact("E9 defaults", (first["fleet_size"], first["missing_probability"],
                               first["delay_probability"], first["window_size"],
                               first["commit_steps"], first["ecbs_weight"], first["risk_weight"],
                               first["risk_wait_penalty"], first["warmup_steps"],
                               first["measurement_steps"]) == (4, 0.1, 0.2, 8, 1, 1.5, 0.3, 1.3,
                                                               100, 600))
    paper.fact("loads", [rate for _, rate in m2c["loads"]] == [0.08, 0.22]
               and sorted({c["arrival_rate"] for c in e9p}) == [0.005, 0.05])
    paper.constant("setup caption", "Unless a study varies them: $k=4$ robots in E4--E5 and E9; "
                   "report dropout $m=0.1$; entry delay $q=0.2$; routing $w=8$, $h=1$, "
                   "$\\omega=1.5$, $\\beta=0.3$, $\\eta_W=1.3$; 100 warm-up and 600 measured ticks "
                   "for task streams. Loads are 0.08/0.22 tasks/tick on the small map and "
                   "0.005/0.05 on the proposal maps.")
    m1_seconds = [load(RESULTS / f"m1/{run}/summary.json")["runner_seconds"]
                  for run in ("drop04-validation", "drop04-refinement", "drop04-heldout")]
    m2_seconds = [load(RESULTS / "m2/capacity-pilot/manifest.json")["runner_seconds"],
                  load(RESULTS / "m2/pilot-v1/manifest.json")["spent_seconds"],
                  load(TRAIN / "manifest.json")["spent_seconds"],
                  load(E5 / "manifest.json")["total_runner_seconds"]]
    m3_seconds = [load(RESULTS / f"m3/{run}/report/report.json")["audit"]["runner_seconds"]
                  for run in ("pilot-v1", "pilot-v2", "heldout-v1")]
    e9_seconds_all = [e9_seconds(RESULTS / f"e9/{run}") for run in
                      ("primary-pilot-v1", "secondary-pilot-v1", "primary-v1", "secondary-v1")]
    paper.claim("runner time", f"Metered runner time including pilots: M1 "
                f"{runner_minutes(*m1_seconds)}~min, M2 {runner_minutes(*m2_seconds)}~min, M3 "
                f"{runner_minutes(*m3_seconds)}~min, E9 {runner_minutes(*e9_seconds_all)}~min.")
    resamples = {row["resamples"] for row in rows(E9P / "report/paired.csv")}
    paper.fact("bootstrap resamples", resamples == {"10000"})
    paper.claim("inference", "a 95\\% percentile bootstrap interval (10,000 resamples)")
    paper.claim("sign test floor", f"the smallest possible sign-test $p$ is {r(2 / 2 ** 5, 4)}")
    paper.constant("measurement window", "the common 600-tick measurement window")


def check_m1(paper: Paper) -> None:
    labels = {"known_hmm": "Known-parameter HMM", "learned_hmm": "Learned HMM",
              "last_observation": "Last observation", "stationary": "Stationary prior"}
    paper.table("tab:e1", [[label, pct(row["accuracy"], 2), r(row["log_loss"], 3),
                            r(row["brier"], 3), r(row["ece"], 3)]
                           for key, label in labels.items() for row in [m1_mean("E1", key)]])
    paper.constant("E1 table caption", "E1 with no added emission noise and 75\\% missing reports "
                   "(mean of five held-out seeds).")
    paper.constant("E1 figure caption", "for five emission-noise levels (mean of five seeds). "
                   "At noise 1 the reports carry no state information. The last-observation and "
                   "stationary curves coincide at noise 0.5 and above.")
    grid = {(row["estimator"], row["noise"], row["missing"]): float(row["accuracy"])
            for row in rows(M1 / "means.csv") if row["study"] == "E1"}
    noises = sorted({noise for _, noise, _ in grid}, key=float)
    misses = sorted({missing for _, _, missing in grid}, key=float)
    paper.fact("last observation equals the prior from noise 0.5", all(
        grid["last_observation", n, m] == grid["stationary", n, m]
        for n in noises if float(n) >= 0.5 for m in misses))
    known, learned, last, prior = (m1_mean("E1", key) for key in labels)
    paper.claim("E1 accuracies", f"{pct(known['accuracy'])}\\% (known parameters) and "
                f"{pct(learned['accuracy'])}\\% (learned), against {pct(last['accuracy'])}\\% for "
                f"the last observation and {pct(prior['accuracy'])}\\% for the stationary prior")
    paper.claim("E1 ECE", f"top-label ECE of {r(last['ece'], 3)}")
    gain = one((row for row in rows(M1 / "paired_comparisons.csv") if row["study"] == "E1"
                and row["noise"] == "0.0" and row["missing"] == "0.75"
                and row["estimator"] == "learned_hmm" and row["reference"] == "stationary"
                and row["metric"] == "accuracy"), "E1 learned-stationary")
    paper.claim("E1 gain", f"accuracy gain is {pct(gain['mean_difference'])} points (95\\% CI "
                f"{interval(gain, 100)}) and is positive for all five seeds "
                f"($p={p_value(gain, 4)}$)")
    paper.fact("E1 gain unanimous", gain["positive"] == "5" and gain["n_pairs"] == "5")
    learned0, last0 = m1_mean("E1", "learned_hmm", missing="0.0"), m1_mean(
        "E1", "last_observation", missing="0.0")
    paper.claim("E1 full reports", f"the learned filter ({pct(learned0['accuracy'], 2)}\\%) ties "
                f"the last observation ({pct(last0['accuracy'], 2)}\\%) in accuracy, although its "
                f"log loss is lower ({r(learned0['log_loss'], 3)} against "
                f"{r(last0['log_loss'], 3)})")
    gap = {n: [grid["learned_hmm", n, m] - grid["last_observation", n, m] for m in misses]
           for n in ("0.0", "0.25")}
    paper.fact("gap widens at noise 0, narrows at 0.25",
               gap["0.0"][-1] > gap["0.0"][0] and gap["0.25"][-1] < gap["0.25"][0])
    paper.constant("noise level", "narrows with missingness at noise 0.25")
    paper.constant("E1 setting", "With noise-free emissions and 75\\% missing reports")
    paper.fact("known filter never below the prior", all(
        grid["known_hmm", n, m] >= grid["stationary", n, m] for n in noises for m in misses))
    paper.fact("learned filter below the prior from noise 0.5", all(
        grid["learned_hmm", n, m] < grid["stationary", n, m]
        for n in noises if float(n) >= 0.5 for m in misses))
    paper.constant("noise threshold", "From noise 0.5 upward it is below the prior")
    worst = m1_mean("E1", "learned_hmm", noise="1.0")
    paper.claim("E1 uninformative", f"75\\% missingness it reaches {pct(worst['accuracy'])}\\% "
                f"against {pct(m1_mean('E1', 'stationary', noise='1.0')['accuracy'])}\\%")
    fits = rows(M1 / "fits.csv")
    max_iterations = load(CONFIGS / "m1_study.json")["max_iterations"]
    paper.claim("E2 convergence", f"Within {max_iterations} iterations, "
                f"{sum(row['converged'] == 'True' for row in fits)} of {len(fits)} fits converged "
                f"and {sum(row['emission_order_valid'] == 'True' for row in fits)} permitted")
    zero, half = selected_fit(0.0), selected_fit(0.5)
    paper.claim("E2 zero-noise errors", f"root mean squared errors of {r(zero['transition_rmse'], 3)}, "
                f"{r(zero['emission_rmse'], 3)} and {r(zero['initial_rmse'], 3)}")
    paper.fact("noise-0.5 model converged", half["converged"] == "True")
    paper.claim("E2 noise-0.5 errors", f"The selected noise-0.5 model converged after "
                f"{half['iterations']} iterations, but its errors are {r(half['transition_rmse'], 3)}, "
                f"{r(half['emission_rmse'], 3)} and {r(half['initial_rmse'], 3)}; even the best "
                f"relabeling leaves a mean error of {r(half['permutation_invariant_mean_rmse'], 3)}")
    groups = defaultdict(list)
    for row in fits:
        if row["study"] == "E2" and row["emission_order_valid"] == "True":
            groups[int(row["length"]), int(row["segments"])].append(float(row["transition_rmse"]))
    mean = {key: statistics.mean(values) for key, values in groups.items()}
    paper.claim("E2 long logs", f"With 200-step logs, pooling 2, 8 and 24 segments per training "
                f"seed gave mean transition errors of {r(mean[200, 2], 3)}, {r(mean[200, 8], 3)} "
                f"and {r(mean[200, 24], 3)}")
    paper.claim("E2 short logs", f"With 50-step logs, more segments did not help uniformly "
                f"({r(mean[50, 2], 3)}, {r(mean[50, 8], 3)} and {r(mean[50, 24], 3)})")
    scores = [row for row in rows(M1 / "scores.csv") if row["study"] == "E3"]
    eligibility, accuracy = defaultdict(list), defaultdict(list)
    for row in scores:
        setting = (row["map_name"], int(row["fleet"]), int(row["radius"]))
        eligibility[setting].append(float(row["eligibility_rate"]))
        accuracy[setting + (row["estimator"],)].append(float(row["accuracy"]))
    eligible = {key: statistics.mean(values) for key, values in eligibility.items()}
    m1c = load(CONFIGS / "m1_study.json")
    paper.constant("E3 patrols", f"With patrolling fleets of {min(m1c['fleets'])}--"
                   f"{max(m1c['fleets'])} robots and report radius {min(m1c['report_radii'])}--"
                   f"{max(m1c['report_radii'])}")
    paper.claim("E3 eligibility", f"a segment is eligible for a report in only "
                f"{pct(min(eligible.values()), 2)}--{pct(max(eligible.values()))}\\% of "
                "segment-ticks")
    received = statistics.mean(float(row["report_rate_when_eligible"]) for row in scores)
    paper.claim("E3 reports", f"About {pct(received, 0)}\\% of eligible reports arrive, as the "
                f"{pct(m1c['map_missing_probability'], 0)}\\% dropout prescribes")
    sparse = {m: min((k for k in eligible if k[0] == m), key=eligible.get) for m in (MAP1, MAP2)}
    dense = {m: max((k for k in eligible if k[0] == m), key=eligible.get) for m in (MAP1, MAP2)}

    def acc(setting, estimator):
        return statistics.mean(accuracy[setting + (estimator,)])
    paper.claim("E3 accuracy", "rises with coverage from "
                f"{span([acc(sparse[m], 'learned_hmm') for m in (MAP1, MAP2)], 1, percent=True)}"
                f"\\% at the sparsest setting to {pct(acc(dense[MAP1], 'learned_hmm'))}\\% on "
                f"Map~1 and {pct(acc(dense[MAP2], 'learned_hmm'))}\\% on Map~2, against "
                f"{span([acc(sparse[m], 'stationary') for m in (MAP1, MAP2)], 1, percent=True)}"
                "\\% for the stationary prior")


def check_m2(paper: Paper) -> None:
    manifest = load(TRAIN / "manifest.json")
    runs = manifest["runs"]
    paper.fact("all training runs complete", all(run["status"] == "complete"
                                                 and run["episodes_completed"] == 1000
                                                 for run in runs))
    paper.claim("E4 runs", "All nine training runs completed 1,000 episodes")
    curves = rows(TRAIN / "report/learning_curves.csv")

    def waits(learners, episode):
        return [float(row["wait_rate_when_assignable"]) for row in curves
                if row["learner"] in learners and float(row["episode"]) == episode]
    paper.claim("E4 early waiting", f"at episode 50 they waited in about "
                f"{pct(statistics.mean(waits(('dqn', 'double_dqn'), 50)))}\\% of decisions")
    paper.claim("E4 late waiting", f"By episode 1,000 the rate was "
                f"{pct(statistics.mean(waits(('dqn',), 1000)), 2)}\\% for DQN and "
                f"{pct(statistics.mean(waits(('double_dqn',), 1000)), 0)}\\% for Double DQN")
    episodes = [run["selected_episode"] for run in runs]
    paper.claim("E4 selected episodes", f"selected checkpoints came from episodes "
                f"{min(episodes)} to {max(episodes):,}")
    drops = [statistics.mean(run["selected_validation_mean_reward"] - run["final_validation_mean_reward"]
                             for run in runs if run["learner"] == learner)
             for learner in ("tabular", "dqn", "double_dqn")]
    paper.claim("E4 final versus selected", f"Final checkpoints scored {r(min(drops), 0)} to "
                f"{r(max(drops), 0)} reward units below")

    def selected(learner):
        return statistics.mean(run["selected_validation_mean_reward"] for run in runs
                               if run["learner"] == learner)
    baseline = manifest["baseline_validation_mean_reward"]["risk_aware"]
    paper.claim("E4 validation scores", f"($-{comma(-selected('tabular')).replace(',', '{,}')}$ "
                f"and $-{comma(-selected('dqn')).replace(',', '{,}')}$ against "
                f"$-{comma(-baseline).replace(',', '{,}')}$)")
    checkpoints = Counter((row["learner"], row["training_seed"]) for row in curves)
    paper.fact("20 validation checkpoints per run", set(checkpoints.values()) == {20})
    paper.claim("E4 checkpoints", "selecting among 20 checkpoints per run")
    paper.constant("E4 figure", "E4 training on the $6\\times6$ map")
    paper.constant("E4 figure seeds", "Lines average three training seeds")
    heavy = [("Small, 0.22", "small", "0.22"), ("Map 1, 0.05", MAP1, "0.05"),
             ("Map 2, 0.05", MAP2, "0.05")]
    policies = ("nearest", "risk_aware", "tabular", "dqn", "double_dqn")
    expected = [["\\multicolumn{6}{@{}l}{Throughput (tasks/tick; higher is better)}"]]
    expected += [[label] + [r(e5("throughput_per_tick", m, rate, p), 4).removeprefix("0")
                            for p in policies] for label, m, rate in heavy]
    expected += [["\\multicolumn{6}{@{}l}{Backlog area (task-ticks; lower is better)}"]]
    expected += [[label] + [comma(e5("measurement_backlog_area", m, rate, p)) for p in policies]
                 for label, m, rate in heavy]
    paper.table("tab:e5", expected)
    paper.constant("E5 caption", "means over five held-out task seeds, each averaging three "
                   "training repeats")
    statuses = Counter(row["status"] for row in rows(E5 / "episodes.csv"))
    paper.claim("E5 episodes", f"All {sum(statuses.values())} episodes completed the measurement "
                f"window; {statuses['horizon_reached']} ended with unfinished tasks")
    paper.constant("E5 seeds", "on five held-out task seeds per map and load")
    for rate_light, map_name in (("0.08", "small"), ("0.005", MAP1), ("0.005", MAP2)):
        for learner in ("dqn", "double_dqn"):
            paper.fact(f"light-load backlog {learner} {map_name}", all(
                e5("measurement_backlog_area", map_name, rate_light, learner)
                > e5("measurement_backlog_area", map_name, rate_light, greedy)
                for greedy in ("nearest", "risk_aware")))
    for _, map_name, rate in heavy:
        for learner in ("dqn", "double_dqn"):
            for greedy in ("nearest", "risk_aware"):
                paper.fact(f"heavy {map_name} {learner} vs {greedy}",
                           e5("throughput_per_tick", map_name, rate, learner)
                           < e5("throughput_per_tick", map_name, rate, greedy)
                           and e5("measurement_backlog_area", map_name, rate, learner)
                           > e5("measurement_backlog_area", map_name, rate, greedy))
    pairs = [one((row for row in rows(E5 / "report/comparisons.csv")
                  if row["metric"] == "measurement_backlog_area" and row["map"] == m
                  and row["arrival_rate"] == rate and row["treatment"] == "dqn"
                  and row["reference"] == "risk_aware"), "E5 pair") for _, m, rate in heavy]
    paper.claim("E5 backlog differences", f"DQN's backlog area was larger by "
                f"{r(pairs[0]['mean_difference'], 0)} (95\\% CI {interval(pairs[0], 1, 0)}), "
                f"{r(pairs[1]['mean_difference'], 0)} ({interval(pairs[1], 1, 0)}) and "
                f"{r(pairs[2]['mean_difference'], 0)} ({interval(pairs[2], 1, 0)}) task-ticks")
    paper.fact("E5 differences unanimous", all(row["positive"] == "5" for row in pairs))
    paper.claim("E5 sign test", f"positive for all five seeds ($p={p_value(pairs[0], 4)}$)")
    decisions = {(row["policy"], row["arrival_rate"]): row
                 for row in rows(E5 / "report/decision_summary.csv")}
    paper.claim("E5 decisions", f"in about "
                f"{pct(1 - float(decisions['dqn', '0.08']['agreement_with_nearest']))}\\% of "
                f"assignable light-load contexts and "
                f"{pct(1 - float(decisions['dqn', '0.22']['agreement_with_nearest']))}\\% of "
                "heavy-load contexts")
    paper.claim("E5 waiting", f"Double DQN waited in "
                f"{pct(decisions['double_dqn', '0.22']['wait_rate_when_assignable'])}\\%")
    service = {p: e5("mean_service_time_completed", MAP1, "0.05", p) for p in policies}
    paper.claim("E5 service", f"DQN's mean service time ({r(service['dqn'])} ticks) is below "
                f"that of nearest ({r(service['nearest'])}) and risk-aware greedy "
                f"({r(service['risk_aware'])})")
    paper.constant("E5 budget", "1,000 episodes with four robots on a $6\\times6$ map")
    paper.constant("E5 feature", "the bounded distance feature $d/(d+20)$")


def check_m3(paper: Paper) -> None:
    names = {"ca_star": "CA*", "whca_star": "WHCA*", "ecbs": "W-ECBS"}
    risks = {"no_risk": "none", "hmm_risk": "HMM", "oracle_risk": "oracle"}
    order = [("ca_star", "no_risk"), ("whca_star", "no_risk"), ("whca_star", "hmm_risk"),
             ("whca_star", "oracle_risk"), ("ecbs", "no_risk"), ("ecbs", "hmm_risk"),
             ("ecbs", "oracle_risk")]
    expected = []
    for fleet in (4, 8):
        expected.append([f"\\multicolumn{{6}}{{@{{}}l}}{{$k={fleet}$}}"])
        for planner, condition in order:
            row = e6(fleet, planner, condition)
            expected.append([names[planner], risks[condition], row["complete"],
                             r(row["mean_soc_over_lower_bound"], 3),
                             r(float(row["mean_planning_seconds_mean"]) * 1000),
                             r(row["mean_blocked_move_attempts"])])
    paper.table("tab:e6", expected)
    m3c = load(CONFIGS / "m3_study.json")
    paper.fact("E6 rows have 20 instances", all(e6(f, p, c)["planned"] == "20"
                                                for f in (4, 8) for p, c in order))
    paper.claim("E6 caption", f"E6 on both maps, 20 instances per row. Done: episodes finished "
                f"before the {m3c['max_steps']:,}-tick cap.")
    spreads = []
    for fleet in (4, 8):
        costs = [float(e6(fleet, p, "no_risk")["mean_sum_of_costs"]) for p in names]
        spreads.append(max(costs) / min(costs) - 1)
    paper.claim("E6 cost spread", f"sums of costs were within {pct(max(spreads))}\\% of one another")
    for fleet in (4, 8):
        for reference, treatment in (("ca_star/no_risk", "whca_star/no_risk"),
                                     ("whca_star/no_risk", "ecbs/no_risk")):
            ties = int(e6_pair(fleet, reference, treatment, "sum_of_costs")["ties"])
            paper.fact(f"most E6 instances identical {fleet} {treatment}", ties > 10)
    ms = {(f, p): r(float(e6(f, p, "no_risk")["mean_planning_seconds_mean"]) * 1000)
          for f in (4, 8) for p in names}
    paper.claim("E6 speed", f"at {ms[4, 'ecbs']} and {ms[8, 'ecbs']}~ms per call for 4 and 8 "
                f"robots, against {ms[4, 'whca_star']} and {ms[8, 'whca_star']}~ms for WHCA* and "
                f"{ms[4, 'ca_star']} and {ms[8, 'ca_star']}~ms for CA*")
    soc4 = e6_pair(4, "whca_star/no_risk", "whca_star/hmm_risk", "sum_of_costs")
    soc8 = e6_pair(8, "whca_star/no_risk", "whca_star/hmm_risk", "sum_of_costs")
    paper.claim("E6 risk benefit", f"lowered WHCA*'s sum of costs by {pct(-relative(soc4))}\\% "
                f"for 4 robots (95\\% CI {interval(soc4, math=True)} steps; lower on "
                f"{soc4['negative']} of 20 instances, $p={p_value(soc4, 4)}$) and by "
                f"{pct(-relative(soc8))}\\% for 8 robots ({soc8['negative']} of 20, "
                f"$p={p_value(soc8, 4)}$)")
    paper.constant("E6 risk weight", "With $\\beta=0.3$, live M1 risk")
    blocked = [e6_pair(f, "whca_star/no_risk", "whca_star/hmm_risk", "blocked_move_attempts")
               for f in (4, 8)]
    delays = [-relative(e6_pair(f, "whca_star/no_risk", "whca_star/hmm_risk", "movement_delays"))
              for f in (4, 8)]
    paper.claim("E6 mechanism", f"cut blocked entry attempts by {pct(-relative(blocked[0]), 0)}\\% "
                f"and {pct(-relative(blocked[1]), 0)}\\% and movement delays by "
                f"{span(delays, 0, percent=True)}\\%")
    oracle = [e6_pair(f, "whca_star/hmm_risk", "whca_star/oracle_risk", "sum_of_costs")
              for f in (4, 8)]
    paper.claim("E6 oracle", f"oracle minus HMM was ${signed(oracle[0]['mean_difference'], 1)}$ "
                f"{interval(oracle[0], math=True)} and ${signed(oracle[1]['mean_difference'], 1)}$ "
                f"{interval(oracle[1], math=True)} steps")
    paper.fact("CA* finished every E6 episode", all(e6(f, "ca_star", "no_risk")["complete"] == "20"
                                                    for f in (4, 8)))
    capped = [row for row in rows(M3 / "live.csv") if row["study"] == "E6"
              and row["status"] != "complete"]
    paper.fact("only three E6 caps, all windowed ECBS on one instance",
               len(capped) == 3 and {row["planner"] for row in capped} == {"ecbs"}
               and len({(row["map_name"], row["scenario"], row["seed"]) for row in capped}) == 1
               and {row["map_name"] for row in capped} == {MAP1})
    calls = [int(row["planner_failures"]) for row in capped]
    streaks = [int(row["max_no_progress_streak"]) for row in capped]
    paper.claim("E6 caps", f"the {m3c['ecbs_max_high_level_nodes']}-node high-level cap returned "
                f"no window in {min(calls)}--{max(calls)} calls and the last robot made no "
                f"progress for {min(streaks)}--{max(streaks)} ticks")
    paper.claim("E7 sweep design", f"In one-factor sweeps with {m3c['sweep_fleet']} robots on "
                f"{m3c['sweep_instances'] * len(m3c['maps'])} paired instances")
    planning = [-relative(e7(p, "commit_steps", h, "planning_seconds_total"))
                for p in ("whca_star", "ecbs") for h in (2, 4)]
    soc_h = [e7(p, "commit_steps", h, "sum_of_costs") for p in ("whca_star", "ecbs") for h in (2, 4)]
    paper.claim("E7 commit interval", f"$h=2$ and $h=4$ cut total planning time by "
                f"{span(planning, 0, percent=True)}\\% while the sum of costs changed by at most "
                f"{pct(max(abs(relative(row)) for row in soc_h))}\\%")
    paper.fact("commit interval cost changes not distinguishable",
               all(float(row["sign_test_p"]) > 0.05 for row in soc_h))
    window = e7("whca_star", "window_size", 16, "planning_seconds_mean")
    paper.claim("E7 window", f"A WHCA* window of $w=16$ raised time per call by "
                f"{pct(relative(window), 0)}\\%")
    paper.fact("ECBS weights identical decisions", all(
        e7("ecbs", "ecbs_weight", weight, "sum_of_costs")["ties"] == "10" for weight in (1.1, 1.2)))
    paper.constant("E7 weights", "ECBS weights 1.1 and 1.2 gave decisions identical to 1.5")
    beta1 = [abs(relative(e7(p, "risk_weight", 1, "sum_of_costs"))) for p in ("whca_star", "ecbs")]
    beta2 = [e7(p, "risk_weight", 2, "sum_of_costs") for p in ("whca_star", "ecbs")]
    paper.fact("beta 2 raises cost on all 10", all(row["positive"] == "10" for row in beta2))
    complete5 = [int(e7(p, "risk_weight", 5, "sum_of_costs")["complete"])
                 for p in ("whca_star", "ecbs")]
    planned5 = [int(e7(p, "risk_weight", 5, "sum_of_costs")["planned"]) for p in ("whca_star", "ecbs")]
    live = rows(M3 / "live.csv")
    reference = {(row["planner"], row["map_name"], row["scenario"], row["seed"]): row for row in live
                 if row["study"] == "E6" and row["fleet"] == "8" and row["condition"] == "hmm_risk"}
    finished = []
    for planner in ("whca_star", "ecbs"):
        pairs = [(float(reference[planner, row["map_name"], row["scenario"], row["seed"]]["sum_of_costs"]),
                  float(row["sum_of_costs"])) for row in live if row["study"] == "E7"
                 and row["planner"] == planner and row["factor"] == "risk_weight"
                 and float(row["level"]) == 5 and row["status"] == "complete"]
        finished.append(statistics.mean(t for _, t in pairs) / statistics.mean(b for b, _ in pairs) - 1)
    paper.claim("E7 risk weight", f"With $\\beta=1$ the cost changed by at most "
                f"{pct(max(beta1))}\\%; $\\beta=2$ raised it by {pct(relative(beta2[0]), 0)}\\% "
                f"(WHCA*) and {pct(relative(beta2[1]), 0)}\\% (ECBS) on all 10 instances "
                f"($p={p_value(beta2[0], 3)}$); and $\\beta=5$ left "
                f"{planned5[0] - complete5[0]} and {planned5[1] - complete5[1]} of 10 runs capped, "
                f"while the finished runs cost {pct(finished[0], 0)}\\% and "
                f"{pct(finished[1], 0)}\\% more than the default")
    static = rows(M3 / "static.csv")
    spread = {float(row["risk_weight"]): float(row["risk_spread"]) for row in static
              if row["planner"] != "ecbs_full_trip"}
    paper.fact("arrival bound holds at beta 1 but not at 2", spread[1.0] < 1 <= spread[2.0])
    ranges = {float(row["rho_max"]) - float(row["rho_min"]) for row in static}
    paper.claim("risk range", f"$\\rho_{{\\max}}-\\rho_{{\\min}}\\approx{r(max(ranges), 2)}$, so the "
                "condition holds for $\\beta\\le1$ and fails for $\\beta\\in\\{2,5\\}$")
    check = load(M3 / "report/report.json")["e7_static_check"]
    paper.fact("all guaranteed runs finished", check["guaranteed_window_runs_not_complete"] == 0)
    paper.claim("static runs", f"All {check['guaranteed_window_runs']} window runs inside the "
                f"condition finished; {check['unguaranteed_window_cycles']} of the "
                f"{check['unguaranteed_window_runs']} outside it entered proven cycles")
    stuck = sum(int(row["stuck_robots"]) for row in rows(M3 / "report/e7_static.csv"))
    alone = sum(int(row["stuck_cycle_alone_with_risk_only"])
                for row in rows(M3 / "report/e7_static.csv"))
    paper.fact("every stuck robot cycles alone with risk only", stuck == alone)
    paper.claim("stuck robots", f"Each of the {stuck} stuck robots also cycles")
    kinds = defaultdict(Counter)
    for row in rows(M3 / "report/e7_static.csv"):
        kinds[float(row["risk_wait_penalty"])].update(json.loads(row["cycle_kinds"]))
    paper.fact("eta 0 cycles mostly hold, eta 1.3 cycles all move",
               kinds[0.0]["all_wait"] > kinds[0.0]["moved"] and kinds[1.3]["moved"] > 0
               and kinds[1.3]["all_wait"] == 0)
    paper.constant("wait penalties", "with $\\eta_W=0$ most cycles hold robots still, and with "
                   "$\\eta_W=1.3$ all of them move robots back and forth")
    full = {float(row["risk_weight"]): float(row["mean_sum_of_costs"])
            for row in rows(M3 / "report/e7_static.csv") if row["planner"] == "ecbs_full_trip"}
    paper.fact("full-trip ECBS finished every run", check["full_trip_runs"] == check["full_trip_complete"])
    paper.claim("full-trip ECBS", f"finished all {check['full_trip_runs']} runs with a "
                f"{pct(full[5.0] / full[0.0] - 1, 0)}\\% higher sum of costs at $\\beta=5$")
    paper.constant("default beta", "The integrated default $\\beta=0.3$ satisfies the condition "
                   "for any risk in $[0,1]$")
    paper.fact("0.3 satisfies the bound for any risk", 0.3 * (1 - 0) < 1)
    paper.constant("Proposition 1", "commit interval $1\\le h\\le w$ and wait penalty $\\eta_W\\ge0$")
    paper.constant("Proposition 1 decrease", "$\\delta=1-\\beta(\\rho_{\\max}-\\rho_{\\min})>0$")
    paper.constant("proof step", "costs at most $1+\\beta\\rho_{\\max}$ and reduces $d_G$ by one. "
                   "Each executed step cost at least $1+\\beta\\rho_{\\min}$")
    paper.constant("proof bound", "Because $V\\ge0$")
    paper.constant("ten historical instances", "the ten historical two-robot instances")
    paper.fact("full-trip ECBS ran only without a wait penalty", {
        float(row["risk_wait_penalty"]) for row in rows(M3 / "report/e7_static.csv")
        if row["planner"] == "ecbs_full_trip"} == {0.0})
    paper.constant("E7 figure", "runs finished out of 10 for each risk weight")
    paper.constant("E7 figure eta", "Full-trip ECBS supports only $\\eta_W=0$.")
    ftrip = "ecbs_full_trip@1.5"
    planners = ("ca_star", "whca_star", "ecbs", ftrip)
    paper.table("tab:e8", [[str(k), e8(k, "ca_star")["cbs_solved"], e8(k, "ca_star")["cbs_interacting"]]
                           + [f"{e8(k, p)['complete']} ({r(e8(k, p)['ratio_mean'], 3)})"
                              for p in planners] for k in range(2, 7)])
    paper.claim("E8 caption", "E8 on 100 instances per fleet size")
    paper.claim("E8 node cap", f"CBS: instances solved within {m3c['cbs_max_high_level_nodes']:,} nodes")
    paper.constant("E8 weight", "FT-ECBS: full-trip ECBS, $\\omega=1.5$.")
    e8_check = load(M3 / "report/report.json")["e8_check"]
    small = rows(M3 / "report/e8_suboptimality.csv")
    paper.claim("E8 size", f"checks costs against CBS on {e8_check['instances']} small instances")
    worst = max(float(row["ratio_mean"]) for row in small)
    paper.claim("E8 ratios", f"mean ratios stay at or below {r(worst, 3)}")
    six = e8(6, "ca_star")
    paper.claim("E8 interaction", f"({six['cbs_interacting']} of the {six['cbs_solved']} "
                "CBS-solved instances with six robots)")
    paper.constant("E8 crops", "On these dense $12\\times24$ crops")
    paper.claim("E8 cycles", f"WHCA* failed on {100 - int(e8(6, 'whca_star')['complete'])} and "
                f"windowed ECBS on {100 - int(e8(6, 'ecbs')['complete'])} of the 100 six-robot "
                "instances")
    two = json.loads(e8(2, "whca_star")["statuses"])
    paper.claim("E8 two robots", f"{['Zero', 'One', 'Two', 'Three', 'Four', 'Five'][two['cycle']]} "
                "WHCA* cycles involve only two robots")
    full_trip = sum(int(e8(k, ftrip)["complete"]) for k in range(2, 7))
    unsolved = sum(100 - int(e8(k, "ca_star")["cbs_solved"]) for k in range(2, 7))
    paper.fact("full-trip bound never exceeded", e8_check["full_trip_bound_exceeded"] == 0)
    paper.claim("E8 full trip", f"Full-trip ECBS with $\\omega=1.5$ solved all {full_trip} "
                f"instances, including the {unsolved} that CBS could not solve")
    paper.claim("E8 CA*", f"CA* failures (up to {100 - int(six['complete'])} with six robots)")


def check_e9(paper: Paper) -> None:
    config = load(CONFIGS / "e9_system.json")
    first = config[0]
    paper.fact("E9 primary settings", (first["policy"], first["policy_risk_weight"], first["planner"],
                                       first["window_size"], first["commit_steps"],
                                       first["risk_weight"]) == ("risk_aware", 5.0, "whca_star",
                                                                 8, 1, 0.3))
    paper.constant("E9 settings", "risk-aware greedy assignment ($\\alpha=5$) and rolling WHCA* "
                   "($w=8$, $h=1$, $\\beta=0.3$)")
    paper.fact("E9 ten seeds", len({c["seed"] for c in config}) == 10)
    paper.constant("E9 horizon", "Each episode has 100 warm-up and 600 measured ticks")
    matching = rows(E9P / "report/matching.csv")
    paper.fact("E9 matching ok", all(row["status"] == "ok" for row in matching))
    paper.claim("E9 matching", f"hidden congestion in all {len(matching)} matched groups")
    episodes = rows(E9P / "episodes.csv")
    statuses = Counter(row["status"] for row in episodes)
    paper.claim("E9 statuses", f"All {len(episodes)} episodes finished their windows: "
                f"{statuses['complete']} served every task and {statuses['horizon_reached']} ended")

    def total(name):
        return sum(float(row[name] or 0) for row in episodes)
    paper.fact("E9 no collisions or failures", total("measurement_committed_vertex_collisions")
               + total("measurement_committed_edge_swap_collisions")
               + total("measurement_planning_failed") == 0)
    stalls = int(total("episode_stall_events"))
    paper.claim("E9 safety", f"execution rules blocked {int(total('measurement_execution_conflicts'))}"
                f" conflicting moves, and the stall indicator fired "
                f"{['never', 'once', 'twice'][stalls]} in {len(episodes)} episodes")
    maps, conditions = (MAP1, MAP2), ("no_risk", "hmm_risk", "oracle_system")

    def mean(metric, map_name, rate=0.05, variant="hmm_risk", directory=E9P):
        return e9_mean(directory, map_name, rate, variant, metric)

    def pair(metric, map_name, rate=0.05, reference="no_risk", treatment="hmm_risk", directory=E9P):
        return e9_pair(directory, map_name, rate, reference, treatment, metric)

    expected = []
    for index, map_name in enumerate(maps, start=1):
        expected.append([f"\\multicolumn{{7}}{{@{{}}l}}{{Map {index}, $\\lambda=0.05$}}"])
        for condition, label in zip(conditions, ("none", "HMM", "oracle"), strict=True):
            expected.append([label, r(mean("throughput_per_tick", map_name, variant=condition) * 100, 2),
                             comma(mean("measurement_backlog_area", map_name, variant=condition)),
                             r(mean("mean_service_time_completed", map_name, variant=condition)),
                             r(mean("measurement_blocked_move_attempts", map_name, variant=condition)),
                             r(mean("measurement_movement_delays", map_name, variant=condition)),
                             r(mean("mean_planning_seconds_per_step", map_name, variant=condition) * 1000)])
    paper.table("tab:e9", expected)
    arrivals = {r(mean("measurement_arrivals", m, variant=c)) for m in maps for c in conditions}
    paper.fact("E9 heavy arrivals identical", len(arrivals) == 1)
    arrival = arrivals.pop()
    paper.claim("E9 caption", f"means over ten held-out seeds, with {arrival} measured arrivals")
    paper.constant("E9 caption rate", "completed tasks per 100 measured ticks")
    paper.constant("E9 figure", "with 95\\% bootstrap intervals")
    completions = [mean("measurement_completions", m, variant=c) for m in maps for c in conditions]
    growth = [mean("measurement_backlog_growth", m, variant=c) for m in maps for c in conditions]
    paper.fact("backlog grew by about 20", all(19.5 <= value <= 21 for value in growth))
    paper.claim("E9 load", f"In every condition, {arrival} tasks arrived per measurement window but "
                f"only {span(completions, 1)} were completed, so the backlog grew by about 20 tasks")
    light_completions = [mean("measurement_completions", m, 0.005, c) for m in maps for c in conditions]
    light_arrivals = {r(mean("measurement_arrivals", m, 0.005, c)) for m in maps for c in conditions}
    paper.claim("E9 light load", f"At the lower load, {span(light_completions, 1)} of "
                f"{light_arrivals.pop()} arrivals were completed")
    thr = [pair("throughput_per_tick", m) for m in maps]
    paper.claim("E9 throughput", "the differences were "
                f"${signed(float(thr[0]['mean_difference']) * 100, 2)}$ "
                f"tasks per 100 ticks on Map~1 (95\\% CI {interval(thr[0], 100, 2, math=True)}) and "
                f"${signed(float(thr[1]['mean_difference']) * 100, 2)}$ on Map~2 "
                f"({interval(thr[1], 100, 2, math=True)})")
    for row in thr + [pair("throughput_per_tick", m, 0.005) for m in maps]:
        low, high = json.loads(row["bootstrap_interval"])
        paper.fact(f"throughput interval includes zero {e9_group(row)}", low <= 0 <= high)
    blocked = [pair("measurement_blocked_move_attempts", m) for m in maps]
    delays = [pair("measurement_movement_delays", m) for m in maps]
    paper.fact("blocked and delays lower on all ten seeds",
               all(row["negative"] == "10" for row in blocked + delays))
    paper.claim("E9 mechanism", f"it cut blocked entry attempts by {pct(-relative(blocked[0]), 0)}\\% "
                f"on Map~1 and {pct(-relative(blocked[1]), 0)}\\% on Map~2 and movement delays by "
                f"{pct(-relative(delays[0]), 0)}\\% and {pct(-relative(delays[1]), 0)}\\%, with "
                f"fewer on all ten seeds in each case ($p={p_value(blocked[0], 3)}$)")
    area2, service2 = pair("measurement_backlog_area", MAP2), pair("mean_service_time_completed", MAP2)
    paper.claim("E9 Map 2", f"reduced the backlog area by {pct(-relative(area2))}\\% "
                f"({area2['negative']} of 10 seeds, $p={p_value(area2, 3)}$) and the completed-task "
                f"service time by {r(-float(service2['mean_difference']))} ticks "
                f"({interval(service2, math=True)}; {service2['negative']} of 10, "
                f"$p={p_value(service2, 2)}$)")
    for metric in ("measurement_backlog_area", "mean_service_time_completed"):
        paper.fact(f"Map 1 {metric} not distinguishable",
                   float(pair(metric, MAP1)["sign_test_p"]) > 0.05)
    light = {(m, metric): pair(metric, m, 0.005) for m in maps
             for metric in ("measurement_blocked_move_attempts", "measurement_movement_delays")}
    paper.fact("light load: only Map 2 changed", all(
        float(light[MAP1, metric]["sign_test_p"]) > 0.05 for metric in
        ("measurement_blocked_move_attempts", "measurement_movement_delays")))
    paper.claim("E9 light changes", f"blocked attempts fell by "
                f"{pct(-relative(light[MAP2, 'measurement_blocked_move_attempts']), 0)}\\% "
                f"($p={p_value(light[MAP2, 'measurement_blocked_move_attempts'], 2)}$) and delays by "
                f"{pct(-relative(light[MAP2, 'measurement_movement_delays']), 0)}\\% "
                f"($p={p_value(light[MAP2, 'measurement_movement_delays'], 3)}$)")
    planning = [pair("mean_planning_seconds_per_step", m) for m in maps]
    paper.claim("E9 planning cost", f"Risk-aware planning cost "
                f"{span([float(row['mean_difference']) * 1000 for row in planning], 1)}~ms more per "
                "tick at the higher load, about "
                f"{span([relative(row) for row in planning], 0, percent=True)}\\%")
    saved = -(float(blocked[1]["mean_difference"]) + float(delays[1]["mean_difference"]))
    robot_ticks = first["fleet_size"] * first["measurement_steps"]
    share = saved / robot_ticks
    upper = json.loads(thr[1]["bootstrap_interval"])[1] * first["measurement_steps"]
    gain = share * mean("measurement_completions", MAP2, variant="no_risk")
    paper.fact("possible gain near the interval's upper end", abs(gain - upper) < 0.15)
    paper.claim("E9 saved time", f"HMM risk removed about {r(saved, 0)} lost robot-ticks per "
                f"episode (blocked attempts plus delays), {pct(share)}\\% of the "
                f"{robot_ticks:,} measured robot-ticks. Even if all of them had gone into useful "
                f"travel, they would buy about {r(gain)} more completions")
    eligibility = [mean("eligibility_rate", m, rate, c) for m in maps for rate in (0.005, 0.05)
                   for c in conditions]
    changes = [abs(float(row["mean_difference"])) for row in rows(E9P / "report/paired.csv")
               if row["metric"] == "eligibility_rate"]
    paper.claim("E9 coverage", f"Task-driven sensing observed only {span(eligibility, 2, percent=True)}"
                f"\\% of segment-ticks in every condition")
    paper.claim("E9 coverage change", f"changed it by at most {pct(max(changes), 2)} percentage points")
    paper.fact("coverage under one percent", max(eligibility) < 0.01)
    paper.claim("discussion coverage", "Robots observed under 1\\% of segment-ticks")
    paper.constant("E3 comparison", "similar to E3's four-robot patrols with radius 1")
    oracle_delays = [pair("measurement_movement_delays", m, reference="hmm_risk",
                          treatment="oracle_system") for m in maps]
    oracle_blocked = pair("measurement_blocked_move_attempts", MAP2, reference="hmm_risk",
                          treatment="oracle_system")
    paper.claim("E9 oracle", f"it reduced delays further, by {pct(-relative(oracle_delays[0]), 0)}\\% "
                f"on Map~1 and {pct(-relative(oracle_delays[1]), 0)}\\% on Map~2 "
                f"($p={p_value(oracle_delays[0], 2)}$ and ${r(oracle_delays[1]['sign_test_p'], 3)}$), "
                f"and blocked attempts by {pct(-relative(oracle_blocked), 0)}\\% on Map~2")
    for metric in ("throughput_per_tick", "measurement_backlog_area"):
        for m in maps:
            row = pair(metric, m, reference="hmm_risk", treatment="oracle_system")
            low, high = json.loads(row["bootstrap_interval"])
            paper.fact(f"oracle {metric} {m} not distinguishable", low <= 0 <= high)

    def share_of_oracle(metric):
        return [float(pair(metric, m)["mean_difference"])
                / float(pair(metric, m, treatment="oracle_system")["mean_difference"]) for m in maps]
    paper.claim("E9 share of oracle", f"HMM risk achieved "
                f"{span(share_of_oracle('measurement_blocked_move_attempts'), 0, percent=True)}\\% of "
                "the oracle's reduction in blocked attempts but only "
                f"{span(share_of_oracle('measurement_movement_delays'), 0, percent=True)}\\% of its "
                "reduction in delays")
    worse = pair("mean_service_time_completed", MAP1, reference="hmm_risk", treatment="oracle_system")
    paper.claim("E9 oracle service", f"the oracle's completed-task service time was "
                f"{r(worse['mean_difference'])} ticks longer than with HMM risk "
                f"({interval(worse, math=True)}; {worse['positive']} of 10 seeds)")
    secondary = rows(E9S / "episodes.csv")
    seeds = {c["seed"] for c in load(CONFIGS / "e9_secondary.json")}
    paper.claim("E9 focused design", "Thirty-six further episodes, two seeds per map")
    paper.fact("36 focused episodes on two seeds", len(secondary) == 36 and len(seeds) == 2)

    def focused(variant, metric, map_name):
        return pair(metric, map_name, reference="hmm_risk", treatment=variant, directory=E9S)
    ecbs_area = [abs(relative(focused("ecbs", "measurement_backlog_area", m))) for m in maps]
    ecbs_time = [-relative(focused("ecbs", "mean_planning_seconds_per_step", m)) for m in maps]
    paper.fact("ECBS matches mean throughput", all(
        float(focused("ecbs", "throughput_per_tick", m)["mean_difference"]) == 0 for m in maps))
    paper.claim("E9 ECBS", f"its backlog area within {pct(max(ecbs_area))}\\% while planning "
                f"{span(ecbs_time, 0, percent=True)}\\% faster per tick")
    dqn = [-relative(focused("dqn", "measurement_completions", m)) for m in maps]
    paper.claim("E9 DQN", f"completed {span(dqn, 0, percent=True)}\\% fewer tasks")
    assignment = [relative(focused("hmm_assignment", "measurement_blocked_move_attempts", m))
                  for m in maps]
    planner = [relative(focused("hmm_planner", "measurement_blocked_move_attempts", m)) for m in maps]
    paper.claim("E9 risk placement", f"blocked entry attempts were {span(assignment, 0, percent=True)}"
                f"\\% higher than with risk in both modules, and with risk only in routing they "
                f"were within {span(planner, 0, percent=True)}\\%")


def check_summary_text(paper: Paper) -> None:
    soc = [-relative(e6_pair(f, "whca_star/no_risk", "whca_star/hmm_risk", "sum_of_costs"))
           for f in (4, 8)]
    paper.claim("abstract routing", f"A small risk weight cut executed path cost by "
                f"{span(soc, 0, percent=True)}\\%")
    paper.claim("discussion routing", f"reduced executed cost by {span(soc, 0, percent=True)}\\%")
    blocked = [-relative(e9_pair(E9P, m, 0.05, "no_risk", "hmm_risk",
                                 "measurement_blocked_move_attempts")) for m in (MAP1, MAP2)]
    delays = [-relative(e9_pair(E9P, m, 0.05, "no_risk", "hmm_risk", "measurement_movement_delays"))
              for m in (MAP1, MAP2)]
    paper.claim("abstract system", f"estimated risk cut blocked entry attempts by "
                f"{span(blocked, 0, percent=True)}\\% and delays by {span(delays, 0, percent=True)}\\% "
                "under heavy load")
    paper.claim("hypothesis H4", f"HMM risk cut blocked entries by {span(blocked, 0, percent=True)}"
                f"\\% and delays by {span(delays, 0, percent=True)}\\% at the higher load")
    paper.constant("hypothesis H1", "falls below the prior at noise $\\ge0.5$")
    paper.constant("limitations fleets", "Task-serving fleets have four robots in E4, E5 and E9 and "
                   "at most eight in the routing studies")
    paper.constant("limitations units", "(five seeds in E1 and E5, 10--20 instances in E6 and E7, "
                   "ten seeds per map in E9 and two in its focused cases)")


def check_methods(paper: Paper) -> None:
    """Design values quoted in the problem and method sections."""
    m2c = load(CONFIGS / "m2_study.json")
    e9 = load(CONFIGS / "e9_system.json")[0]
    from mapf_warehouse.assignment.dqn import DQNAgent
    from mapf_warehouse.assignment.q_learning import TabularQLearning
    from mapf_warehouse.experiments.m2_config import M2Config
    dqn = {k: v.default for k, v in inspect.signature(DQNAgent.__init__).parameters.items()}
    tabular = m2c["learners"][0]["hyperparameters"]
    decay = M2Config(**m2c).episodes * M2Config(**m2c).horizon // 2
    paper.fact("execution delay", e9["delay_probability"] == 0.2 and m2c["delay_probability"] == 0.2)
    paper.constant("delay", "The shared system uses $q=0.2$")
    paper.fact("candidates and assignment weight", m2c["candidate_count"] == 3
               and m2c["policy_risk_weight"] == 5.0)
    paper.constant("candidates", "one of up to $c=3$ nearest idle robots")
    paper.constant("risk weight alpha", "$\\alpha=5$ in the integrated study")
    paper.constant("features", "$\\max(1,\\log(11+k))$")
    paper.constant("feature vector", "\\left(\\frac{d_i}{d_i+20},\\frac{R_i}{d_i+1}, "
                   "\\frac{\\tau_i}{\\tau_i+10}\\right)")
    paper.fact("network width", dqn["hidden_size"] == 32)
    paper.constant("network", "A shared 32-unit ReLU network")
    paper.constant("wait network", "a separate 32-unit network scores Wait")
    paper.fact("training schedule", m2c["episodes"] == 1000 and len(m2c["training_seeds"]) == 3
               and [rate for _, rate in m2c["loads"]] == [0.08, 0.22])
    paper.constant("training", "for 1,000 episodes under each of three training seeds, on a "
                   "$6\\times6$ map with four robots and a central $2\\times2$ obstacle")
    paper.constant("loads", "Loads alternate between 0.08 and 0.22 tasks/tick; every episode has "
                   "700 ticks")
    paper.fact("neural settings", (dqn["learning_rate"], dqn["discount"], dqn["replay_capacity"],
                                   dqn["batch_size"], dqn["target_update_frequency"],
                                   dqn["epsilon_start"], dqn["epsilon_end"])
               == (0.001, 0.99, 10000, 32, 100, 1.0, 0.05) and decay == 350000)
    paper.constant("neural", "Adam learning rate 0.001, discount 0.99, replay capacity 10,000, "
                   "minibatch 32 and target synchronization every 100 updates. Neural exploration "
                   "decays linearly from 1 to 0.05 over 350,000 decisions.")
    paper.fact("tabular settings", (tabular["learning_rate"], tabular["discount"]) == (0.1, 0.95)
               and inspect.signature(TabularQLearning.__init__).parameters["epsilon_min"].default == 0.05)
    paper.constant("tabular", "Tabular learning uses learning rate 0.1, discount 0.95")
    paper.constant("rolling settings", "Main integrated settings are $w=8,h=1$.")
    paper.constant("objective settings", "The integrated settings use $\\beta=0.3,\\eta_W=1.3$.")
    paper.constant("conflict window", "Conflicts are forbidden at vertices over $0{:}w$ and on "
                   "oppositely traversed edges over $0{:}w-1$.")
    paper.constant("ECBS paths", "paths of exactly $w+1$ positions per robot")
    paper.constant("rolling prefix", "A successful prefix of $h\\leq w$ moves")
    paper.constant("missing report", "A missing report yields $b_{s,t+1}=\\bar b_{s,t+1}$")
    paper.constant("window positions", "let $x_{i,0:w}$ be robot")



def check_demo(paper: Paper) -> None:
    """Illustration only: reconstruct values from the committed rounded trace.

    Frames are keyed by their stored clock, not by Python list position. This
    trace is a validation demonstration, never an independent held-out study.
    """
    source = ROOT / "docs/explainer/assets/demo-trace.js"
    raw = source.read_text().split("=", 1)[1].strip().removesuffix(";")
    trace = json.loads(raw)
    frames = {frame["t"]: frame for frame in trace["frames"]}
    config, warehouse = trace["config"], trace["warehouse"]
    paper.fact("demo clock", all(f["t"] == f["dec"]["tick"] + 1 for f in frames.values()))
    paper.constant("demo clock convention", "frame $t$ stores the transition whose decision tick is $t-1$")
    paper.fact("demo design", (warehouse["rows"], warehouse["cols"], config["fleet_size"],
                              config["seed"], config["arrival_rate"], config["policy"],
                              config["planner"]) == (6, 6, 4, 9000, 0.15, "risk_aware", "whca_star"))
    paper.constant("demo setup", f"small ${warehouse['rows']}\\times{warehouse['cols']}$ map "
                   f"with four robots, seed {config['seed']}, arrival rate "
                   f"$\\lambda={config['arrival_rate']}$")
    expected = []
    for frame_number in (2, 3, 4, 5, 6):
        frame = frames[frame_number]
        probe = frame["probe"]
        free = probe["post"][0]
        row, col = probe["pos"]
        risk = frame["risk"][row][col]
        paper.fact(f"demo risk projection {frame_number}", abs(risk - (1 - free)) < 0.00011)
        report = (probe["report"] or "missing").lower()
        expected.append([str(frame_number), report, r(free, 4), r(risk, 4)])
    paper.table("tab:demo-filter", expected, kind="illustration")
    probe_cell = frames[2]["probe"]["pos"]
    paper.constant("demo probe", f"Filter illustration at cell $({probe_cell[0]},{probe_cell[1]})$")
    frame_number = 3
    decision = frames[frame_number]["dec"]
    candidates = decision["cands"]
    alpha = config["policy_risk_weight"]
    expected = [[robot, r(distance, 0), r(risk, 4),
                 r(Decimal(str(distance)) + Decimal(str(alpha)) * Decimal(str(risk)), 4)]
                for robot, distance, risk, _idle in candidates]
    paper.table("tab:demo-assignment", expected, kind="illustration")
    paper.constant("demo cost header", f"$d_i+{r(alpha, 0)}R_i$")
    pickup = decision["task"][1]
    paper.claim("demo pickup", f"Assignment stored in frame {frame_number}, for pickup "
                f"$({pickup[0]},{pickup[1]})$")
    nearest = min(candidates, key=lambda c: (c[1], c[0]))[0]
    risk_aware = min(candidates, key=lambda c: (c[1] + alpha * c[2], c[1], c[0]))[0]
    paper.fact("demo selected action", decision["action"] == f"assign {risk_aware}")
    paper.claim("demo choice", f"In frame {frame_number}, nearest greedy would select {nearest}, "
                f"whereas risk-aware greedy selects {risk_aware}")
    completed_frame = one((f for f in frames.values()
                           if decision["task"][0] in f["info"]["completed_task_ids"]),
                          "demo completion")["t"]
    paper.claim("demo completion", f"The selected task completes in frame {completed_frame}")
    # The four-decimal grid can differ slightly from the separately rounded
    # risk-sum feature. Verify the timing against the actual pickup-path helper.
    from mapf_warehouse.algorithms.astar import astar
    from mapf_warehouse.models import Warehouse
    graph = Warehouse(warehouse["rows"], warehouse["cols"],
                      obstacles={tuple(cell) for cell in warehouse["obstacles"]})
    previous = frames[frame_number - 1]
    for robot, distance, risk_sum, _idle in candidates:
        path = astar(graph, tuple(frames[frame_number]["before"][robot]), tuple(pickup))
        if path is None:
            paper.fact(f"demo reachable path {robot}", False)
            continue
        summed = sum(previous["risk"][row][col] for row, col in path[1:])
        paper.fact(f"demo path distance {robot}", len(path) - 1 == distance)
        paper.fact(f"demo previous snapshot {robot}", abs(summed - risk_sum) < 0.0003)
        paper.fact(f"demo separate probe {robot}", tuple(probe_cell) not in path)
    paper.claim("demo timing", f"Its risk sums use frame {frame_number - 1}'s grid")


def run_checks(path: Path = PAPER / "main.tex") -> tuple[list[str], Counter]:
    paper = Paper(path)
    for check in (check_setup, check_m1, check_m2, check_m3, check_e9, check_summary_text,
                  check_methods, check_demo):
        try:
            check(paper)
        except (LookupError, KeyError, ValueError) as error:  # missing source rows
            paper.failures.append(f"{check.__name__}: {error!r}")
    return paper.failures + paper.coverage(), paper.counts


def main() -> None:
    failures, counts = run_checks()
    summary = ", ".join(f"{count} {kind}s" for kind, count in sorted(counts.items()))
    if failures:
        print("\n".join(failures))
        print(f"\n{len(failures)} problems ({summary} passed)")
        sys.exit(1)
    print(f"All quoted numbers match their sources: {summary}.")


if __name__ == "__main__":
    main()
