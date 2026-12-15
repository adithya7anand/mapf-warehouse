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


def e2_rows() -> list[list[str]]:
    """The model validation selected at each E1 noise level: convergence, iterations, RMSEs."""
    noises = sorted(float(noise) for noise in load(M1 / "selected_models.json"))
    expected = []
    for noise in noises:
        fit = selected_fit(noise)
        expected.append([f"{noise:g}", "yes" if fit["converged"] == "True" else "no",
                         fit["iterations"], r(fit["transition_rmse"], 3),
                         r(fit["emission_rmse"], 3), r(fit["initial_rmse"], 3),
                         r(fit["permutation_invariant_mean_rmse"], 3)])
    return expected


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
    settings = Counter((row["study"], row["noise"], row["length"], row["segments"]) for row in fits)
    paper.fact("E2: 5 restarts per setting", set(settings.values()) == {len(m1c["restart_seeds"])})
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

    def seed_range(values) -> str:
        seeds = sorted({int(value) for value in values})
        if seeds != list(range(seeds[0], seeds[-1] + 1)):
            raise ValueError(f"seeds are not one contiguous range: {seeds}")
        return f"{seeds[0]}--{seeds[-1]}"
    paper.fact("M1 scores E1 and E3 on the evaluation seeds",
               {(row["study"], int(row["seed"])) for row in rows(M1 / "scores.csv")}
               == {(study, seed) for study in ("E1", "E3") for seed in m1c["evaluation_seeds"]})
    paper.claim("M1 seeds", "M1 fits Baum--Welch on training seeds "
                f"{seed_range(m1c['training_seeds'])}, selects models on seed "
                f"{m1c['selection_seed']}, restarts EM from seeds {seed_range(m1c['restart_seeds'])} "
                f"and scores E1 and E3 on seeds {seed_range(m1c['evaluation_seeds'])}")
    pilot_seeds = [row["seed"] for name in ("pilot-v1", "pilot-v2") for kind in ("live", "small")
                   for row in rows(RESULTS / f"m3/{name}/{kind}.csv")]
    e6_seeds = {row["seed"] for row in live if row["study"] == "E6"}
    paper.fact("E6 and E8 use the same seeds",
               e6_seeds == {row["seed"] for row in rows(M3 / "small.csv")})
    paper.claim("M3 seeds", f"M3 ran its pilots on seeds {seed_range(pilot_seeds)}, E6 and E8 on "
                f"seeds {seed_range(e6_seeds)} and the live E7 sweeps on seeds "
                f"{seed_range(row['seed'] for row in live if row['study'] == 'E7')}")
    paper.fact("E9 grids", len(e9p) == 120 and len(e9s) == 36)
    table_rows = [
        "5 seeds $\\times$ 5 noise $\\times$ 4 missing levels",
        "55 fits, 5 restarts per setting", "Logs of 50/200 steps; 2/8/24 segments",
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
    paper.claim("inference", "a 95\\% percentile bootstrap confidence interval (CI; 10,000 resamples)")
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
    paper.constant("E1 figure caption", "for five emission-noise levels (mean of five seeds).")
    paper.constant("E1 figure noise", "At noise 1 the reports carry no state information. The "
                   "last-observation and stationary accuracy curves coincide at noise 0.5 and above.")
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
    scored = (known, learned, last, prior)
    paper.fact("E1 stationary prior has the lowest ECE and the lowest accuracy",
               float(prior["ece"]) == min(float(row["ece"]) for row in scored)
               and float(prior["accuracy"]) == min(float(row["accuracy"]) for row in scored))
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
    paper.fact("E2 table: unconverged fits stopped at the iteration cap", all(
        row[2] == str(max_iterations) for row in e2_rows() if row[1] == "no"))
    paper.table("tab:e2", e2_rows(), kind="fit")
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
    cell = [row for row in fits
            if row["study"] == "E2" and (row["length"], row["segments"]) == ("200", "24")]
    unordered = [row for row in fits
                 if row["study"] == "E2" and row["emission_order_valid"] != "True"]
    paper.fact("E2: the one unordered fit is a converged 200-step, 24-segment fit with the "
               "worst validation likelihood of its cell",
               len(unordered) == 1 and unordered[0] in cell and unordered[0]["converged"] == "True"
               and float(unordered[0]["validation_log_likelihood"])
               == min(float(row["validation_log_likelihood"]) for row in cell))
    paper.claim("E2 unordered fit", "the last mean leaves out the one fit whose states could not "
                "be ordered, which converged to a poor optimum (mean error "
                f"{r(unordered[0]['permutation_invariant_mean_rmse'], 3)} under the best "
                "relabeling)")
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
    paper.constant("proof bound", "Because $J^*\\ge0$")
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
    paper.claim("E9 light load", f"At the lower load, {light_arrivals.pop()} tasks arrived and "
                f"{span(light_completions, 1)} were completed per window")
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
    light_metrics = ("measurement_blocked_move_attempts", "measurement_movement_delays",
                     "measurement_backlog_area")
    light = {(m, metric): pair(metric, m, 0.005) for m in maps for metric in light_metrics}
    paper.fact("light load: only Map 2 changed", all(
        float(light[MAP1, metric]["sign_test_p"]) > 0.05
        and float(light[MAP2, metric]["sign_test_p"]) < 0.05 for metric in light_metrics))
    paper.claim("E9 light changes", f"blocked attempts fell by "
                f"{pct(-relative(light[MAP2, 'measurement_blocked_move_attempts']), 0)}\\% "
                f"($p={p_value(light[MAP2, 'measurement_blocked_move_attempts'], 2)}$), delays by "
                f"{pct(-relative(light[MAP2, 'measurement_movement_delays']), 0)}\\% "
                f"($p={p_value(light[MAP2, 'measurement_movement_delays'], 3)}$) and the backlog "
                f"area by {pct(-relative(light[MAP2, 'measurement_backlog_area']))}\\% "
                f"($p={p_value(light[MAP2, 'measurement_backlog_area'], 2)}$)")
    planning = [pair("mean_planning_seconds_per_step", m) for m in maps]
    paper.claim("E9 planning cost", f"Risk-aware planning cost "
                f"{span([float(row['mean_difference']) * 1000 for row in planning], 1)}~ms more per "
                "tick at the heavy load, about "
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
    paper.claim("E9 coverage", "Task-driven sensing made a segment eligible for a report in only "
                f"{span(eligibility, 2, percent=True)}"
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
                f"\\% and delays by {span(delays, 0, percent=True)}\\% at the heavy load")
    paper.constant("hypothesis H1", "falls below the prior at noise $\\ge0.5$")
    paper.constant("limitations fleets", "Task-serving fleets have four robots in E4, E5, E5b and E9 and "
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
    from mapf_warehouse.assignment.dqn import encode_global
    encoder = inspect.getsource(encode_global)
    paper.fact("feature normalizer", "np.log1p(10.0 + robot_count)" in encoder
               and "np.log1p(max(0.0, queue))" in encoder)
    paper.constant("features", "$\\log(1+x)$, divided by $\\max(1,\\log(11+k))$")
    paper.constant("feature vector", "\\left(\\frac{d_i}{d_i+20},\\frac{R_i}{d_i+1}, "
                   "\\frac{t^{\\mathrm{idle}}_i}{t^{\\mathrm{idle}}_i+10}\\right)")
    paper.fact("network width", dqn["hidden_size"] == 32)
    paper.constant("network", "A shared network of 32 rectified linear units (ReLU)")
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


def seed_span(seeds) -> str:
    """'first--last' for a contiguous seed list (checked), as the paper writes it."""
    seeds = sorted(int(s) for s in seeds)
    if seeds != list(range(seeds[0], seeds[-1] + 1)):
        raise ValueError(f"seed list is not contiguous: {seeds}")
    return f"{seeds[0]}--{seeds[-1]}"


def defaults(callable_) -> dict:
    return {name: p.default for name, p in inspect.signature(callable_).parameters.items()}


def check_v2(paper: Paper) -> None:
    """Revised (v2) assignment design: values come from learner defaults, configs and pilots."""
    from mapf_warehouse.assignment import q_learning_v2 as tabular_v2
    from mapf_warehouse.assignment.dqn_v2 import ResidualDQNAgent
    from mapf_warehouse.assignment.es_v2 import (
        PARAMETER_NAMES,
        WAIT_PARAMETERS,
        ResidualEvolutionStrategy,
    )
    from mapf_warehouse.assignment.features import ACTION_FEATURES, STATE_FEATURES
    from mapf_warehouse.assignment.prior import PriorOnlyPolicy
    es = defaults(ResidualEvolutionStrategy.__init__)
    dqn = defaults(ResidualDQNAgent.__init__)
    tab = defaults(tabular_v2.ResidualTabularQ.__init__)
    prior = defaults(PriorOnlyPolicy.__init__)
    learners = (es, dqn, tab)
    paper.fact("v2 prior settings shared", all(
        (d["wait_margin"], d["prior_scale"], d["reward_scale"], d["risk_weight"])
        == (prior["wait_margin"], prior["prior_scale"], 0.01, 5.0) for d in learners))
    kappa = prior["prior_scale"] * es["reward_scale"]
    paper.constant("v2 prior", f"We use the Wait margin $\\mu={r(prior['wait_margin'], 0)}$ and the "
                   f"prior scale $\\kappa={r(kappa, 2)}$")
    tests = (ROOT / "tests/test_m2_v2.py").read_text()
    paper.fact("v2 random tie test", "for _ in range(2_000):" in tests)
    paper.constant("v2 tie tests", "2,000 random tied contexts")
    paper.fact("v2 ES starts at zero", not ResidualEvolutionStrategy().theta.any())
    paper.constant("v2 ES start", "ES starts at $\\theta=0$")
    paper.fact("v2 hold", es["max_hold"] == dqn["max_hold"] == tab["max_hold"] == 5)
    paper.constant("v2 hold", "at most 5 ticks later")
    paper.fact("v2 feature counts", (len(STATE_FEATURES), len(ACTION_FEATURES)) == (13, 12))
    paper.constant("v2 state features", "There are 13 state features")
    paper.constant("v2 action features", "There are 12 action features")
    paper.fact("v2 queue bins", [tabular_v2._queue_bin(q) for q in range(8)]
               == [0, 1, 2, 3, 3, 4, 4, 4])
    paper.constant("v2 tabular key", "(0, 1, 2, 3--4 or 5+ tasks) and the number of idle robots, "
                   "capped at 3")
    paper.fact("v2 distance bin uses (d - dmin)/(dmin + 1)", tabular_v2._distance_bin(3.2, 1.0) == 3
               and tabular_v2._distance_bin(2.0, 1.0) == 1)
    paper.constant("v2 distance bin", "$(d_i-d_{\\min})/(d_{\\min}+1)$")
    paper.fact("v2 risk bin uses R/(d + 1)", tabular_v2._risk_bin(0.29, 1.0) == 0
               and tabular_v2._risk_bin(0.31, 1.0) == 1)
    paper.constant("v2 risk bin", "$R_i/(d_i+1)$")
    paper.constant("v2 tabular rate", f"learning rate {r(tab['learning_rate'], 2)}")
    paper.constant("v2 coverage", f"at least {tab['min_visits']} visits, warm-start visits included")
    paper.constant("v2 hidden", f"one hidden layer of {dqn['hidden_size']} rectified linear units")
    paper.constant("v2 warm start", f"{dqn['value_warmup_episodes']} episodes act "
                   "$\\varepsilon$-greedily on the prior")
    paper.fact("v2 tabular warm start", tab["value_warmup_episodes"] == dqn["value_warmup_episodes"])
    paper.constant("v2 ES weights", f"{len(PARAMETER_NAMES)} weights")
    paper.constant("v2 ES Wait weights", f"searches only the {len(WAIT_PARAMETERS)} weights that act "
                   "on Wait")
    paper.constant("v2 ES population", f"After {es['population']} pairs")
    paper.constant("v2 ES utilities", f"\\mathrm{{rank}}(|D_i|)/{es['population']}$")
    paper.constant("v2 ES steps", f"$\\sigma={r(es['sigma'], 2)}$ and learning rate "
                   f"{r(es['learning_rate'], 2)}")

    # Protocol: fresh seed splits, the capacity pilot and the validation pilot.
    splits = load(CONFIGS / "protocol.json")["post_hoc_seed_splits"]
    selection = load(RESULTS / "m2/capacity-pilot-v2/selection.json")
    paper.constant("v2 capacity seeds", f"capacity pilot on seeds {seed_span(splits['capacity_pilot'])}")
    small, map1, map2 = selection["small"], selection[MAP1], selection[MAP2]
    paper.fact("v2 proposal maps agree", map1["saturation_throughput_per_tick"]
               == map2["saturation_throughput_per_tick"]
               and map1["near_capacity_arrival_rate"] == map2["near_capacity_arrival_rate"])
    paper.claim("v2 saturation", f"{r(small['saturation_throughput_per_tick'], 3)} tasks/tick on the "
                f"small map and {r(map1['saturation_throughput_per_tick'], 3)} on both proposal maps")
    paper.fact("v2 utilisation target", {s["utilisation_target"] for s in selection.values()} == {0.85})
    paper.constant("v2 utilisation", "is at most 0.85")
    paper.fact("v2 near-capacity rule", all(
        s["near_capacity_arrival_rate"] == max(g for g in s["grid"] if g
                                               / s["saturation_throughput_per_tick"] <= 0.85)
        for s in selection.values()))
    paper.claim("v2 near capacity", f"It is {r(small['near_capacity_arrival_rate'], 1)} on the small "
                f"map and {r(map1['near_capacity_arrival_rate'], 2)} on both proposal maps")
    heavy = dict(load(CONFIGS / "m2_study.json")["transfer_loads"])["heavy"]
    paper.constant("v2 old heavy load", f"proposal-map load of {r(heavy, 2)}")
    # The capacity estimate is the best throughput on the pilot grid, not a proven maximum.
    paper.fact("v2 proposal-map grids agree", map1["grid"] == map2["grid"])
    paper.fact("v2 capacity estimate is the best grid throughput", all(
        s["saturation_throughput_per_tick"] == max(
            float(row["mean_throughput_per_tick"])
            for row in rows(RESULTS / "m2/capacity-pilot-v2/summary.csv")
            if row["map_name"] == name and row["policy"] == s["policy"])
        for name, s in selection.items()))
    paper.claim("v2 capacity grids", "over a grid of arrival rates "
                f"({min(small['grid']):g}--{max(small['grid']):g} tasks/tick on the small map, "
                f"{min(map1['grid']):g}--{max(map1['grid']):g} on the proposal maps)")
    heavy_episodes = [row for path in (E5 / "episodes.csv", RESULTS / "m2/e5b-v1/episodes.csv")
                      for row in rows(path) if row["map_name"] in (MAP1, MAP2)
                      and float(row["arrival_rate"]) == heavy and row["policy"] == "risk_aware"
                      and row["condition"] == "hmm_risk"]
    heavy_means = [e5("throughput_per_tick", name, f"{heavy:g}", "risk_aware") for name in (MAP1, MAP2)]
    heavy_means += [e5b_mean("throughput_per_tick", name, heavy, "risk_aware") for name in (MAP1, MAP2)]
    paper.fact("v2 heavy-load throughput exceeds the capacity estimate",
               min(heavy_means) > map1["saturation_throughput_per_tick"])
    paper.claim("v2 capacity estimate", f"at load {r(heavy, 2)}, E5 and E5b measured somewhat "
                "higher proposal-map throughput")
    paper.fact("v2 old heavy load overloads the fleet", len(heavy_episodes) == 30 and all(
        float(row["throughput_per_tick"]) < heavy / 2 and int(row["tasks_remaining"]) > 0
        for row in heavy_episodes))
    pilots = {name: load(CONFIGS / f"m2_pilot_v2_{name}.json")
              for name in ("tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2")}
    td = [pilots[name] for name in ("tabular_v2", "dqn_v2", "double_dqn_v2")]
    paper.fact("v2 pilot seeds", all(
        p["training_seeds"] == [10000] and p["validation_seeds"] == splits["validation"]
        and p["evaluation_seeds"] == splits["validation_check"] for p in pilots.values()))
    paper.fact("v2 pilot budgets", {p["episodes"] for p in td} == {800}
               and pilots["es_v2"]["episodes"] == 400
               and {p["episodes"] // p["validation_every"] for p in pilots.values()} == {16})
    paper.constant("v2 pilot", f"on seed 10000 for 800 simulations (800 TD episodes, or 400 ES "
                   f"pairs), selected the best of 16 checkpoints on seeds "
                   f"{seed_span(splits['validation'])}, and scored it once on seeds "
                   f"{seed_span(splits['validation_check'])}")
    paper.constant("v2 evaluation seeds", f"reserved seeds {seed_span(splits['evaluation'])}")
    paper.constant("E5b decision rule", "Holm-adjusted across the nine cells, is below 0.05")


# --------------------------------------------------------------------------- figures and design tables
DIAGNOSTICS = RESULTS / "m2/diagnostics-v1"
HEADROOM = RESULTS / "m2/headroom-v1"
PILOT_V2 = RESULTS / "m2/pilot-v2"
MAP_LABELS = (("small", "Small"), (MAP1, "Map 1"), (MAP2, "Map 2"))
PILOT_POLICIES = (("es_v2", "ES v2"), ("dqn_v2", "DQN v2"), ("double_dqn_v2", "Double DQN v2"),
                  ("tabular_v2", "Tabular v2"), ("prior_only", "Prior-only"),
                  ("nearest", "Nearest greedy"))
V2_NAMES = ("tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2")
# Order of the transition labels in the HMM diagram: three self-loops, then the neighbor pairs.
HMM_ORDER = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0))


def figure_constant(name: str):
    """A literal module-level constant of paper/figures.py, read without importing matplotlib."""
    import ast
    for node in ast.parse((PAPER / "figures.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise LookupError(f"{name} is not a literal constant of paper/figures.py")


def grouped(value, places: int = 1, *, sign: bool = False) -> str:
    """Rounded half up with thousands separators, for LaTeX math mode."""
    text = comma(value, places).replace(",", "{,}")
    return "+" + text if sign and float(value) != 0 and not text.startswith("-") else text


@cache
def demo_trace() -> dict:
    raw = (ROOT / "docs/explainer/assets/demo-trace.js").read_text()
    return json.loads(raw.split("=", 1)[1].strip().removesuffix(";"))


@cache
def demo_replay() -> tuple[int, int, float]:
    """Rerun the demo episode: frames replayed, frames stored, largest risk difference."""
    from mapf_warehouse.experiments.config import EpisodeConfig
    from mapf_warehouse.experiments.runner import build_environment, build_policy
    trace = demo_trace()
    config = EpisodeConfig(**trace["config"], max_steps=trace["config"]["measurement_steps"])
    environment, simulation, _ = build_environment(config)
    policy = build_policy(config)
    stored = {frame["t"]: frame for frame in trace["frames"]}
    replayed, worst = 0, 0.0
    for _ in range(config.measurement_steps):
        transition = environment.step(policy.select_action(environment.decision_context(),
                                                           explore=False))
        frame = stored.get(transition.observation.tick)
        if frame is None:
            break
        worst = max([worst] + [abs(simulation.risk_map.risk((row, col)) - value)
                               for row, values in enumerate(frame["risk"])
                               for col, value in enumerate(values) if value is not None])
        replayed += 1
        if transition.done:
            break
    return replayed, len(stored), worst


@cache
def map_shapes() -> dict:
    """Rows, columns, free cells and cell-to-segment map of each study map, as the code loads them."""
    from mapf_warehouse.experiments.m2_config import M2Config
    from mapf_warehouse.experiments.m3_routing import proposal_map, segment_mapping
    from mapf_warehouse.experiments.runner import build_environment

    def free(warehouse):
        return {(a, b) for a in range(warehouse.rows) for b in range(warehouse.cols)
                if warehouse.is_valid((a, b))}
    environment, simulation, _ = build_environment(M2Config().episode_config("small", 0.08, 9000))
    small = environment.warehouse
    shapes = {"small": (small.rows, small.cols, free(small), dict(simulation.cell_to_segment))}
    for name in (MAP1, MAP2):
        warehouse = proposal_map(str(ROOT), name)
        shapes[name] = (warehouse.rows, warehouse.cols, free(warehouse),
                        dict(segment_mapping(str(ROOT), name)))
    return shapes


def e5_loads() -> list[tuple[str, str, float]]:
    """(map, label, load) for every E5 map and load, in table order."""
    study = load(CONFIGS / "m2_study.json")
    return ([("small", "Small", rate) for _, rate in study["loads"]]
            + [(name, label, rate) for name, label in MAP_LABELS[1:]
               for _, rate in study["transfer_loads"]])


def maps_rows() -> list[list[str]]:
    selection = load(RESULTS / "m2/capacity-pilot-v2/selection.json")
    expected = []
    for name, label in MAP_LABELS:
        n_rows, n_cols, free, segments = map_shapes()[name]
        loads = "/".join(f"{rate:g}" for map_name, _, rate in e5_loads() if map_name == name)
        expected.append([label, f"${n_rows}\\times{n_cols}$", comma(len(free), 0),
                         comma(len(set(segments.values())), 0), loads,
                         f"{selection[name]['near_capacity_arrival_rate']:g}"])
    return expected


def diagnostic(map_name: str, rate: float, policy: str) -> dict:
    return one((row for row in rows(DIAGNOSTICS / "summary.csv")
                if row["map_name"] == map_name and float(row["arrival_rate"]) == rate
                and row["policy"] == policy), f"diagnostics {map_name} {rate} {policy}")


def diagnostics_rows() -> list[list[str]]:
    expected = []
    for map_name, label, rate in e5_loads():
        greedy = diagnostic(map_name, rate, "risk_aware")
        dqn, double = diagnostic(map_name, rate, "dqn"), diagnostic(map_name, rate, "double_dqn")
        tabular = diagnostic(map_name, rate, "tabular")
        expected.append([f"{label}, {rate:g}", pct(greedy["mean_ticks_no_idle_fraction"]),
                         r(greedy["mean_assignable_decisions_per_episode"]),
                         r(greedy["mean_real_choices_per_episode"]),
                         r(dqn["mean_voluntary_waits_per_episode"]),
                         r(double["mean_voluntary_waits_per_episode"]),
                         pct(dqn["mean_q_gap_rel_median"], 2),
                         pct(tabular["tabular_learned_comparison_rate"])])
    return expected


def pilot_loads() -> list[float]:
    return sorted({float(row["arrival_rate"])
                   for row in rows(PILOT_V2 / "evaluation/pilot_summary.csv")})


def pilot_row(policy: str, rate: float) -> dict:
    return one((row for row in rows(PILOT_V2 / "evaluation/pilot_summary.csv")
                if row["policy"].split("[")[0] == policy and float(row["arrival_rate"]) == rate),
               f"pilot {policy} {rate}")


def pilot_rows() -> list[list[str]]:
    expected = []
    for policy, label in PILOT_POLICIES:
        cells = [label]
        for rate in pilot_loads():
            row = pilot_row(policy, rate)
            cells.append(f"${grouped(row['mean_difference'], sign=True)}$ "
                         f"$[{grouped(row['ci95_low'])}, {grouped(row['ci95_high'])}]$ "
                         f"{row['wins']}/{row['ties']}/{row['losses']}")
        expected.append(cells)
    return expected


def v2_settings() -> dict:
    from mapf_warehouse.assignment import q_learning_v2 as tabular_v2
    from mapf_warehouse.assignment.dqn_v2 import ResidualDQNAgent
    from mapf_warehouse.assignment.es_v2 import ResidualEvolutionStrategy
    from mapf_warehouse.assignment.prior import PriorOnlyPolicy
    return {"es": defaults(ResidualEvolutionStrategy.__init__),
            "dqn": defaults(ResidualDQNAgent.__init__),
            "tabular": defaults(tabular_v2.ResidualTabularQ.__init__),
            "prior": defaults(PriorOnlyPolicy.__init__),
            "pilots": {name: load(CONFIGS / f"m2_pilot_v2_{name}.json") for name in V2_NAMES}}


def hyper_rows() -> list[list[str]]:
    from mapf_warehouse.assignment.es_v2 import PARAMETER_NAMES, WAIT_PARAMETERS
    s = v2_settings()
    es, dqn, tab, prior = s["es"], s["dqn"], s["tabular"], s["prior"]
    training = {name: load(CONFIGS / f"m2_train_v2_{name}.json") for name in V2_NAMES}
    (start, end), = {(p["learners"][0]["hyperparameters"]["epsilon_start"],
                      p["learners"][0]["hyperparameters"]["epsilon_end"])
                     for name, p in training.items() if name != "es_v2"}
    decay = max(1, training["dqn_v2"]["episodes"] // 2)
    schedule = (f"$\\varepsilon$ from {r(start, 1)} to {r(end, 2)} over {decay} episodes (defaults "
                f"{r(tab['epsilon_start'], 1)} to {r(tab['epsilon_end'], 2)})")
    kappa = prior["prior_scale"] * es["reward_scale"]
    shared = (f"Wait margin $\\mu={r(prior['wait_margin'], 0)}$; prior scale $\\kappa={r(kappa, 2)}$; "
              f"greedy risk weight $\\alpha={r(prior['risk_weight'], 0)}$; rewards scaled by "
              f"{r(es['reward_scale'], 2)}; a Wait is held for at most {es['max_hold']} ticks")
    tabular = (f"Learning rate {r(tab['learning_rate'], 2)}; discount {r(tab['discount'], 2)}; "
               f"{tab['value_warmup_episodes']} prior episodes first; a context counts as fully "
               f"covered once every valid action has {tab['min_visits']} visits, warm-start "
               f"visits included; {schedule}")
    neural = (f"{dqn['hidden_size']} hidden units per stream; Adam with learning rate "
              f"{dqn['learning_rate']:g}; discount {r(dqn['discount'], 2)}; replay "
              f"{comma(dqn['replay_capacity'], 0)}; batch {dqn['batch_size']}; updates start at "
              f"{max(dqn['batch_size'], dqn['learning_starts'])} stored transitions; target copy "
              f"every {dqn['target_update_frequency']} updates; Huber "
              f"threshold {r(dqn['huber_delta'], 0)}; gradient clip {r(dqn['gradient_clip_norm'], 0)};"
              f" advantage penalty {r(dqn['advantage_l2'], 0)}; {dqn['value_warmup_episodes']} prior "
              f"episodes, then {comma(dqn['value_warmup_steps'], 0)} value-fitting steps; {schedule}")
    search = (f"{len(PARAMETER_NAMES)} linear weights, of which the {len(WAIT_PARAMETERS)} Wait "
              f"weights are searched; $\\theta$ starts at 0; {es['population']} antithetic pairs "
              f"per step; $\\sigma={r(es['sigma'], 2)}$; learning rate {r(es['learning_rate'], 2)}")
    return [["All v2", shared], ["Tabular v2", tabular], ["DQN v2, Double DQN v2", neural],
            ["ES v2", search]]


def seed_rows() -> list[list[str]]:
    protocol = load(CONFIGS / "protocol.json")
    v1, v2 = protocol["seed_splits"], protocol["post_hoc_seed_splits"]
    study = load(CONFIGS / "m2_study.json")
    return [
        ["Training", seed_span(v1["training"]), "E4 and v2 training; episode seeds derived"],
        ["Validation (v1)", seed_span(v1["validation"]), "E4 checkpoint selection; demo run"],
        ["Evaluation (v1)", seed_span(v1["evaluation"]),
         f"E9; E5 used {seed_span(study['evaluation_seeds'])}"],
        ["Validation (v2)", seed_span(v2["validation"]), "Headroom pilot; v2 checkpoint selection"],
        ["Pilot check", seed_span(v2["validation_check"]), "Validation pilot; never for selection"],
        ["Capacity pilot", seed_span(v2["capacity_pilot"]), "Greedy-only choice of load"],
        ["Evaluation (v2)", seed_span(v2["evaluation"]), "E5b, held out"],
        ["E9 extension", seed_span(v2["evaluation_e9_extension"]),
         "Reserved for an optional E9 rerun; not used"],
    ]


def hmm_values() -> list[str]:
    """Diagram numbers: the transition labels in HMM_ORDER, then per state its start and reports."""
    models = {json.dumps([case["transition"], case["emission"], case["initial"]])
              for case in load(CONFIGS / "e9_system.json")}
    if len(models) != 1:
        raise ValueError(f"E9 cases use {len(models)} congestion models")
    transition, emission, initial = json.loads(models.pop())
    values = [transition[a][b] for a, b in HMM_ORDER]
    for state in range(3):
        values += [initial[state], *emission[state]]
    return [f"{value:g}" for value in values]


def check_figures(paper: Paper) -> None:
    """Figures and design tables: maps, demo replay, diagnostics, pilots, settings and seeds."""
    protocol = load(CONFIGS / "protocol.json")
    splits = protocol["post_hoc_seed_splits"]

    # Maps and loads.
    shapes = map_shapes()
    paper.fact("segment maps cover exactly the free cells",
               all(set(segments) == free for _, _, free, segments in shapes.values()))
    trace = demo_trace()
    small_rows, small_cols, small_free, _ = shapes["small"]
    paper.fact("the demo runs on the study's small map",
               (trace["warehouse"]["rows"], trace["warehouse"]["cols"]) == (small_rows, small_cols)
               and {tuple(cell) for cell in trace["warehouse"]["obstacles"]}
               == {(a, b) for a in range(small_rows) for b in range(small_cols)} - small_free)
    for name in (MAP1, MAP2):
        members = defaultdict(list)
        for cell, segment in shapes[name][3].items():
            members[segment].append(cell)
        sizes = sorted(len(cells) for cells in members.values())
        aisles = [cells for cells in members.values()
                  if len(cells) >= 100 and len({cell[0] for cell in cells}) == 1]
        paper.fact(f"{name}: long aisles are single segments; other segments are small",
                   len(aisles) >= 10 and sizes[len(sizes) // 2] <= 4)
    e5_cases = load(CONFIGS / "m2_e5_evaluation.json")
    paper.fact("E5 maps and loads", {(case["map_name"], case["arrival_rate"]) for case in e5_cases}
               == {(name, rate) for name, _, rate in e5_loads()})
    paper.table("tab:maps", maps_rows(), kind="design")

    # Demo replay and the worked-example figures.
    replayed, stored, worst = demo_replay()
    paper.fact("the demo replay reproduces every stored risk within its rounding",
               replayed == stored and worst <= 0.5e-4 + 1e-12)
    paper.fact("stored demo risks have four decimals", all(
        round(value, 4) == value for frame in trace["frames"] for row in frame["risk"]
        for value in row if value is not None))
    config = trace["config"]
    paper.fact("the demo seed is a validation seed",
               config["seed"] in protocol["seed_splits"]["validation"])
    paper.constant("demo seed", f"validation seed {config['seed']}")
    frame = figure_constant("SNAPSHOT_FRAME")
    paper.fact("loop and decision figures show the assignment table's frame",
               frame == figure_constant("DECISION_FRAME") == 3)
    paper.constant("loop frame", f"show frame {frame}")
    probe = {f["t"]: f for f in trace["frames"]}[1]["probe"]["pos"]
    paper.constant("probe filter", f"at cell $({probe[0]},{probe[1]})$ over frames "
                   f"1--{figure_constant('PROBE_FRAMES')}")
    paper.constant("decision risk term", f"risk term ${r(config['policy_risk_weight'], 0)}R_i$")

    # E5 differences and decision diagnostics.
    plotted = [row for row in rows(E5 / "report/comparisons.csv")
               if row["metric"] == "measurement_backlog_area" and row["reference"] == "risk_aware"
               and row["treatment"] in ("tabular", "dqn", "double_dqn")]
    paper.fact("E5 forest plot: five seeds per point, 95% intervals", len(plotted) == 18 and all(
        row["n_pairs"] == "5" and row["confidence"] == "0.95" for row in plotted))
    paper.fact("E5 learners have three training repeats",
               len(load(CONFIGS / "m2_study.json")["training_seeds"]) == 3)
    from mapf_warehouse.experiments.m2_pilot import paired_bootstrap
    source = inspect.getsource(paired_bootstrap)
    paper.fact("pilot intervals are 95% percentile intervals",
               "np.percentile(means, 2.5)" in source and "np.percentile(means, 97.5)" in source)
    paper.constant("bootstrap bars", "95\\% paired bootstrap intervals")
    manifest = load(DIAGNOSTICS / "manifest.json")
    paper.fact("diagnostics replay every E5 episode exactly",
               manifest["replay_matches"] == manifest["cases"] == len(e5_cases))
    paper.claim("diagnostic replays", f"Exact replays of all {manifest['cases']} E5 episodes")
    (ticks,) = {case["max_steps"] for case in e5_cases}
    paper.constant("episode length", f"episode of {ticks} ticks")
    paper.fact("diagnostic sample sizes", all(
        row["seeds"] == "5" and row["training_seeds"]
        == ("0" if row["policy"] in ("nearest", "risk_aware") else "3")
        for row in rows(DIAGNOSTICS / "summary.csv")))
    heavy = {name: max(rate for map_name, _, rate in e5_loads() if map_name == name)
             for name, _ in MAP_LABELS}
    greedy = {name: diagnostic(name, heavy[name], "risk_aware") for name, _ in MAP_LABELS}
    dqn = {name: diagnostic(name, heavy[name], "dqn") for name, _ in MAP_LABELS}
    paper.claim("real choices", f"held {r(greedy['small']['mean_real_choices_per_episode'])} real "
                f"choices on the small map at heavy load, and only "
                f"{r(greedy[MAP1]['mean_real_choices_per_episode'])} and "
                f"{r(greedy[MAP2]['mean_real_choices_per_episode'])} on Map~1 and Map~2, where no "
                f"robot was idle on {pct(greedy[MAP1]['mean_ticks_no_idle_fraction'])}\\% and "
                f"{pct(greedy[MAP2]['mean_ticks_no_idle_fraction'])}\\% of ticks")
    paper.claim("DQN value gap", f"differed by only "
                f"{pct(dqn['small']['mean_q_gap_rel_median'], 2)}\\% of the best value")
    paper.claim("DQN waits", f"DQN waited voluntarily "
                f"{r(dqn[MAP1]['mean_voluntary_waits_per_episode'])} and "
                f"{r(dqn[MAP2]['mean_voluntary_waits_per_episode'])} times per episode")
    tabular = diagnostic("small", heavy["small"], "tabular")
    paper.claim("tabular learned comparisons", f"learned values in only "
                f"{pct(tabular['tabular_learned_comparison_rate'])}\\% of its real choices")
    paper.claim("tabular unseen actions", f"In {pct(tabular['tabular_chose_unvisited_rate'])}\\% "
                f"it chose an action with no table entry")
    paper.fact("tabular real choices are learned, unseen-winner or all-unseen", abs(sum(
        float(tabular[key]) for key in ("tabular_learned_comparison_rate",
                                        "tabular_chose_unvisited_rate",
                                        "tabular_all_unvisited_rate")) - 1) < 0.01)
    paper.fact("v1 rewards are never positive", "reward = -float(" in (
        ROOT / "src/mapf_warehouse/assignment/environment.py").read_text())
    paper.fact("waiting multiplies DQN's real choices", all(
        float(dqn[name]["mean_real_choices_per_episode"])
        > 10 * float(greedy[name]["mean_real_choices_per_episode"]) for name in (MAP1, MAP2)))
    paper.table("tab:rl-diagnostics", diagnostics_rows(), kind="diagnostic")

    # Routing figure.
    m3c = load(CONFIGS / "m3_study.json")
    bars = [row for row in rows(M3 / "report/e6_summary.csv")
            if row["scope"] == "both" and row["condition"] == "no_risk"
            and row["planner"] in ("ca_star", "whca_star", "ecbs") and row["fleet"] in ("4", "8")]
    (runs,) = {row["planned"] for row in bars}
    paper.fact("E6 timing bars are complete", len(bars) == 6
               and all(row["planned"] == row["complete"] for row in bars))
    paper.constant("E6 bar size", f"{runs} runs per bar")
    sweep = [row for row in rows(M3 / "report/e7_sweeps.csv") if row["scope"] == "both"
             and row["factor"] == "risk_weight" and row["metric"] == "sum_of_costs"]
    (instances,) = {row["planned"] for row in sweep}
    fleets = {row["fleet"] for row in rows(M3 / "live.csv")
              if row["study"] == "E7" and row["factor"] == "risk_weight"}
    paper.fact("E7 risk sweep fleet", fleets == {str(m3c["sweep_fleet"])})
    paper.constant("E7 sweep size", f"with {m3c['sweep_fleet']} robots on {instances} paired "
                   "instances")
    capped = {float(row["level"]) for row in sweep if row["planned"] != row["complete"]}
    paper.fact("only the largest risk weight capped runs",
               capped == {max(float(row["level"]) for row in sweep)})
    paper.constant("E7 capped weight", f"At $\\beta={r(max(capped), 0)}$ only finished runs enter")
    paper.constant("E7 default weight", f"relative to the default $\\beta={m3c['risk_weight']:g}$")

    # E9 placement figure.
    placement = ("hmm_risk", "hmm_assignment", "hmm_planner", "oracle_planner")
    focused = [row for row in rows(E9S / "report/summary.csv") if row["variant"] in placement]
    paper.fact("E9 placement: two seeds per map at the heavy load", focused and all(
        row["planned_seeds"] == row["usable_seeds"] == "2"
        and json.loads(row["group"])["arrival_rate"] == protocol["system_loads"]["higher"]
        for row in focused))
    paper.fact("E9 placement variants share the controller", all(
        episode["policy"] == "risk_aware" and episode["planner"] == "whca_star"
        for episode in rows(E9S / "episodes.csv") if episode["condition"] in placement[1:]))

    def blocked(variant: str, map_name: str) -> float:
        return float(one((row for row in focused if row["variant"] == variant
                          and row["metric"] == "measurement_blocked_move_attempts"
                          and json.loads(row["group"])["map_name"] == map_name),
                         f"E9 placement {variant} {map_name}")["mean"])
    paper.fact("routing risk, not assignment-only risk, lowers blocked entries", all(
        blocked("hmm_assignment", name) > max(blocked(v, name) for v in placement if
                                              v != "hmm_assignment") for name in (MAP1, MAP2)))

    # Appendix: headroom and target noise.
    headroom = load(HEADROOM / "manifest.json")
    paper.fact("headroom seeds are the v2 validation seeds", headroom["seeds"] == splits["validation"])
    paper.constant("headroom seeds", f"On validation seeds {seed_span(headroom['seeds'])}")
    summary = rows(HEADROOM / "summary.csv")

    def rule(policy: str, rate: float) -> dict:
        return one((row for row in summary if row["policy"] == policy
                    and float(row["arrival_rate"]) == rate), f"headroom {policy} {rate}")
    near, high = rule("busy_robot_wait", 0.2), rule("busy_robot_wait", 0.22)
    paper.claim("headroom rule", f"beat risk-aware greedy by {r(near['mean_difference'])} (95\\% CI "
                f"[{r(near['ci95_low'])}, {r(near['ci95_high'])}]) at load "
                f"{float(near['arrival_rate']):g} and by {r(high['mean_difference'])} "
                f"([{r(high['ci95_low'])}, {r(high['ci95_high'])}]) at load "
                f"{float(high['arrival_rate']):g}")
    weight = float(headroom["reference"].removeprefix("risk_aware_"))
    paper.constant("headroom reference", f"risk-aware greedy with $\\alpha={r(weight, 0)}$")
    others = [row for row in summary if row["policy"].startswith("risk_aware_")
              and row["policy"] != headroom["reference"]]
    paper.fact("no other risk weight has an interval above zero",
               bool(others) and all(float(row["ci95_low"]) <= 0 for row in others))
    paper.fact("ten episodes per headroom and pilot point",
               {row["episodes"] for row in summary} == {"10"}
               and {row["paired_episodes"] for row in rows(PILOT_V2 / "evaluation/pilot_summary.csv")}
               == {"10"})
    paper.constant("points per estimate", "$n=10$")
    noise = headroom["noise"]
    target = one((row for row in rows(HEADROOM / "target_noise_summary.csv")
                  if float(row["arrival_rate"]) == max(noise["loads"]) and row["action"] == "wait"
                  and row["busy_robot_sooner"] == "True"), "target noise")
    paper.constant("noise load", f"For single decisions at load {max(noise['loads']):g}")
    paper.constant("noise horizon", f"discounted {noise['horizon']}-tick return")
    paper.fact("six resampled futures", noise["futures"] == 6)
    paper.claim("target noise", f"gained {r(target['mean_signal'], 2)} on average, while its return "
                f"varied with a standard deviation of {r(target['mean_noise_sd'])} across futures")

    # Appendix: validation pilot.
    pilots = v2_settings()["pilots"]
    (training,) = {tuple(rate for _, rate in p["loads"]) for p in pilots.values()}
    paper.constant("pilot training", f"trained on seed {pilots['es_v2']['training_seeds'][0]}, "
                   f"alternating loads {training[0]:g} and {training[1]:g}, and was selected on "
                   f"seeds {seed_span(splits['validation'])}")
    loads = pilot_loads()
    paper.constant("pilot scoring", f"score the selected checkpoints once on seeds "
                   f"{seed_span(splits['validation_check'])}, at loads {loads[0]:g}, {loads[1]:g} "
                   f"and {loads[2]:g}")
    prior = [pilot_row("prior_only", rate) for rate in loads]
    tabular = [pilot_row("tabular_v2", rate) for rate in loads]
    paper.fact("prior-only ties every pilot episode", all(row["ties"] == row["paired_episodes"]
                                                         for row in prior))
    paper.claim("prior-only ties", "tied risk-aware greedy in all "
                f"{sum(int(row['paired_episodes']) for row in prior)} episodes")
    paper.fact("tabular v2 loses every pilot episode", all(row["losses"] == row["paired_episodes"]
                                                          for row in tabular))
    paper.claim("tabular v2 losses", "Tabular v2 lost all "
                f"{sum(int(row['paired_episodes']) for row in tabular)}")
    diagnostics = rows(PILOT_V2 / "evaluation/decision_diagnostics.csv")

    def pilot_mean(policy: str, rate: float, column: str) -> float:
        values = [float(row[column]) for row in diagnostics
                  if row["policy"].split("[")[0] == policy and float(row["arrival_rate"]) == rate]
        if len(values) != 10:
            raise ValueError(f"expected 10 pilot episodes for {policy} at {rate}")
        return sum(values) / len(values)
    top = max(loads)
    paper.fact("tabular v2 key caps the queue at five", "else 3 if queue <= 4 else 4" in (
        ROOT / "src/mapf_warehouse/assignment/q_learning_v2.py").read_text())
    paper.fact("the prior-only control never waits", pilot_mean(
        "prior_only", top, "wait_rate_when_assignable") == 0)
    paper.claim("tabular v2 waits", f"At load {top:g} it waited in "
                f"{pct(pilot_mean('tabular_v2', top, 'wait_rate_when_assignable'))}\\% of "
                "assignable decisions")
    paper.claim("tabular v2 backlog", "with "
                f"{r(pilot_mean('tabular_v2', top, 'final_backlog'))} unfinished tasks on average, "
                f"against {r(pilot_mean('prior_only', top, 'final_backlog'))} for the control")
    above = [(row["policy"].split("[")[0], float(row["arrival_rate"]))
             for row in rows(PILOT_V2 / "evaluation/pilot_summary.csv") if float(row["ci95_low"]) > 0]
    paper.fact("only ES v2 at one load has an interval above zero", len(above) == 1
               and above[0][0] == "es_v2")
    paper.constant("pilot ES", f"Only ES v2, at load {above[0][1]:g}, had an interval above zero")
    episodes = {name: p["episodes"] for name, p in pilots.items()}
    paper.fact("an ES pair costs two simulations", episodes["es_v2"] * 2 == episodes["dqn_v2"])
    paper.constant("pilot budgets", f"its {episodes['es_v2']} pairs use as many simulations as "
                   f"{episodes['dqn_v2']} episodes")
    paper.constant("pilot table seeds", f"Seeds {seed_span(splits['validation_check'])} were never "
                   "used for selection")
    paper.constant("pilot table header", "Policy & " + " & ".join(
        f"$\\lambda={rate:g}$" for rate in loads))
    paper.table("tab:pilot", pilot_rows(), kind="pilot")

    # Appendix: settings, seeds and the congestion model.
    s = v2_settings()
    from mapf_warehouse.assignment import dqn_v2
    from mapf_warehouse.assignment.es_v2 import WAIT_PARAMETERS
    searched = s["pilots"]["es_v2"]["learners"][0]["hyperparameters"]
    paper.fact("the pilot ES searched the Wait weights with default steps",
               list(searched["search_parameters"]) == list(WAIT_PARAMETERS)
               and (searched["sigma"], searched["learning_rate"], searched["population"])
               == (s["es"]["sigma"], s["es"]["learning_rate"], s["es"]["population"]))
    paper.fact("DQN v2 uses Adam", "Adam step" in inspect.getsource(dqn_v2))
    paper.fact("epsilon decays over half the episodes",
               "max(1, config.episodes // 2)" in (ROOT / "src/mapf_warehouse/experiments/"
                                                   "m2_train.py").read_text())
    paper.table("tab:hyper", hyper_rows(), kind="setting")
    v1 = protocol["seed_splits"]
    every = [set(v) for v in splits.values()] + [set(v) for v in v1.values()]
    paper.fact("seed splits are disjoint", sum(map(len, every)) == len(set().union(*every)))
    paper.fact("E9 uses the v1 evaluation seeds", {case["seed"] for case in
                                                   load(CONFIGS / "e9_system.json")}
               == set(v1["evaluation"]))
    paper.fact("capacity pilot seeds", {int(row["seed"]) for row in
                                        rows(RESULTS / "m2/capacity-pilot-v2/episodes.csv")}
               == set(splits["capacity_pilot"]))
    paper.table("tab:seeds", seed_rows(), kind="seed split")
    anchor = paper.text.find("\\label{fig:hmm-model}")
    start = paper.text.rfind("\\begin{tikzpicture}", 0, anchor)
    picture = paper.text[start:paper.text.find("\\end{tikzpicture}", start)]
    drawn = [number for label in re.findall(r"node\[(?:lab|em)[^\]]*\](?:\s*at\s*\([^)]*\))?\s*\{([^{}]*)\}", picture)
             for number in re.findall(r"\d+(?:\.\d+)?", label)]
    paper.fact("HMM diagram numbers match the E9 congestion model",
               anchor > 0 and drawn == hmm_values())
    paper.fact("M3 and E9 share the congestion model", [m3c["transition"], m3c["emission"],
                                                        m3c["initial"]]
               == [load(CONFIGS / "e9_system.json")[0][key]
                   for key in ("transition", "emission", "initial")])


E5B = RESULTS / "m2/e5b-v1"
E5B_LABELS = (("nearest", "Nearest"), ("risk_aware", "Risk-aware greedy"),
              ("prior_only", "Prior only"), ("busy_robot_wait", "Busy-robot Wait"),
              ("tabular", "Tabular v1"), ("dqn", "DQN v1"),
              ("double_dqn", "Double DQN v1"), ("tabular_v2", "Tabular v2"),
              ("dqn_v2", "DQN v2"), ("double_dqn_v2", "Double DQN v2"),
              ("es_v2", "ES v2"))


def e5b_mean(metric: str, map_name: str, rate: float, policy: str) -> float:
    row = one((row for row in rows(E5B / "report/summary.csv") if row["metric"] == metric
               and row["map"] == map_name and float(row["arrival_rate"]) == rate
               and row["policy"] == policy), f"E5b summary {metric} {map_name} {rate} {policy}")
    if row["status"] != "complete":
        raise ValueError(f"E5b summary is incomplete: {row}")
    return float(row["mean"])


def e5b_pair(metric: str, map_name: str, rate: float, policy: str,
             reference: str = "risk_aware") -> dict:
    row = one((row for row in rows(E5B / "report/comparisons.csv") if row["metric"] == metric
               and row["map"] == map_name and float(row["arrival_rate"]) == rate
               and row["treatment"] == policy and row["reference"] == reference),
              f"E5b contrast {metric} {map_name} {rate} {policy} vs {reference}")
    if row["status"] != "complete":
        raise ValueError(f"E5b contrast is incomplete: {row}")
    return row


def e5b_diagnostic(map_name: str, rate: float, policy: str) -> dict:
    return one((row for row in rows(E5B / "report/decision_diagnostics_summary.csv")
                if row["map_name"] == map_name and float(row["arrival_rate"]) == rate
                and row["policy"] == policy), f"E5b diagnostics {map_name} {rate} {policy}")


def e5b_table_rows() -> dict[str, list[list[str]]]:
    """Rebuild the final E5b paper tables from archived report rows."""
    gate, small, diagnostics, risk = [], [], [], []
    maps = dict(MAP_LABELS)
    for row in rows(E5B / "report/gate.csv"):
        hand = e5b_pair("measurement_backlog_area", row["map"], float(row["arrival_rate"]),
                        row["policy"], "busy_robot_wait")
        gate.append([maps[row["map"]], f"{float(row['arrival_rate']):g}", row["n_pairs"],
                     (f"${signed(row['mean_difference'], 1)}$ "
                      f"$[{r(row['ci_low'])}, {r(row['ci_high'])}]$"),
                     f"{row['wins']}/{row['losses']}/{row['ties']}",
                     "$<0.001$" if float(row["holm_p"]) < 0.001 else r(row["holm_p"], 3),
                     row["outcome"], f"${signed(hand['mean_difference'], 1)}$ "
                     + interval(hand, math=True)])
    rates = sorted({float(row["arrival_rate"]) for row in rows(E5B / "report/gate.csv")
                    if row["map"] == "small"})
    for policy, label in E5B_LABELS:
        small.append([label, *(f"{comma(e5b_mean('measurement_backlog_area', 'small', rate, policy))}"
                               f" / {r(100 * e5b_mean('throughput_per_tick', 'small', rate, policy), 2)}"
                               for rate in rates)])
    labels = dict(E5B_LABELS)
    for rate in rates:
        for policy in ("risk_aware", "busy_robot_wait", *V2_NAMES):
            row = e5b_diagnostic("small", rate, policy)
            diagnostics.append([f"{rate:g}", labels[policy],
                                r(row["mean_real_choices_per_episode"]),
                                r(row["mean_voluntary_waits_per_episode"]),
                                pct(row["voluntary_wait_rate"]),
                                pct(row["mean_ticks_no_idle_fraction"]),
                                pct(row["learned_decided_rate"])
                                if policy in V2_NAMES else "--"])
    selection = load(RESULTS / "m2/capacity-pilot-v2/selection.json")
    conditions = (("no_risk", "None"), ("hmm_risk", "HMM, both"),
                  ("hmm_assignment", "HMM, assignment"), ("hmm_planner", "HMM, routing"),
                  ("oracle_system", "Oracle, both"))
    winner = load(RESULTS / "m2/train-v2/validation_winner.json")["winner"]
    for map_name in (MAP1, MAP2):
        rate = selection[map_name]["near_capacity_arrival_rate"]
        for policy in ("risk_aware", winner):
            for condition, condition_label in conditions:
                if policy != "risk_aware" and condition in ("hmm_assignment", "hmm_planner"):
                    continue
                name = policy + ("@" + condition if condition != "hmm_risk" else "")
                risk.append([maps[map_name], labels[policy], condition_label,
                             comma(e5b_mean("measurement_backlog_area", map_name, rate, name)),
                             r(100 * e5b_mean("throughput_per_tick", map_name, rate, name), 2)])
    return {"tab:e5b-gate": gate, "tab:e5b-small": small,
            "tab:e5b-diagnostics": diagnostics, "tab:e5b-risk": risk}


def check_e5b_protocol(paper: Paper) -> None:
    configs = {name: load(CONFIGS / f"m2_train_v2_{name}.json") for name in V2_NAMES}
    td, es = configs["dqn_v2"], configs["es_v2"]
    paper.fact("final training budgets match", all(
        c["training_seeds"] == [10000, 10001, 10002]
        and c["episodes"] * (2 if name == "es_v2" else 1) == 1000
        and c["episodes"] // c["validation_every"] == 20 for name, c in configs.items()))
    paper.constant("final training seeds", f"Final training uses seeds {seed_span(td['training_seeds'])}")
    train_loads = [rate for _, rate in td["loads"]]
    paper.fact("final training loads agree", all(
        [rate for _, rate in c["loads"]] == train_loads for c in configs.values()))
    validation_loads = load(RESULTS / "m2/train-v2/validation_winner.json")["validation_loads"]
    paper.fact("final validation uses the training loads",
               [rate for _, rate in validation_loads] == train_loads)
    paper.claim("final training loads", f"alternates loads {train_loads[0]:g} and "
                f"{train_loads[1]:g} on the small map; validation uses both loads")
    paper.constant("final training budget", f"Each TD learner trains for {comma(td['episodes'], 0)} "
                   f"episodes and ES for {es['episodes']} antithetic pairs, giving each run "
                   f"{comma(td['episodes'], 0)} training simulations")
    paper.constant("final checkpoint schedule", f"TD validation occurs every {td['validation_every']} "
                   f"episodes and ES validation every {es['validation_every']} pairs: each run offers "
                   f"{td['episodes'] // td['validation_every']} checkpoints")
    from mapf_warehouse.experiments.m2_e5b import WAREHOUSE_SEEDS, e5b_loads, e5b_seeds
    loads = e5b_loads()
    paper.constant("final evaluation grid", f"The small map uses all {len(e5b_seeds())} evaluation "
                   "seeds at loads " + ", ".join(f"{rate:g}" for _, rate in loads['small'][:2])
                   + f" and {loads['small'][2][1]:g}; each proposal map uses the first {WAREHOUSE_SEEDS} "
                   "at " + ", ".join(f"{rate:g}" for _, rate in loads[MAP1][:2])
                   + f" and {loads[MAP1][2][1]:g}.")
    paper.fact("proposal map loads agree", loads[MAP1] == loads[MAP2])
    training = RESULTS / "m2/train-v2"
    selected = load(training / "validation_winner.json")
    labels = {"tabular_v2": "Tabular v2", "dqn_v2": "DQN v2",
              "double_dqn_v2": "Double DQN v2", "es_v2": "ES v2"}
    expected = []
    for row in selected["learners"]:
        expected.append([labels[row["learner"]],
                         *(str(row["selected_episode"][str(seed)]) for seed in td["training_seeds"]),
                         f"${grouped(row['mean_selected_validation_mean_reward'])}$",
                         f"${grouped(row['mean_minus_risk_aware'], sign=True)}$"])
        manifest = load(training / f"train-{row['learner']}/manifest.json")
        paper.fact(f"final {row['learner']} runs complete on committed source",
                   manifest["provenance"]["source_dirty"] is False
                   and len(manifest["runs"]) == 3
                   and all(run["status"] == "complete" for run in manifest["runs"]))
    paper.table("tab:final-checkpoints", expected, kind="training")


def check_e5b_results(paper: Paper) -> None:
    manifest = load(E5B / "manifest.json")
    report = load(E5B / "report/gate.json")
    cases = manifest["cases"]
    counts = Counter(case["status"] for case in cases)
    paper.fact("E5b clean simulation and report sources",
               manifest["provenance"]["source_dirty"] is False
               and report["report_provenance"]["source_dirty"] is False)
    paper.fact("E5b every measured horizon completed",
               sum(counts[s] for s in ("complete", "horizon_reached")) == len(cases)
               and report["failures"]["evaluation_cases"] == 0
               and report["failures"]["training_runs"] == 0
               and report["failures"]["recorder_mismatches"] == 0)
    runs = [run for name in V2_NAMES for run in
            load(RESULTS / f"m2/train-v2/train-{name}/manifest.json")["runs"]]
    paper.claim("E5b training completion", f"All {len(runs)} final training runs completed")
    paper.claim("E5b evaluation completion", f"All {comma(len(cases), 0)} held-out cases completed "
                f"the measurement window; {comma(counts['horizon_reached'], 0)} retained "
                "unfinished tasks at the horizon")
    missing = rows(E5B / "report/missing_groups.csv")
    paper.fact("E5b missing metrics are only conditional service times",
               {row["metric"] for row in missing} == {"mean_service_time_completed"}
               and report["failures"]["missing_seed_groups_gate_metric"] == 0)
    paper.claim("E5b undefined service groups", "Completed-task service time was undefined for "
                f"{len(missing)} policy--seed groups")
    paper.fact("E5b gate result", report["validation_winner"] == "es_v2"
               and (report["wins"], report["ties"], report["losses"], report["incomplete"])
               == (2, 7, 0, 0) and not report["most_cases"])
    paper.fact("E5b planned evaluation denominators", len(cases) == 2870 and all(
        row["n_pairs"] == (30 if row["map"] == "small" else 10) for row in report["cells"]))
    paper.claim("E5b gate counts", "ES wins two of the nine prespecified cells, "
                "with seven ties and no losses")
    # Power: tied seeds drop out of the sign test; with n untied seeds the smallest
    # two-sided p is 2 / 2**n, so n <= 5 cannot reach 0.05 even without adjustment.
    words = dict(enumerate(["zero", "one", "two", "three", "four", "five", "six",
                            "seven", "eight", "nine", "ten"]))
    warehouse = [row for row in report["cells"] if row["map"] != "small"]
    seeds = {row["n_pairs"] for row in warehouse}
    untied = [row["wins"] + row["losses"] for row in warehouse]
    starved = [n for n in untied if 2 / 2 ** n >= 0.05]
    paper.fact("E5b warehouse sign tests match their untied seeds", all(
        row["sign_test_p"] >= 2 / 2 ** (row["wins"] + row["losses"]) for row in warehouse))
    paper.claim("E5b warehouse seeds", f"each has {words[seeds.pop()]} seeds" if len(seeds) == 1
                else "warehouse cells differ in seed count")
    paper.claim("E5b warehouse power", f"In {words[len(starved)]} of the {words[len(warehouse)]} "
                f"warehouse cells, at most {words[max(starved)]} seeds differed, so even an "
                "unadjusted test could not reach $p<0.05$")
    paper.constant("E5b setup", "30 small; 10/warehouse (2,870)")
    paper.constant("E5b setup policies", "4 controls; 3 v1, 4 v2 learners")
    training_seconds = sum(load(RESULTS / f"m2/train-v2/train-{name}/manifest.json")["spent_seconds"]
                           for name in V2_NAMES)
    evaluation_seconds = sum(a.get("wall_seconds", 0) for c in cases for a in c["attempts"])
    paper.claim("E5b compute", f"Final v2 training used {r(training_seconds / 3600)} summed "
                f"runner-hours and E5b evaluation used {r(evaluation_seconds / 3600)}")
    paper.fact("E5b wins only small near/heavy",
               {(row["map"], row["arrival_rate"]) for row in report["cells"]
                if row["outcome"] == "win"} == {("small", 0.2), ("small", 0.22)})
    near = e5b_pair("measurement_backlog_area", "small", 0.2, "es_v2")
    heavy = e5b_pair("measurement_backlog_area", "small", 0.22, "es_v2")
    percentages = [-float(row["mean_difference"]) /
                   e5b_mean("measurement_backlog_area", "small", rate, "risk_aware")
                   for rate, row in ((0.2, near), (0.22, heavy))]
    paper.claim("E5b ES backlog gains", "backlog falls by "
                f"{r(-float(near['mean_difference']))} task-ticks at load 0.2 and "
                f"{r(-float(heavy['mean_difference']))} at load 0.22, relative to risk-aware "
                f"greedy, or {pct(percentages[0])}\\% and {pct(percentages[1])}\\%")
    hand_near = e5b_pair("measurement_backlog_area", "small", 0.2, "es_v2", "busy_robot_wait")
    hand_heavy = e5b_pair("measurement_backlog_area", "small", 0.22, "es_v2", "busy_robot_wait")
    paper.claim("E5b ES versus hand rule", "ES minus the hand rule is "
                f"${r(hand_near['mean_difference'])}$ task-ticks at load 0.2 (95\\% CI "
                f"{interval(hand_near, math=True)}) and ${r(hand_heavy['mean_difference'])}$ "
                f"at load 0.22 ({interval(hand_heavy, math=True)})")
    paper.claim("E5b hand-rule sign tests", "the corresponding sign tests are "
                f"$p={r(hand_near['sign_test_p'], 3)}$ and $p={r(hand_heavy['sign_test_p'], 3)}$")
    episodes = rows(E5B / "episodes.csv")
    control = [row for row in episodes if row["policy"] == "prior_only"]
    refs = {(row["map_name"], row["arrival_rate"], row["seed"]): row for row in episodes
            if row["policy"] == "risk_aware" and row["condition"] == "hmm_risk"}
    paper.fact("E5b prior-only identity", all(all(
        row[metric] == refs[(row['map_name'], row['arrival_rate'], row['seed'])][metric]
        for metric in ("total_reward", "measurement_backlog_area", "throughput_per_tick",
                       "mean_service_time_completed")) for row in control))
    paper.claim("E5b prior-only count", f"all {len(control)} matched control episodes")
    small_rates = (0.08, 0.2, 0.22)
    paper.fact("E5b nearest greedy below risk-aware greedy on the small map", all(
        e5b_mean("measurement_backlog_area", "small", rate, "nearest")
        < e5b_mean("measurement_backlog_area", "small", rate, "risk_aware") for rate in small_rates))
    below = [rate for rate in small_rates
             if e5b_mean("measurement_backlog_area", "small", rate, "es_v2")
             < e5b_mean("measurement_backlog_area", "small", rate, "nearest")]
    paper.claim("E5b ES versus nearest", "ES's mean backlog is also below nearest greedy's at "
                "loads " + " and ".join(f"{rate:g}" for rate in below) + ", a descriptive comparison")
    paper.fact("E5b small ES throughput intervals include zero", all(
        (bounds := json.loads(e5b_pair("throughput_per_tick", "small", rate,
                                      "es_v2")["bootstrap_interval"]))[0] <= 0 <= bounds[1]
        for rate in (0.08, 0.2, 0.22)))
    paper.fact("E5b DQN revisions lack consistent backlog gains", all(
        (bounds := json.loads(e5b_pair("measurement_backlog_area", "small", rate,
                                      policy)["bootstrap_interval"]))[0] <= 0 <= bounds[1]
        for policy in ("dqn_v2", "double_dqn_v2") for rate in (0.08, 0.2, 0.22)))
    paper.fact("E5b tabular v2 backlog is higher", all(
        e5b_mean("measurement_backlog_area", "small", rate, "tabular_v2")
        > e5b_mean("measurement_backlog_area", "small", rate, "risk_aware")
        for rate in (0.08, 0.2, 0.22)))
    es, tabular = (e5b_diagnostic("small", 0.22, policy) for policy in ("es_v2", "tabular_v2"))
    paper.claim("E5b heavy waits", "At heavy load, ES waits on "
                f"{pct(es['voluntary_wait_rate'])}\\% of assignable ticks, while tabular v2 waits "
                f"on {pct(tabular['voluntary_wait_rate'])}\\%")
    for map_name in (MAP1, MAP2):
        for policy in ("risk_aware", "es_v2"):
            hmm, none, oracle = (e5b_mean("measurement_backlog_area", map_name, 0.01, name)
                                 for name in (policy, policy + "@no_risk", policy + "@oracle_system"))
            paper.fact(f"E5b risk means {map_name} {policy}", hmm < none and oracle >= hmm)
    for label, expected in e5b_table_rows().items():
        paper.table(label, expected, kind="e5b")
    paper.constant("E5b gate caption", "CIs are unadjusted 95\\% paired percentile bootstrap intervals")
    paper.constant("E5b small table denominator", "the same 30 held-out task seeds")
    paper.constant("E5b throughput scale", "throughput (tasks per 100 ticks)")
    paper.constant("E5b risk load", "near capacity ($\\lambda=0.01$)")
    paper.constant("E5b risk throughput scale", "throughput is tasks per 100 ticks")
    paper.constant("E5b gate figure denominator", "Points average 30 task seeds on the small map")
    paper.constant("E5b gate figure intervals", "Bars are unadjusted 95\\% paired bootstrap intervals")
    paper.constant("E5b diagnostic denominator", "over 30 task seeds")
    paper.constant("E5b diagnostic horizon", "Counts are per 700-tick episode")
    paper.constant("E5b appendix denominator", "Points average 30 small-map task seeds")
    paper.constant("E5b appendix intervals", "95\\% bootstrap intervals; these comparisons are descriptive")
    paper.constant("E5b limitations denominator", "E5b adds 30 task seeds on the small map")


def run_checks(path: Path = PAPER / "main.tex") -> tuple[list[str], Counter]:
    paper = Paper(path)
    for check in (check_setup, check_m1, check_m2, check_m3, check_e9, check_summary_text,
                  check_methods, check_demo, check_v2, check_figures, check_e5b_protocol,
                  check_e5b_results):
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
