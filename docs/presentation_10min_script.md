# Ten-minute presentation script

**Made:** December 6, 2026. **Presentation:** Monday, December 7, 2026.

This is the word-for-word version for the announced slot: **10 minutes of
presentation, then 10 minutes of Q&A**. It shortens the detailed
[15-minute team script](presentation_team_script.md); it keeps the same
13 slides, the same order (**Adithya → Soham → Min**) and the same handoff
lines, and it adds no new claims. Every number comes from the
[paper](../paper/main.tex). The 60/30/10 belief is an illustrative calculation.

Spoken length: about **1,220 words** without the optional replay. At 130 words
per minute this takes about **9:25**; at 140 it takes about 8:45. Faster speakers finish earlier.
Read it aloud once with a stopwatch and use your real time.

- **[Square brackets]** mark a sentence to drop if you are behind time.
- **Optional replay** (slide 13): include it only if a timed run without it
  ends by **9:00**. Switching windows and the replay together take about
  30 seconds.

Slide times are targets at 130 words per minute. Soham's part is shorter on
purpose: it leaves about 25 seconds of buffer for slide changes and handoffs.
The checkpoints below are the latest safe times.

| Checkpoint | Who | Latest time | If you are late |
|---|---|---|---|
| Handoff to Soham | Adithya | 3:20 | Drop bracketed sentences in part 1 |
| Handoff to Min | Soham | 6:40 | Drop bracketed sentences in part 2 |
| “Thank you” | Min | 9:45 | Skip the replay; keep the conclusion |

## Part 1 — Adithya (0:00–3:20, slides 1–5)

### Slide 1 — Opening (0:00–0:25)

“Good morning. We are Adithya Anand, Soham Bagayatkar and Minseong Kim. Our
project is *Intelligent Warehouse Robots Under Uncertainty*. Robots collect and
deliver items, but a short route may cross a blocked aisle, and two robots may
need the same narrow passage. We ask whether estimating congestion, learning
assignments and coordinating movement beat simpler rules.”

### Slide 2 — Three decisions (0:25–1:00)

“We split the problem into three modules. I explain what robots can infer
about congestion. Soham explains which robot gets the next task. Min explains
routing and the full-system results.

Tasks arrive over time, each with a pickup and a delivery. The layouts are MovingAI warehouse benchmarks; the congestion,
sensor reports and tasks are synthetic. This is a controlled simulation, not
physical robots. Robots do not cause congestion in our model, but they decide
where it can be sensed.”

### Slide 3 — HMM prediction and correction (1:00–1:45)

“Each aisle segment has a hidden state: free, congested or blocked. The
controller does not see it. Robots send noisy reports from nearby segments,
and many reports are missing.

A hidden Markov model keeps a belief: a probability for each state. The
transition matrix says how states change; the emission matrix says how likely
each report is in each state. Each tick has two steps. Predict: push the
belief through the transition matrix. Correct: weight it by the report's
likelihood and normalize. If the report is missing, we predict and skip the
correction. Missing does not mean free.”

### Slide 4 — Filtering versus learning (1:45–2:30)

“The output is a risk map. For example, a belief of sixty percent free, thirty
congested and ten blocked gives a risk of forty percent: the probability of
not free. It is not expected delay.

Filtering needs the model's parameters. We also implemented Baum–Welch, which
learns them from unlabeled reports, with restarts and validation data.
Tracking with the right model and learning the model are
different questions, so we tested both. The full-system studies use an earlier
model trained on denser logs; the system does not learn its parameters online.”

### Slide 5 — M1 evidence and handoff (2:30–3:20)

“With seventy-five percent of reports missing and no added noise, the filter
with known parameters reached fifty-eight-point-four percent accuracy, the
learned filter fifty-eight-point-two, and the stationary prior
forty-six-point-two. [Both filters were also much better calibrated than
holding the last report.]

But the gain did not grow with noise. At higher noise, the learned filter fell
below the prior: Baum–Welch converged without recovering the true parameters.
Convergence is not correctness. Coverage is the other limit, because robots
rarely observe most segments.

Filtering uses uncertain reports well; learning and sensing limit what it can
know. Soham will now explain how we use the estimate to choose which robot
receives the next task.”

## Part 2 — Soham (3:20–6:15, slides 6–9)

### Slide 6 — Actions and reward (3:20–4:05)

“Thank you. Given the risk estimate, which robot should take the next task?
We fix the task: the oldest one in the queue. The controller picks one of up
to three nearest idle robots, by obstacle-aware distance to the pickup, or it
waits. Invalid actions are masked.

We compare against two greedy rules: the nearest robot, and risk-aware greedy,
which adds estimated risk along the pickup path.

The learning reward is minus the number of unfinished tasks at every step,
queued or already assigned, so assigning a task does not make it disappear.
Summed over time, this is the backlog area in task-ticks.”

### Slide 7 — What DQN and Double DQN learn (4:05–4:55)

“The learners are tabular Q-learning, DQN and Double DQN. They see the queue
and backlog, robot availability and mean risk, and for each candidate its
pickup distance, path risk and idle time.

DQN approximates action values with a neural network, using replay and a
delayed target network. Double DQN lets the online network choose the next
action and the target network evaluate it. This reduces overestimation, [but
it guarantees nothing on our task].

Each learner trained for one thousand episodes under three seeds on a small
map. Validation seeds picked checkpoints, and held-out tests used them frozen,
including on the larger maps.”

### Slide 8 — M2 evidence (4:55–5:40)

“Training showed progress: early neural policies waited even when they could
assign, and by the end that had almost disappeared. But training progress is
not superiority.

On held-out seeds under heavy load, DQN and Double DQN had lower throughput
and more backlog than both greedy rules on all three maps. On Map One, DQN's
backlog was about seven hundred and forty-six task-ticks larger than
risk-aware greedy's. [We report backlog with service time, because service time
counts only completed tasks and can hide unfinished work.]

Limited training, compressed features and transfer are plausible causes, not
isolated ones. DQN also lost on its small training map.”

### Slide 9 — The policy used in the full system (5:40–6:15)

“So the full-system study and the demo use risk-aware greedy assignment, not
DQN. Assignment uses the belief at the start of each tick; sensing then updates
it for routing.

My conclusion: a learner must earn its place against a strong simple baseline,
and here the greedy rules stayed stronger. Once a robot has a task, it still
needs a compatible route through shared aisles. Min will explain that final
part.”

## Part 3 — Min (6:15–9:25, slides 10–13)

### Slide 10 — Routing and reservations (6:15–7:00)

“Thank you. Independent shortest paths are not enough: two robots could take
the same cell at the same time, or swap across an edge. Cooperative A-star
plans against reservations in space and time. WHCA-star limits that
coordination to a window, executes a short prefix, and replans.

We use a window of eight steps and a prefix of one. The window is how far we
coordinate; the prefix is how long we act before replanning. Hidden delays
make execution differ from plans, so we replan from observed positions.
[We also built windowed ECBS and an optimal CBS reference.] Collision
avoidance does not guarantee progress.”

### Slide 11 — Risk helps until the window postpones progress (7:00–7:55)

“We add estimated risk to each move's cost, with a weight called beta. At beta
zero-point-three, HMM risk cut executed routing cost by about eight percent for
four robots and six percent for eight.

Large weights expose a structural failure. The planner charges risk inside its
window, but its distance-to-goal estimate at the window edge ignores risk. So
it can keep a risky crossing just beyond the horizon, and make the same choice
at every replan. Robots then wait or shuffle without finishing. Both windowed
planners fail this way, so the failure belongs to the objective, not the
search. [For one robot with fixed risk, we derived a sufficient condition for
arrival; we can explain it in questions.]”

### Slide 12 — Combined results (7:55–8:50)

“The system study combines the HMM estimate, risk-aware greedy assignment and
rolling WHCA-star. We compared no risk, HMM risk, and an evaluation-only oracle
that sees the current hidden state: two maps, two loads and ten held-out seeds,
one hundred and twenty episodes.

Under heavy load, HMM risk cut blocked-entry attempts by fourteen to
twenty-eight percent and movement delays by seven to eleven percent.
Throughput did not rise detectably. About thirty tasks arrived per window, but
only nine to ten were completed, so the saved time could not close that
capacity gap. [The oracle did not dominate either: it knows the present, not
the future, so it is not an upper bound.]”

### Slide 13 — Optional replay (only if a run without it ends by 9:00)

*Say “saved replay” unless you actually ran the Python command just before.*

“This is a saved replay from the actual Python simulator. Colors show the HMM's
estimated risk, the panel shows the risk-aware greedy choice, and the trails
show executed motion. It shows how the modules connect; the comparisons come
from the held-out studies.”

### Slide 13 — Conclusion (8:50–9:25)

“To conclude: filtering is limited by learning and sensing coverage; learned
assignment did not beat greedy; finite windows can postpone progress; and in
the full system, fewer delays did not raise throughput detectably. None of our
four hypotheses held as stated, and for most failures we tested an
explanation. The limits are synthetic congestion, grid motion, small fleets
and few seeds. Estimation, objectives and system constraints must be evaluated
together. Thank you. We are happy to take questions.”

## What moved to Q&A

These details are in the 15-minute script and the paper. Say them only when asked.

- **Adithya:** the Baum–Welch E-step and M-step; recovery errors (RMSE 0.019 at
  zero noise against 0.260 at noise 0.5, after convergence in 106 iterations);
  report coverage of 0.28–6.4% of segment-ticks in E3 and under 1% in E9;
  calibration (top-label ECE 0.029 for the filter against 0.199 for the last
  report).
- **Soham:** network size and hyperparameters; the exact backlog values
  (7,620 against 8,366 task-ticks on Map 1); the service-time example (DQN
  269.5 ticks against 281.1 for risk-aware greedy, over fewer completed tasks).
- **Min:** the arrival condition, beta times (maximum risk minus minimum risk)
  less than one; the E8 comparison with CBS; the oracle explanation if it was
  cut.

## Sources

Part 1: paper sections M1 and E1–E3 (Table 2). Part 2: M2, E4 and E5
(Table 3). Part 3: M3, E6–E7, E9 (Table 6) and the hypothesis table. The
existing [presentation plan](presentation_plan.md) has the Q&A table and the
[demo runbook](presentation_demo.md) has the replay commands.
