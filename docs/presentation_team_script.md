# Three-person presentation script

**Updated:** December 2, 2026. **Presentation:** December 7, 2026.

The talk has **three consecutive parts**, in this order: **Adithya → Soham →
Min (Minseong)**. Each person owns about five minutes. Adithya opens the talk;
Min presents the combined results, narrates the optional replay and closes.
The slide cues below are not words to read aloud. Timings are rehearsal
targets, not guarantees; allow pauses and practise with a timer.
They follow the saved 13-slide Spaces deck, *Warehouse Robots — Adithya,
Soham and Min*.

The professor's announced slot is **10 minutes presenting plus 10 minutes
of Q&A**. This is the detailed 15-minute rehearsal script. Use the shorter
delivery instructions at the end unless extra presentation time is confirmed.

| Part | Speaker | Time | Slides | Responsibility |
|---|---|---|---|---|
| 1 | Adithya | 0:00–5:00 | 1–5 | Opening, system, HMM estimation and M1 findings |
| 2 | Soham | 5:00–10:00 | 6–9 | Assignment, reinforcement learning, M2 findings and integration handoff |
| 3 | Min | 10:00–15:00 | 10–13 | Routing, combined results, optional replay and conclusion |

## Part 1 — Adithya: what the robots need to know

### Slide 1 — Opening, about 30 seconds

“Good morning. We are Adithya Anand, Soham Bagayatkar and Minseong Kim. Our
project is *Intelligent Warehouse Robots Under Uncertainty*.

Imagine several robots collecting and delivering items in a warehouse. A
short route may pass through a blocked aisle, and two robots may need the
same narrow passage. Our question is whether estimating congestion, learning
task assignments and coordinating movement can improve performance over
simpler rules.”

### Slide 2 — Three decisions, about 60 seconds

“We divide the problem into three modules.

My section explains what the robots can infer about congestion. Soham will
explain which robot receives the next task. Min will explain how robots move
through shared space, followed by the full-system results.

The warehouse is a grid. Traversable cells form a graph, and a robot moves to
a neighboring cell or waits. Tasks arrive over time; each requires a pickup
and a delivery.

The experiment layouts come from the MovingAI benchmark collection. The
congestion, sensor reports and task arrivals are synthetic. This is a
controlled simulation study, not an experiment with physical warehouse robots.

Congestion changes independently of robot motion in our model. However,
robots determine where we can sense it. An assignment or route therefore
also changes the information available later.”

### Slide 3 — HMM prediction and correction, about 75 seconds

“Each warehouse segment has a hidden state: free, congested or blocked. We
do not give that hidden state to the operational controller. Instead, robots
receive noisy reports from nearby segments, and some reports are missing.

We use a hidden Markov model to maintain a belief: a probability distribution
over the three states. Its transition matrix describes how states change.
Its emission matrix describes how likely a sensor report is under each state.

Filtering has two steps. First, prediction: propagate the previous belief
through the transition matrix. Second, correction: weight that prediction
by the likelihood of the observed report and normalize.

When a report is missing, we perform prediction and skip correction. Missing
data does not mean that an aisle is free, and we do not preserve an old report
as if it were current evidence.

The output is a risk map. Each cell receives the probability that its segment
is congested or blocked. Assignment and routing can then use the same
probabilistic estimate.”

### Slide 4 — Filtering versus learning, about 65 seconds

“For an illustrative belief of sixty percent free, thirty percent congested
and ten percent blocked, the risk is forty percent. That is the probability
of a non-free state. It is not expected delay: congestion can slow an entry,
while blockage prevents it.

Filtering assumes model parameters are available. We separately implemented
Baum–Welch learning to estimate those parameters from unlabeled reports.
It alternates between estimating hidden-state probabilities and updating
parameters from expected counts. We used multiple initializations and
separate validation observations to select a model.

These are different questions: can we track a hidden process with the right
model, and can we learn that model from limited observations? The experiments
show why we need to evaluate both.

For the integrated studies, we retained an earlier model trained on denser
synthetic logs. We do not claim that the full system successfully learns its
model online from sparse reports.”

### Slide 5 — M1 evidence and handoff, about 70 seconds

“With seventy-five percent missing reports and no added emission noise,
known-parameter filtering achieved fifty-eight-point-four percent accuracy.
The stationary-prior baseline achieved forty-six-point-two percent. The
learned filter achieved fifty-eight-point-two percent in that setting.

But the advantage did not keep increasing as observations became noisier.
At higher noise levels, learned filtering could fall below the prior.
Baum–Welch could converge without recovering the generating parameters.
Convergence of the optimization is therefore not proof that the learned
model is correct.

Coverage imposed another limit. Robots cannot estimate current conditions
accurately in segments they rarely observe. This explains why a useful local
estimate can coexist with weak map-wide accuracy.

My main finding is that filtering can use uncertain observations well, but
learning quality and sensing coverage limit the information it produces.
Soham will now explain how we use the estimate to choose which robot receives
the next task.”

## Part 2 — Soham: which robot receives the task

### Slide 6 — Actions and reward, about 85 seconds

“Thank you. Once we have an estimate of congestion, the next question is
assignment: which robot should perform the next pickup and delivery?

We fix the task to be the oldest unassigned task in the queue. Our controller
chooses among up to three nearest eligible idle robots, using obstacle-aware
distance to the pickup, or chooses to wait. Busy robots are excluded. We
mask invalid actions during both exploration and value maximization.

This is a specific task-to-robot assignment problem under a FIFO rule. We
are not learning which task to prioritize from the entire queue.

The nearest-robot baseline selects the shortest pickup distance. The
risk-aware greedy baseline combines that distance with estimated congestion
risk along the pickup path.

Our learning reward is the negative number of unfinished tasks at every
transition. This includes both queued tasks and tasks already assigned to
robots. Assignment alone must not make work disappear from the objective.

Summing these penalties measures backlog area in task-ticks. A task that
remains unfinished for many ticks contributes repeatedly, encouraging the
controller to reduce accumulated unfinished work.”

### Slide 7 — What DQN and Double DQN learn, about 85 seconds

“We compare those baselines with tabular Q-learning, DQN and Double DQN.
Their inputs describe the queue, unfinished work, robot availability and
estimated risk. Candidate-specific features include pickup distance, path
risk and how long that robot has been idle.

Q-learning estimates the return associated with each action. DQN approximates
those values with a neural network. A replay buffer stores previous
transitions so training can reuse them, while a delayed target network makes
the target less dependent on every immediate parameter update.

In ordinary DQN, the target network both selects and evaluates the highest
valued next action. Double DQN separates those operations: the online
network selects the next action and the target network evaluates it. This
addresses a source of maximization bias, but it does not guarantee better
performance on our task.

We trained each learner for one thousand episodes under three seeds on a
small warehouse. Separate validation seeds selected checkpoints. Held-out
evaluation used those checkpoints without updates, including transfer to
the larger maps. These compressed features approximate a partially observed
environment; they are not proven to be a sufficient Markov state.”

### Slide 8 — M2 evidence, about 85 seconds

“Training showed progress. Early neural policies frequently waited
even when they could assign a task. By the end of training, that behavior
had almost disappeared and validation reward approached the greedy rules.

However, improvement during training did not establish superiority. In the
held-out heavy-load evaluation, DQN and Double DQN had lower throughput and
larger backlog than both greedy baselines on all three maps.

For example, on Map One, risk-aware greedy accumulated about seven thousand
six hundred and twenty task-ticks of backlog. DQN accumulated about eight
thousand three hundred and sixty-six. The roughly seven-hundred-and-forty-six
task-tick difference is worse, because lower backlog is better.

Service time is calculated only for completed tasks. A policy can appear
faster while leaving more work unfinished. We therefore report throughput
and backlog alongside completed-task service time.

Limited training, compressed features and transfer to larger maps are
plausible reasons for the negative result. We did not isolate their separate
causal effects. DQN also lost on the small map, so transfer alone cannot
explain the result.”

### Slide 9 — The policy used in the full system, about 45 seconds

“The main integrated experiment and the demonstration use risk-aware greedy
assignment. DQN is an evaluated alternative; it is not responsible for the
headline full-system results.

Assignment uses the belief available at the start of the transition. Sensing
then updates the HMM, and routing uses the refreshed estimate. This timing
keeps the controller from using information that has not arrived yet.

My main conclusion is that a more sophisticated learner must earn its place
against a strong simple baseline. In this study, the greedy rules remained
stronger. Once a robot has a task, it still needs a compatible route through
shared aisles. Min will explain that final part.”

## Part 3 — Min: how robots move and what the full system achieves

### Slide 10 — Routing and reservations, about 75 seconds

“Thank you. Planning an independent shortest path for every robot is not
enough. Two robots might occupy the same cell at the same time or swap
positions across an edge.

Cooperative A-star plans against reservations in space and time. Later
robots avoid cells and edges already reserved. WHCA-star limits that
coordination to a window, executes a short prefix and then replans.

In the main integrated configuration, the planning window is eight steps
and the committed prefix is one step. The window is how far we coordinate;
the prefix is how long we act before reconsidering the plan. Hidden delays
can make execution differ from the plan, so we replan from observed positions.

We also implemented CBS references and windowed ECBS. CBS branches on
constraints for conflicting robots. Our windowed variant's guarantee
concerns its finite-window objective, not optimal full missions.

Execution also resolves conflicting proposed moves. Collision avoidance
does not guarantee eventual progress.”

### Slide 11 — Risk helps until the window postpones progress, about 75 seconds

“We add estimated congestion risk to movement cost with a weight called
beta. At beta equal to zero-point-three, HMM risk reduced executed routing
cost by about eight percent for four robots and six percent for eight robots
in the routing study.

Large risk weights exposed a structural failure. Imagine that every route
to the goal must cross a risky cell. The planner charges risk within its
window, but the remaining-distance estimate at the window boundary omits
future risk. It can prefer to leave the expensive crossing just beyond the
horizon, then make the same choice at the next replan.

Robots can repeatedly wait or move back and forth without finishing. Both
windowed planners showed this failure: it belongs to their objective.

For one robot, fixed risk and optimal window planning, we derived a sufficient
arrival condition: beta times the difference between maximum and minimum
risk must be less than one. Those assumptions matter. The condition does
not guarantee completion for multiple interacting robots with changing risk.”

### Slide 12 — Combined results, about 75 seconds

“The main system study combines the HMM estimate, risk-aware greedy
assignment and rolling WHCA-star. We compared no risk information, HMM
risk and an evaluation-only oracle revealing the current hidden state.

We tested two maps, two loads, three information conditions and ten held-out
seeds: one hundred and twenty episodes. Task and hidden-congestion sequences
were paired. Reports could differ because robots moved to different places.

Under heavy load, HMM risk reduced blocked-entry attempts by fourteen to
twenty-eight percent and movement delays by seven to eleven percent.
Throughput did not increase detectably; that does not prove its true effect
is exactly zero.

About thirty tasks arrived per measured window, while only around nine to
ten were completed. Reduced congestion losses did not overcome that capacity
gap within the window.

The oracle did not consistently dominate the estimate. It knows the current
state, not future congestion, and supplies that information to the same
heuristic controllers. It is not an optimal scheduler or an upper bound.”

### Slide 13 — Optional replay, about 35 seconds

*Open the prepared replay. If it came from the fallback, say “saved replay.”
Only say “the run we just executed” after actually executing the Python run.*

“This is a saved replay from the actual Python simulator. The colors show
the HMM's estimated risk. The assignment panel shows the oldest task and the
risk-aware greedy choice. Robot positions and trails show executed motion
under rolling WHCA-star.

This small scenario demonstrates how the modules connect. It does not
establish which policy is better; those comparisons come from the held-out
experiments.”

### Slide 13 — Conclusion, about 40 seconds

“Our contribution is the integrated implementation, controlled comparisons
and analysis of where the methods succeed and fail.

Filtering is limited by model learning and sensing coverage. Learned
assignment did not beat greedy. Finite-window routing can postpone necessary
progress. In the full system, fewer delays did not produce a detectable
throughput improvement.

The limitations are synthetic congestion and sensing, grid movement, small
fleets and limited seeds, without physical-robot validation.

Our conclusion is that estimation, decision objectives and system constraints
must be evaluated together. Thank you. We are happy to take questions.”

## Ten-minute delivery cut

The word-for-word version of this cut is the
[ten-minute script](presentation_10min_script.md).

Keep the same speaker order and three consecutive parts. Do not move the
demo to a fourth shared section.

- **Adithya, 0:00–3:20:** brief opening and system, one predict/correct
  explanation, the illustrative risk calculation, and one M1 result plus
  the learning/coverage limitation. Remove the Baum–Welch procedure detail.
- **Soham, 3:20–6:40:** actions and unfinished-task reward, one sentence
  distinguishing DQN from Double DQN, the held-out comparison, and the
  greedy-policy handoff. Remove network/training mechanics and the service-time
  example if needed.
- **Min, 6:40–10:00:** reservations and window versus prefix, the high-risk
  postponement mechanism, E9 findings and conclusion. Move the formal arrival
  condition to Q&A. Use a 20-second replay or the saved snapshot only if the
  full talk rehearses below 9:30; otherwise omit the optional demo.

For Q&A, Adithya answers M1/data questions first; Soham answers assignment/RL
questions first; Min answers routing/system questions first. Each person
answers questions about their own actual contribution. Everyone should be
able to explain the shared loop and the limits of the results.

## Evidence and rehearsal references

- [Paper](../paper/main.tex): M1 and E1–E3; M2 and E4–E5; M3 and E6–E8;
  E9 and the hypothesis-outcome table. All quoted results above come from
  these sections. The sixty/thirty/ten belief is an illustrative calculation.
- [Demo runbook](presentation_demo.md): actual greedy/WHCA* configuration,
  replay labeling, commands and offline fallback.
- [Presentation plan](presentation_plan.md): schedule, rehearsal rules and
  Q&A preparation.
- [Viva guide](viva/index.html): deeper explanations and practice questions.

The percentages reported for E6 routing and E9 system performance measure
different outcomes. Do not describe the E6 cost reduction as an E9 throughput
gain. Speaking ownership is not a substitute for the contribution statements
each teammate must confirm in the paper.
