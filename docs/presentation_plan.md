# Presentation and rehearsal plan

**Updated:** December 2, 2026. **Observe:** Thursday, December 3.
**Our presentation:** Monday, December 7.

The professor's announced format is **10 minutes presenting + 10 minutes
of Q&A**; a demo is encouraged but optional. Prepare the detailed 15-minute
version below for learning and rehearsal. Deliver the 10-minute cut unless
the professor confirms extra presentation time. Q&A is separate.

## Materials and central message

- **Saved Spaces deck:** *Warehouse Robots — Adithya, Soham and Min*, 13 slides.
- [Viva guide](viva/index.html): explanations, worked examples, questions and source links.
- [Paper](../paper/main.tex): authoritative results; [build instructions](../paper/README.md).
- [Poster](../poster/README.md): existing 12-slide poster and speaker notes.
- [Demo runbook](presentation_demo.md): exact command, scenario, expected output and fallback.
- [Three-person script](presentation_team_script.md): word-for-word talk in
  three consecutive parts, with slide cues, handoffs and a ten-minute cut.
- [Ten-minute script](presentation_10min_script.md): word-for-word version of
  that cut for the announced slot, with per-slide target times and checkpoints.
- [Adithya's podium card](presentation_adithya_card.pdf): two-sided Letter
  sheet with slide cues, a board example and M1 Q&A
  ([HTML source](presentation_adithya_card.html)).

The oral presentation is organized as **Adithya → Soham → Min (Minseong)**.
Adithya owns the opening and estimation, Soham owns assignment, and Min owns
routing, the integrated results and the conclusion. The poster is source
material; its saved HTML is not a standalone oral presentation.

**Opening:** “We study warehouse robots that must estimate hidden congestion,
assign pickup-and-delivery tasks, and share narrow aisles. We combine HMM
inference, reinforcement-learning assignment, and multi-agent search, then
compare them with simple baselines on held-out simulated workloads.”

**Takeaway:** Known-parameter filtering works well, but learning from noisy
reports is difficult. Learned assignment did not beat greedy. Small risk
weights improved routing and reduced blocked entries and delays in the full
system, without a detectable throughput increase. None of the four proposal
hypotheses held as stated. These are measured findings, not unfinished coding.

## Detailed 15-minute rehearsal: five minutes per person

Keep **three consecutive five-minute parts**. Use 13 slides total: one cover
and four content slides per module. Adithya presents slides 1–5, Soham 6–9,
and Min 10–13. The optional replay fits inside Min's final part; there is no
separate shared section at the end. The word-for-word
[team script](presentation_team_script.md) follows this order.

| Time | Speaker | What to show and explain |
|---|---|---|
| 0:00–1:30 | Adithya | Slides 1–2: opening, problem and three-module loop. Benchmark geometry comes from MovingAI; congestion, reports and tasks are synthetic. |
| 1:30–3:50 | Adithya | Slides 3–4: hidden FREE/CONGESTED/BLOCKED states; predict/correct and missing reports; risk = probability not free. Distinguish filtering from Baum–Welch learning and use an illustrative belief calculation. |
| 3:50–5:00 | Adithya | Slide 5: E1 evidence and E2/E3 limitations. Convergence does not prove model recovery; sparse sensing limits information. Handoff to Soham. |
| 5:00–7:50 | Soham | Slides 6–7: oldest task, eligible idle robots or wait, valid-action masking, unfinished-task reward; replay, target network and Double DQN. |
| 7:50–10:00 | Soham | Slides 8–9: E4/E5 findings, backlog versus completed-task service time, actual greedy policy used in E9/demo, and assignment/sensing timing. Handoff to Min. |
| 10:00–12:30 | Min | Slides 10–11: reservations and window versus prefix, small-risk benefit, high-risk postponement mechanism and conditional single-robot arrival bound. |
| 12:30–13:45 | Min | Slide 12: E9 blocked entries fall 14–28% and delays 7–11%, without a detectable throughput increase. Explain overload, uncertainty and oracle limitations. |
| 13:45–14:20 | Min | Slide 13, optional saved replay: point to risk estimate, actual greedy assignment and executed WHCA* motion. Label it as a replay. The held-out studies establish comparisons. |
| 14:20–15:00 | Min | Slide 13: shared contribution, limitations and conclusion; invite questions. |

Handoffs: Adithya: “Soham will now explain how we use the estimate to choose
which robot receives the next task.” Soham: “Once a robot has a task, it still
needs a compatible route through shared aisles. Min will explain that final
part.” Min closes the whole presentation.

## Ten-minute delivery: use this for the announced slot

| Time | Speaker | Keep | Cut or move to Q&A |
|---|---|---|---|
| 0:00–3:20 | Adithya | Brief opening and system, one HMM update diagram, risk calculation, E1 result and sparse/noisy-learning limitation. | Full matrix arithmetic, EM derivation, separate E2/E3 plots. |
| 3:20–6:40 | Soham | Action/reward definition, DQN versus Double DQN intuition, E5 evidence and actual greedy-policy handoff. | Network hyperparameters, replay details, per-map tables and lengthy service-time example. |
| 6:40–10:00 | Min | Reservations/windows, high-risk failure, E9 result, conclusion and optional 20-second replay. | Arrival-bound proof, full E8 table, setup/training and demo if timing does not fit. |

Rehearse to about **9:30**, leaving 30 seconds for handoffs or display delay.
If the demo cannot fit reliably, use one saved output image during the
system explanation and finish within ten minutes; the demo is optional.
Do not borrow Q&A time without the professor's agreement.

## Demo rehearsal rules

1. Follow the [runbook](presentation_demo.md) on the actual presentation laptop.
   Open the terminal, relevant visuals and offline fallback before speaking.
2. Use one verified seed/configuration and saved models; do not train live.
   Assign one keyboard operator so speaker handoffs do not require laptop swaps.
3. Min narrates the three visible stages in order during the talk. For a
   separate practice session or Q&A, each module owner can explain their stage.
   Narrate only what the selected demo actually exposes. A separate belief
   example may explain M1, but label it as illustrative rather than a live trace.
4. Practise the 35-second and 20-second presentation cuts, plus a longer
   explanation for Q&A. If execution stalls or a
   display fails, switch immediately to the saved run and identify it as replay.
5. Demo counts describe that scenario only. Quote E9 percentages from the
   paper, not from a short live run or a favorable selected seed.

## Ten-minute Q&A preparation

The examiner controls the questions. For a mock session, use roughly two
minutes for each module, three for integration/results and one for ownership
and limitations. The named owner answers first; teammates add only useful
details. Everyone should answer the opening, data and E9 questions.

| Likely question | First responder | Short truthful answer points |
|---|---|---|
| 1. What is real data here? | Adithya | Two MovingAI warehouse layouts/scenario starts; synthetic Markov congestion, noisy reports and task arrivals. No physical-robot or real-sensor validation. |
| 2. What happens when an HMM report is missing? | Adithya | Predict the belief with A; skip the observation likelihood update. Risk is the resulting probability that the cell's segment is not free. |
| 3. Why can Baum–Welch converge but still fail? | Adithya | Likelihood convergence is not true-parameter recovery. Noise, weak information and local optima matter; the known-parameter baseline separates filtering quality from learning quality. |
| 4. What exactly does the assignment agent choose and optimize? | Soham | Assign the oldest task to a valid candidate idle robot, or wait. Reward penalizes unfinished tasks; candidate masking excludes invalid actions. |
| 5. What does Double DQN change? | Soham | The online network selects the next action; the target network evaluates it. It addresses maximization bias, but does not guarantee improvement here. |
| 6. Why did DQN lose to greedy? | Soham | Held-out backlog and throughput show the loss. Limited state, training budget and transfer are plausible causes, not isolated causal findings. Shorter completed-task service time can hide unfinished work. |
| 7. How are collisions avoided, and does every mission finish? | Minseong | Reservations/conflict resolution prevent conflicting committed moves; tests and measured runs check collisions. Safety does not imply completion: caps, stalls and cycles are retained. |
| 8. Why do large risk weights cause cycling? | Minseong | A finite window can defer a risky crossing because its terminal distance omits future risk. The arrival bound applies to one robot with fixed risk, not every live multi-robot mission. |
| 9. Why fewer delays but no throughput gain; why not a perfect oracle? | Minseong, then all | Heavy load exceeds service capacity; saved robot-ticks need not become completed tasks in a fixed window. The oracle sees current state, not the future, and is not an optimal scheduler or upper bound. |
| 10. What did each person do, and how was AI used? | Each person | State actual work and understanding honestly; distinguish proposal ownership from verified contributions. Describe assistance accurately and explain the implemented algorithm, evidence and limitations yourself. |

## Work before Monday

- **December 1–2:** learn the shared loop and own module; review the saved
  oral deck and export an offline copy; verify the demo and fallback; confirm
  actual contribution statements.
- **Thursday, December 3:** observe timing, expected technical depth, demo
  handling, projector setup and professor questions. Record adjustments for
  the team; keep the announced ten-minute limit unless explicitly changed.
- **December 4–6:** one detailed 15-minute rehearsal for understanding; then
  at least two timed ten-minute runs with handoffs and ten-minute mock Q&A.
  Repeat the demo once with the normal display and once using the fallback.
- **Monday, December 7:** bring offline slides/PDF, demo output and source
  checkout; test display and audio if used before the session. Open the
  chosen deck and runbook, and keep a visible timer.

Final paper release and submission remain separate from this presentation:
confirm contribution statements, finalize the PDF, include the current
materials in the release, and submit by **December 15, 2026, midnight**.
