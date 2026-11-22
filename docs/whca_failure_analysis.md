# Pure WHCA* Ablation and Failure Analysis

This report is generated from actual runs in `ablation_results.csv`.
Scope: full configured run — saved stress scenarios, 100 random aisle instances, all eight configurations, and windows 5, 10, 20, and 30.
Successful-run medians use only successful instances; `success_n` gives the sample size for those medians. Success intervals are 95% Wilson CIs.

## Ablation results

| Dataset | Configuration | Window | Success (95% CI) | Successful n | Median makespan | Median cost ratio |
|---|---|---:|---:|---:|---:|---:|
| aisle | all_off | 5 | 0.410 (0.319–0.508) | 41 | 29.0 | 1.0658536585365854 |
| aisle | all_off | 10 | 0.820 (0.733–0.883) | 82 | 31.0 | 1.0961981522729185 |
| aisle | all_off | 20 | 0.990 (0.946–0.998) | 99 | 30.0 | 1.1319444444444444 |
| aisle | all_off | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | default | 5 | 1.000 (0.963–1.000) | 100 | 35.0 | 1.157921255047521 |
| aisle | default | 10 | 1.000 (0.963–1.000) | 100 | 32.0 | 1.1070357012971268 |
| aisle | default | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | default | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_goal_entry_ordering | 5 | 1.000 (0.963–1.000) | 100 | 35.0 | 1.157921255047521 |
| aisle | no_goal_entry_ordering | 10 | 1.000 (0.963–1.000) | 100 | 32.0 | 1.1070357012971268 |
| aisle | no_goal_entry_ordering | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | no_goal_entry_ordering | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_idle_tail_trimming | 5 | 1.000 (0.963–1.000) | 100 | 36.0 | 1.1628314768555148 |
| aisle | no_idle_tail_trimming | 10 | 1.000 (0.963–1.000) | 100 | 32.0 | 1.1070357012971268 |
| aisle | no_idle_tail_trimming | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | no_idle_tail_trimming | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_partial_yielding | 5 | 0.980 (0.930–0.994) | 98 | 35.0 | 1.157921255047521 |
| aisle | no_partial_yielding | 10 | 1.000 (0.963–1.000) | 100 | 32.0 | 1.1070357012971268 |
| aisle | no_partial_yielding | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | no_partial_yielding | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_random_priority_orders | 5 | 0.930 (0.863–0.966) | 93 | 34.0 | 1.157170923379175 |
| aisle | no_random_priority_orders | 10 | 0.980 (0.930–0.994) | 98 | 32.0 | 1.106142531773215 |
| aisle | no_random_priority_orders | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | no_random_priority_orders | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_strict_progress | 5 | 1.000 (0.963–1.000) | 100 | 35.0 | 1.1596525354393816 |
| aisle | no_strict_progress | 10 | 1.000 (0.963–1.000) | 100 | 32.0 | 1.1070357012971268 |
| aisle | no_strict_progress | 20 | 1.000 (0.963–1.000) | 100 | 30.0 | 1.1326388888888888 |
| aisle | no_strict_progress | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| aisle | no_window_escalation | 5 | 0.440 (0.347–0.538) | 44 | 29.5 | 1.0660091406379504 |
| aisle | no_window_escalation | 10 | 0.820 (0.733–0.883) | 82 | 31.0 | 1.0954957353200399 |
| aisle | no_window_escalation | 20 | 0.990 (0.946–0.998) | 99 | 30.0 | 1.1319444444444444 |
| aisle | no_window_escalation | 30 | 1.000 (0.963–1.000) | 100 | 29.0 | 1.1612337528368062 |
| handmade | all_off | 5 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | all_off | 10 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | all_off | 20 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | all_off | 30 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | default | 5 | 1.000 (0.342–1.000) | 2 | 7.0 | 2.083333333333333 |
| handmade | default | 10 | 1.000 (0.342–1.000) | 2 | 7.0 | 2.083333333333333 |
| handmade | default | 20 | 1.000 (0.342–1.000) | 2 | 7.0 | 2.083333333333333 |
| handmade | default | 30 | 1.000 (0.342–1.000) | 2 | 7.0 | 2.083333333333333 |
| handmade | no_goal_entry_ordering | 5 | 1.000 (0.342–1.000) | 2 | 6.0 | 1.9166666666666667 |
| handmade | no_goal_entry_ordering | 10 | 1.000 (0.342–1.000) | 2 | 6.0 | 1.9166666666666667 |
| handmade | no_goal_entry_ordering | 20 | 1.000 (0.342–1.000) | 2 | 6.0 | 1.9166666666666667 |
| handmade | no_goal_entry_ordering | 30 | 1.000 (0.342–1.000) | 2 | 6.0 | 1.9166666666666667 |
| handmade | no_idle_tail_trimming | 5 | 1.000 (0.342–1.000) | 2 | 8.5 | 2.583333333333333 |
| handmade | no_idle_tail_trimming | 10 | 1.000 (0.342–1.000) | 2 | 12.5 | 3.6666666666666665 |
| handmade | no_idle_tail_trimming | 20 | 1.000 (0.342–1.000) | 2 | 22.5 | 6.166666666666667 |
| handmade | no_idle_tail_trimming | 30 | 1.000 (0.342–1.000) | 2 | 32.5 | 8.666666666666668 |
| handmade | no_partial_yielding | 5 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_partial_yielding | 10 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_partial_yielding | 20 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_partial_yielding | 30 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_random_priority_orders | 5 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_random_priority_orders | 10 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_random_priority_orders | 20 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_random_priority_orders | 30 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_strict_progress | 5 | 1.000 (0.342–1.000) | 2 | 22.0 | 7.083333333333333 |
| handmade | no_strict_progress | 10 | 1.000 (0.342–1.000) | 2 | 37.0 | 12.083333333333334 |
| handmade | no_strict_progress | 20 | 1.000 (0.342–1.000) | 2 | 67.0 | 22.083333333333332 |
| handmade | no_strict_progress | 30 | 1.000 (0.342–1.000) | 2 | 97.0 | 32.08333333333333 |
| handmade | no_window_escalation | 5 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_window_escalation | 10 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_window_escalation | 20 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| handmade | no_window_escalation | 30 | 0.500 (0.095–0.905) | 1 | 4.0 | 1.5 |
| stress | all_off | 5 | 0.733 (0.556–0.858) | 22 | 14.0 | 1.1053563183007542 |
| stress | all_off | 10 | 0.867 (0.703–0.947) | 26 | 14.0 | 1.1118055555555557 |
| stress | all_off | 20 | 0.867 (0.703–0.947) | 26 | 13.0 | 1.1264586504312533 |
| stress | all_off | 30 | 0.867 (0.703–0.947) | 26 | 13.0 | 1.1264586504312533 |
| stress | default | 5 | 1.000 (0.886–1.000) | 30 | 15.0 | 1.1183448665442735 |
| stress | default | 10 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1232876712328768 |
| stress | default | 20 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | default | 30 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_goal_entry_ordering | 5 | 0.967 (0.833–0.994) | 29 | 15.0 | 1.1134020618556701 |
| stress | no_goal_entry_ordering | 10 | 0.967 (0.833–0.994) | 29 | 14.0 | 1.1136363636363635 |
| stress | no_goal_entry_ordering | 20 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_goal_entry_ordering | 30 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_idle_tail_trimming | 5 | 1.000 (0.886–1.000) | 30 | 15.0 | 1.1183448665442735 |
| stress | no_idle_tail_trimming | 10 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1232876712328768 |
| stress | no_idle_tail_trimming | 20 | 1.000 (0.886–1.000) | 30 | 14.5 | 1.1583437369954224 |
| stress | no_idle_tail_trimming | 30 | 1.000 (0.886–1.000) | 30 | 14.5 | 1.1583437369954224 |
| stress | no_partial_yielding | 5 | 1.000 (0.886–1.000) | 30 | 15.0 | 1.1183448665442735 |
| stress | no_partial_yielding | 10 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1232876712328768 |
| stress | no_partial_yielding | 20 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_partial_yielding | 30 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_random_priority_orders | 5 | 0.933 (0.787–0.982) | 28 | 15.0 | 1.1131526438310608 |
| stress | no_random_priority_orders | 10 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1232876712328768 |
| stress | no_random_priority_orders | 20 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_random_priority_orders | 30 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_strict_progress | 5 | 1.000 (0.886–1.000) | 30 | 15.0 | 1.1183448665442735 |
| stress | no_strict_progress | 10 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1232876712328768 |
| stress | no_strict_progress | 20 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_strict_progress | 30 | 1.000 (0.886–1.000) | 30 | 14.0 | 1.1442495126705654 |
| stress | no_window_escalation | 5 | 0.900 (0.744–0.965) | 27 | 15.0 | 1.1129032258064515 |
| stress | no_window_escalation | 10 | 0.967 (0.833–0.994) | 29 | 14.0 | 1.1232876712328768 |
| stress | no_window_escalation | 20 | 0.967 (0.833–0.994) | 29 | 14.0 | 1.1403508771929824 |
| stress | no_window_escalation | 30 | 0.967 (0.833–0.994) | 29 | 14.0 | 1.1403508771929824 |

## Failure-mode examples

### no-progress watchdog

![Failure configuration](../results/whca_ablation_full/failure_stress_007_no_goal_entry_ordering.png)

The planner committed windows without improving total true distance until the progress watchdog stopped the run. Inspect the parked robots and remaining route to identify whether yielding or a different priority order could unlock progress.

### exhausted escalation ladder

![Failure configuration](../results/whca_ablation_full/failure_stress_027_no_random_priority_orders.png)

The planner could not construct a valid window even after trying the configured escalation levels. This indicates a local ordering, reservation, or geometry bottleneck, not a proof of global infeasibility.

### (a) Goal-entry dependency / stress_007

![Failure configuration](../results/whca_ablation_full/failure_stress_007_no_goal_entry_ordering.png)

With goal-entry ordering disabled, stress_007 reproduces the dead-end dependency: R2's goal (0, 11) is only reachable through R10's goal (1, 11). R10 parking first seals the route, so the ordering mechanism makes R2 finish before R10 parks.

### (b) Robot boxed in by parked robots

![Failure configuration](../results/whca_ablation_full/failure_handmade_boxed_no_partial_yielding.png)

This hand-made case tests whether yielding every parked robot at once is worse than selecting a subset. The figure marks parked robots, the uncompleted robot, and goals.

### (c) Two robots trading places

Not reproduced by the completed run. No figure or causal claim is provided because the requested failure was not observed.

