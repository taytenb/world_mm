# Implementation iterations

## Physical baseline — December 1, 2026

Replaced the default viewer command with a live view rendered directly by MuJoCo. Added the
Menagerie Panda model, table, movable block, goal marker and attached pusher.
Rust selects Cartesian waypoints; a Python damped-Jacobian controller drives
joint actuators. Physics integrates at 2 ms, control at 20 ms, with bias-force
compensation on robot joints only. Block motion is never scripted during a run.

This is a hand-written physical baseline, separate from the symbolic learner.
It establishes the plant/controller/logging interfaces needed before fitting
continuous learned dynamics. Claiming learned physical understanding would be
premature. No Isaac, cloud compute, Tinker, or Prime is required.

Default 16-second test: 16.2 cm block displacement, 2.0 cm target error, positive
robot contact forces. Tool-contact-disabled ablation: under 1 micrometre motion,
zero robot contacts, unsuccessful task. Alternate target and reset integration
tests pass. Thirteen Rust tests and four physics integration tests pass.
The scene was offscreen-rendered and visually inspected. Native GLFW viewing
crashed in macOS display code even with an empty scene, under both MuJoCo 4.1.0
and a separate 3.3.7 diagnostic install. The tested default therefore streams
MuJoCo-rendered frames from a local server with minimal controls. Live HTTP
checks verified HTML, rendered PNGs, camera commands, pause, step, and reset.
The old Three.js geometry and animation are not used in this viewer.

## Visualization — October 7, 2026

Added `sh scripts/visualize.sh`: run the tests and limited-experience experiment,
validate all task playback traces, then open a self-contained Plotly dashboard.
Rust now records per-action imagined and executed states plus remembered/inferred
transition provenance. The dashboard supports filtering and animated playback.
No inference algorithm changed. Eight tests still pass. Browser rendering could
not be manually inspected because no browser surface was available to the UI tool.

## Research motivation

Build reusable understanding that supports solving new tasks with little extra
experience. Keep memory, representation, learning, goals, and planning separable
so we can test different mechanisms inspired by cognition. Human-mind modeling
is a long-term motivation, not a claim made by this baseline.

## Iteration 1 — October 6, 2026: learned action composition

Implemented in Rust, with no external crates:

- A three-variable environment: latch released, panel open, object acquired.
- Collection of isolated one-action transitions with explicit resets.
- A rule learner that infers conditional effects from those transitions.
- A replaceable `WorldModel` interface, independent of goals.
- A breadth-first planner that searches predictions from that model.
- Evaluation by executing chosen actions in the actual environment.
- Training/evaluation CSVs and a human-readable result report.

The learning assumption is explicit: actions can conditionally set Boolean bits.
The learner chooses the simplest condition consistent with observations. This
is a symbolic learned predictor, not a neural model. A small structured model
provides a transparent baseline against which future neural approaches can be
measured. It does not constrain the long-term model representation.

The planner receives numbered actions and observed bits; names are explanatory.
It has no access to simulator rules. Its goal is a predicate supplied directly,
not intent extracted from a video or demonstration.

### Verified results

Four tests passed: prediction fit and inferred conditions; composing a three-step
solution; inability to secretly use simulator rules with a no-change predictor;
and handling missing, contradictory, or unsupported transition data.

Run: 24 training transitions, 37/37 nontrivial task pairs solved, 16 requiring
multiple actions. Any single action could solve only 21/37; this is a diagnostic
comparison, not a trained policy baseline. The benchmark is exhaustively evaluated
and deterministic, so these counts do not establish statistical generalization.

### What is and is not held out

All eight abstract states and all three actions appear in one-step training.
Only full solution sequences are absent. This tests composition of known
transitions, not unseen states, objects, layouts, or physical properties. Some
reset states are abstractly valid but not reachable from the all-false start;
they intentionally make conditions observable in this first tiny benchmark.

The result is intentionally easy. It verifies separation between learned
predictions, goal specification, planning, and executed outcomes. It is not
evidence of sample-efficient robotics or human-like understanding.

### Toolchain

Rust was absent. A minimal toolchain was installed under `.toolchain`, without
changing shell startup files. Use `sh scripts/cargo-local.sh ...` from this project
root. Build outputs and toolchain files are ignored by Git. No cloud compute,
Tinker, Prime, Atlas, Isaac, or model-training API is used by this iteration.

## Iteration 2 — implemented October 6, 2026: incomplete experience and transfer

Implemented `rust/transfer.rs` and the `limited-experience` binary. Six worlds
permute action dependencies, including reversed chains. Each receives 32 fixed
random exploration seeds at budgets of 6, 12, 24, and 48 executed interactions.
The budgets use nested trace prefixes. Models train separately per world/seed;
this does not measure transfer of weights between worlds.

Training starts at 000 and visits only that world's four dependency-prefix states.
Evaluation uses the other four states, supplied as external rearrangements.
Those combinations are unreachable from the training start; they are never
present in its trace. Positive goal predicates are supplied directly. Evaluation
uses frozen models and at most three actions, with no online learning.

Compare exact transition lookup, the simplest compatible learned rule, and a
version space enumerating all conditional-bit-setting rules compatible with data.
The version-space predictor returns unknown when candidates disagree. The
simulator is not consulted by prediction or search. CSVs preserve every training
interaction, held-out predicted transition, and evaluation outcome; plan edges
are marked remembered versus inferred by matching the training observations.

Eight tests pass, including training/test separation, missing-data uncertainty,
full-data agreement, and different plans for different dependencies.

| Exploration interactions | Simplest-rule task success |
|---:|---:|
| 6 | 2166/3840 (56.4%) |
| 12 | 3076/3840 (80.1%) |
| 24 | 3636/3840 (94.7%) |
| 48 | 3808/3840 (99.2%) |

Exact memory solves zero held-out tasks by design: it cannot predict an edge from
an unseen starting state. This is a deliberately limited retrieval baseline,
not evidence that richer memory systems cannot generalize. Consensus also solves
zero: its agreed predictions on these states are no-ops, not goal-progressing
actions. It makes no incorrect predictions in this run. The simplest model can
act on guesses but makes 66 incorrect held-out predictions at the six-interaction
budget, falling to one at 48. This exposes the exploration/assumption tradeoff.

The model class supplies useful structure: conditional effects on explicit bits.
Results do not establish visual, object, or real-world generalization. Random
training can incidentally complete chains, so this iteration no longer claims
all complete sequences are absent. What is strictly absent is the evaluation
starting combinations. Reset costs are not included in interaction budgets.

## Iteration 3 — implemented October 8, 2026: resolve uncertainty through interaction

Added `rust/active.rs` and `active-learning`. The controller uses consensus
planning when available; otherwise it chooses fixed-cycle, random, or maximum
outcome-disagreement probes. Each observed action filters incompatible rules.
All actions share one budget, and learning comes only from actual outcomes.
Candidate counts never grow; observing the same transition twice adds no evidence.

The benchmark covers six dependency worlds, eight fixed exploration seeds, four
held-out source starts, prior budgets 6/12/24, and task budgets 3/6. Each source
episode has fresh model state. Secondary tests use a different initial state and
goal, freeze pre/post models, and separately measure nearest-state retrieval.
Transfer test outcomes are never fed into the model.

At six prior interactions and three task actions: disagreement probing succeeds
178/192, fixed cycle 168/192, random 95/192. With six task actions, disagreement
and fixed cycle both reach 192/192; random reaches 137/192. This comparison is a
tiny structured benchmark, not evidence of general robotics superiority.

After disagreement probing with a three-action budget, conservative planning
solves 403/2304 secondary tasks versus zero beforehand. Excluding secondary
starts ever visited in the training/source evidence leaves 229/2088 successes.
That separates some inferred transfer from recalling intermediate source states.
The novelty-subset denominator depends on visited states and is a diagnostic,
not a directly matched strategy comparison. Full per-task outcomes are recorded.

The live arm now uses the same online agent. Its minimal toolbar adds strategy
and action-budget controls; status shows probes and remaining hypotheses. The
arm remains kinematic with symbolic effects; motion/contact learning is absent.

Validation: 12 Rust tests pass. A live protocol smoke test checks pause, bounded
execution, online candidate reduction, and goal completion. All 8263 recorded
online transitions were audited for nonincreasing candidate counts and correct
agreed predictions. JS/Python syntax checks pass. UI rendering remains unverified
because browser tools are unavailable.

## Next: replace the symbolic arm effects with a physical task

Keep the cognitive research interfaces, but implement a small continuous contact
environment and check whether the same learning/planning distinction survives.
Do not interpret the current moving arm as learning motor control. Before adding
large models, establish a measured dynamics baseline and explicit observation,
action, timestep, and goal contracts for physical simulation.

### Original iteration-3 goals for context

Let the frozen consensus planner request a bounded additional interaction when
it cannot plan. Compare fixed, random, and disagreement-selected actions; charge
each observation against a shared task interaction budget. Record pre/post
knowledge separately and distinguish executing a useful action from learning a
transition that transfers to another goal. Avoid treating repeated no-ops as
learning progress. Add a stronger memory baseline with feature-based retrieval.

### Original iteration-2 goals for context

Replace exhaustive reset coverage with a fixed budget of reachable interactions.
Log uncertainty and avoid treating unknown transitions as known no-ops. Compare
random exploration, stored transition retrieval, and learned rule-based planning.
Hold out state combinations or task structures, document which underlying
interactions remain available, and prevent held-out solutions from entering data.
Add a reversed or misleading dependency so prior assumptions can actually fail.

Report task success versus exploration interactions and model assumptions. The
evaluation must distinguish solving from memory, predicting new combinations,
and acquiring new knowledge during the task. Keep evaluation seeds fixed.

## Later iterations

1. Add episodic memory behind a separate interface and test retrieval benefits.
2. Compare structured predictions with a small Burn neural model under matched data.
3. Move the task into continuous robot control in Isaac using a Python adapter.
4. Replace explicit state observations with learned visual representations.
5. Test goal inference from demonstrations separately from physical prediction.
6. Evaluate a Prime OR Tinker agent for subgoal/probe selection only after a
   non-agent baseline establishes that the additional component is useful.

Each iteration should produce a runnable experiment, tests of critical boundaries,
raw traces, a report, and a statement of what the results do not establish.
