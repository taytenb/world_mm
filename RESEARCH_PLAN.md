# Adaptive robot world models: implementation and research plan

> Direction updated October 6, 2026: the primary goal is solving new tasks by
> composing reusable learned knowledge with little additional experience.
> Unfamiliar physics is an evaluation dimension, not the central question.
> The earlier adaptation roadmap below is historical context. Follow
> `ITERATIONS.md` for the current implementation order and research framing.

Prepared October 4, 2026. Research and proposed design; no cloud instances,
paid training, Atlas access requests, or simulator installations were initiated.

## Objective

Build a robot controller that pursues a demonstrated goal, learns unfamiliar
physical properties from brief interactions, and recovers from disturbances.
First test tabletop pushing, then extend to an obstacle or articulated object.

Primary hypothesis: conditioning a learned dynamics model on recent interaction
history improves held-out task success under unfamiliar physics at a fixed
interaction budget. Secondary hypothesis: choosing informative probes improves
success compared with random or fixed probes. Neither is an established result.

## Technology decisions

| Component | Proposed role | Decision |
|---|---|---|
| Rust | Planner, episode orchestration, data validation, local simulator, eventual hardware interface | Core |
| Burn | Small state/history-conditioned dynamics network | Start with a CPU experiment; validate the selected GPU backend before scaling |
| Python | Isaac integration and supported training SDK adapters | Keep a small interoperability layer |
| Isaac Sim + Isaac Lab | Robot physics, sensors, randomized tasks, robotics RL baseline | Add after the local benchmark; run remotely on compatible hardware |
| Prime GPU cloud | Compute for arbitrary training jobs and, if a compatible instance is available, simulation | Infrastructure option; instance compatibility must be checked |
| Prime hosted training / prime-rl + Verifiers | RL for a token-producing probe/subgoal selection agent | Optional later experiment |
| Tinker | Alternative hosted training backend for the same high-level agent | Choose one hosted trainer initially |
| World Labs Atlas | Potential scene reconstruction, sensor synthesis, real-to-sim support | Optional; access and actual interfaces unresolved |
| DINO-WM | Reference implementation and visual goal-planning baseline | Retain outside our implementation |

Rust will not remove Isaac's Python integration or the need for efficient tensor
batching. Avoid sending every imagined timestep over a network. Keep model
inference and candidate rollouts together; batch requests across candidates.

## Atlas identity and access

The user's Atlas reference remains unconfirmed. Two relevant projects exist:

1. **World Labs Atlas**, announced September 1, 2026, demonstrates reconstruction,
   camera-controlled generation, and robotics real-to-sim workflows. The official
   announcement places it in early access with select partners. We have not
   verified an available action-conditioned robot planning interface, self-hosted
   weights, a custom training endpoint, latency, or pricing. Do not depend on it
   for the core experiment. [Announcement](https://www.worldlabs.ai/blog/atlas)
2. **ATLAS: Aligned Transport of Latent Structure**, submitted September 28 and
   revised September 30, 2026, is a research training objective for preserving
   relationships in planning representations. It reports results using LeWM;
   it is a potential representation-learning ablation, not a hosted simulator.
   Code is linked from the paper but has not been audited or run here.
   [Paper](https://arxiv.org/abs/2609.36333)

World Labs' public World API documentation concerns Marble. Treat Marble and
Atlas as distinct capabilities; do not infer that public Marble access includes
Atlas's demonstrated dynamics. [World API](https://docs.worldlabs.ai/api)

For World Labs Atlas, evaluate access independently. If available, first test
scene scale, geometry export, camera conventions, collision geometry, editable
physical parameters, executable action inputs, and matching real/sim interactions.
Generated appearance alone cannot determine mass, friction, actuator dynamics,
or contact behavior. Start with manually authored task objects and randomized
backgrounds. Introduce generated scenes only after measuring baseline behavior.

## Separate three learning loops

1. **World-model learning:** supervised prediction of future states/features
   from observations and executed actions. This does not require RL initially.
2. **Continuous control:** MPC through the learned model, compared against a
   simulator-trained robotics policy such as PPO using an Isaac Lab integration.
3. **High-level agent RL:** train a language/VLM agent to choose bounded probes
   or subgoals; grade actual outcomes returned by the simulator.

Prime's Verifiers and hosted training are built around model responses, tools,
and outcome grading. A robot simulator can sit behind a tool/harness, but that
bridge is custom work, not a verified drop-in integration. Use Prime cloud to
run arbitrary robotics training separately from its hosted LLM training product.
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers)
[Hosted environment model](https://docs.primeintellect.ai/hosted-training/environment-model)
[Isaac Lab RL integrations](https://isaac-sim.github.io/IsaacLab/v2.3.1/source/overview/reinforcement-learning/rl_existing_scripts.html)

## Runtime architecture

```text
Optional reconstructed/generated assets -> validated Isaac task scene
Isaac Python worker -> observations and episode transitions
Rust controller -> bounded actions -> Isaac worker
Rust controller -> batched learned-model rollouts -> CEM/MPC decision
Recent observation/action history -> context encoder -> dynamics conditioning
Optional Tinker/Prime agent -> probe or subgoal -> Rust controller
Episode traces -> datasets, rewards, evaluation reports
```

The simulator is the source of executed outcomes in simulation. The learned
model is an approximate predictor used for planning. Success is graded from
executed outcomes, not from optimistic imagined futures.

Local Mac: development, local benchmark, analysis, replay, Rust compilation.
Remote NVIDIA machine: Isaac simulation/rendering and larger training jobs.
Choose an Isaac-compatible RTX/RT-core GPU; latest requirements list a 16GB
RTX 4080 minimum and explicitly exclude A100/H100 GPUs without RT cores.
Those are minimum simulator requirements, not a guarantee that simulation and
model training fit together. Validate a pinned Sim/Lab combination and run the
compatibility checker before committing to long jobs.
[Isaac requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
[Prime instance availability](https://docs.primeintellect.ai/cli-reference/check-gpu-availability)

## Contracts and data

Use SI units and an explicitly documented coordinate frame. Begin with a simple
local process interface; add batched binary transport only if profiling justifies it.

- `reset(seed, task_id, variation_id) -> observation`
- `step(action, control_steps) -> observation, terminated, truncated, info`
- `predict(history, candidate_action_sequences) -> predicted_states, optional_uncertainty`
- `select_probe(observation_summary, allowed_probes) -> probe_id`

Observation: timestamp, robot state, object pose estimate, recent actions,
optional RGB/depth and calibration. Action: bounded end-effector displacement
initially, with explicit duration; robot-specific control is an adapter concern.
Keep simulator privileged truth in an evaluation-only field, not the deployed
agent's input. State-observed experiments may use it but must be labelled as such.

Record episode ID, seed, physical variation, software versions, executed actions,
observations, predicted rollouts, goals, success, failures, timings, and costs.
Split by whole episodes, physical parameter sets, object identities, and layouts.
Fit normalization on training data only. Keep task goals separate from hidden
physics so goals do not accidentally disclose the properties being inferred.

## Milestones and acceptance gates

The order is binding for the design; the durations are estimates for focused
part-time work, contingent on Rust familiarity and remote compute access.

| Phase | Estimate | Deliverable | Gate before expansion |
|---|---|---|---|
| 0. Specify benchmark | 2–3 sessions | Task definition, success criteria, baseline fixtures | Reproducible seeds, explicit observations/actions and budgets |
| 1. Rust state experiment | 1–2 weeks | Local dynamics learning and CEM/MPC, matching Python reference | Test identical transitions/predictions within tolerance; report behavioral differences |
| 2. Learn from history | 2–3 weeks | Context-conditioned network; unknown friction/mass; fixed and random probes | Better held-out success at matched interactions across multiple training seeds |
| 3. Isaac integration | 1–2 weeks after compute exists | Arm, table, simple object, camera, resets, trace recording | Reset/step/render smoke tests; verify action frames, contact, replay, and throughput |
| 4. Robot benchmark | 2–4 weeks | Learned-model planner and conventional controller/PPO baseline | Evaluate task outcomes under held-out physics and disturbances |
| 5. Visual dynamics | 3–6 weeks | Frozen visual encoder plus action-conditioned feature predictor | Goal loss tracks actual outcomes; control works with observed features rather than privileged state |
| 6. Agent RL | 2–4 weeks, optional | Prime OR Tinker probe selector; simulator-grounded rewards | Beats simple probing rules at matched attempts, latency, and cost |
| 7. Scene generation | Access-dependent, optional | Atlas/Marble asset integration with validation | Improves held-out robustness without changing physics or test contamination |
| 8. Hardware | Several weeks, contingent | Bounded tabletop pushing and disturbance recovery | Repeatable calibration, real-data prediction tests, conservative action limits, held-out trials |

Phase 2 is already a useful standalone research result. Stop to analyze failures
when a gate fails; adding a provider does not resolve an unvalidated core model.
The full sequence is a months-long project, not a weekend setup.

## Experiments

Initial task: push an unfamiliar rigid object to a goal region. Vary friction,
mass, initial pose, and disturbances separately before combining them. Later
introduce obstacles, multiple subgoals, then contact-rich articulated tasks.

Compare: simple feedback controller; fixed-model MPC; history-conditioned MPC;
adaptation with fixed probe; adaptation with random probe; adaptation with
uncertainty-selected probe; and optionally an RL-selected probe. Robotics PPO is
a separate strong baseline. An oracle-physics planner is a diagnostic upper
reference and must never be described as using deployable observations.

Evaluate matched interaction/attempt budgets and disclose planning compute.
Report success with uncertainty intervals, goal error, settling velocity,
recovery rate/time, prediction error at several horizons, inference latency,
interaction count, training data volume, GPU hours, and API cost. Use at least
three training seeds and a predeclared held-out episode set; begin with 100 test
episodes per major condition and adjust based on interval width and cost.

Add a probe/no-probe ablation that accounts for the probe's action cost. Do not
reward prediction-error reduction alone: it may encourage unhelpful probes.
For an agent, combine actual task success with penalties for interactions,
invalid actions, and time; log each component to detect reward exploitation.

For visual goals, test camera changes and distractors separately. Final-image
matching is insufficient for tasks with required intermediate steps; introduce
explicit subgoals or constraints before claiming demonstration intent learning.

## Cost and operational plan

No hourly rates are assumed: check current compatible instance availability.
Budget = simulation hours × rate + training hours × rate + hosted token costs
+ storage/export costs. Run a short throughput/VRAM pilot and extrapolate before
large collection. Save data/checkpoints before terminating instances; shutting
down compute does not necessarily stop storage billing.

Begin without paid APIs. Separate rendering/data collection from model training
if memory is tight. Start at low image resolution, few cameras and environments;
scale from measured utilization. Choose Prime or Tinker for one agent experiment
instead of maintaining two training backends immediately.

## Immediate implementation sequence

1. Define a benchmark config and episode schema for the existing Python example.
2. Export deterministic transition fixtures and baseline results.
3. Create Rust crates for simulation, model interface, planning, and evaluation.
4. Reproduce the linear learned model and planner on CPU before adopting Burn.
5. Add a small Burn network and controlled nonlinear physics.
6. Compare history conditioning and a short fixed probe.
7. Run an Isaac cloud compatibility/throughput pilot when hardware and budget
   are established; keep it independent of Atlas access.

## Current status and unresolved choices

Existing local Python teaching experiment has run; official DINO-WM is downloaded.
No Rust implementation, Isaac environment, or hosted RL integration exists yet.
Need confirmation of Atlas identity, compute budget, Rust experience, eventual
robot, and whether the first research target is state adaptation or visual goals.
The recommended default is state adaptation first, then visual manipulation.
