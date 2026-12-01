# World-model research starter

## Current viewer: MuJoCo Panda arm with physical contact

```sh
sh scripts/visualize.sh
```

The default command opens a plain live viewer at `http://127.0.0.1:8766`, using the
detailed Menagerie Franka Panda. Every displayed frame is rendered by MuJoCo
itself, not the previous Three.js model. The arm pushes a freely simulated block toward a green
goal marker using joint actuators and physical contact. A small pushing tool is
attached to the gripper. There are only pause/reset/step controls and a status line.

**Space** pauses/resumes, **R** resets, **N** advances one control interval.
Drag to orbit and scroll to zoom. Stop the terminal with **Ctrl+C** to stop the
server and save traces; closing the browser tab alone does not stop the server.
Physics automatically pauses at the end of the push. Reset starts a new run.
Use `--no-open` to suppress opening a browser, or `--port 8767` for another port.

Native viewing is available with `sh scripts/simulate.sh --native`, using
`mjpython` on macOS. Native GLFW windows crashed in macOS display code during
testing here (including an empty scene), so streamed MuJoCo rendering is the
tested default. Offscreen rendering and physical simulation work on this host.

The Rust controller is a hand-written lift/approach/lower/push/retreat baseline.
Python translates Cartesian targets into bounded joint references with a damped
Jacobian controller. MuJoCo integrates motion at 500 Hz, control runs at 50 Hz,
and the browser receives rendered frames at up to about 25 Hz. The block's pose is assigned only at
initialization/reset; it moves through contacts during execution. This is not
yet a learned physical world model or the symbolic online agent controlling a
physical task. Those existing experiments are preserved separately.

```sh
# Physics-only run; no GUI:
sh scripts/simulate.sh --headless --seconds 16
# Change the goal:
sh scripts/simulate.sh --goal .63 -.09
# Integration checks (after the controller has been built):
.venv/bin/python scripts/test_panda.py
```

Results and joint/target/block traces go to `outputs/panda/`. Success requires
position error below 3.5 cm and block speed below 2 cm/s. The default run finishes
about 2 cm from the target, moving the block about 16 cm. Disabling tool contacts
with `--no-tool-contact` leaves the block effectively stationary. This checks
that displacement comes from simulated contact rather than scripted block motion.
The controller is a baseline for a small reachable workspace, not arbitrary
manipulation. It does not avoid obstacles or plan grasps. Supplied goals may fail.

MuJoCo/NumPy are installed in `.venv`, and the original Panda files are under
ignored `vendor/mujoco_menagerie`. For a fresh setup:

```sh
sh scripts/setup_sim.sh
```

Dependencies are pinned in `requirements-sim.txt`. Model source is pinned to
Menagerie commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`; its Apache-2.0 license
remains with the model. The scene is extended in memory without modifying the
downloaded model. See `UPSTREAM.md` for sources.

The following sections document earlier iterations. To run the former symbolic
Three.js arm, use `python3 scripts/live_robot.py` directly.

## Iteration 3: bounded online learning

```sh
sh scripts/cargo-local.sh run --offline --bin active-learning
```

Compare fixed-cycle, random, and disagreement-based probes with matched prior
experience and executed-action budgets. Learn from observed outcomes, then
evaluate separate goals with frozen knowledge. Raw evidence, paired before/after
transfer results, and a report are in `outputs/active`.

The live viewer now uses this agent too. Select a probe strategy and action
budget, then Reset and Run. Status shows probes, actions, and remaining rule
hypotheses. Several hypotheses can agree on one prediction even if other
predictions remain uncertain.

## Earlier symbolic moving arm viewer

```sh
python3 scripts/live_robot.py
```

This now starts a live Rust-backed Three.js robot viewer at `http://127.0.0.1:8766`
and opens your browser. Click Run. Pause and Reset control the live process;
Ctrl+C in the terminal stops it. Use `--no-open` to suppress automatic opening.

The Rust process chooses actions using its learned model, learns from each
executed outcome, and replans or selects a probe. The two-link arm moves to the latch, panel, or object. This is
kinematic visualization with symbolic task effects on arrival, **not contact
physics or a robot model trained on motion**. State changes are live environment
outcomes, not CSV playback. Initial configuration changes are applied on Reset.
Experience options refit the model from the corresponding random interaction budget.

Three.js 0.180.0 files are downloaded under ignored `vendor/three`. A fresh checkout
needs `three.module.js` and `three.core.js` from
`https://cdn.jsdelivr.net/npm/three@0.180.0/build/` in that folder.

The earlier statistics dashboard remains available with
`python3 scripts/visualize.py`, then opening `outputs/dashboard.html`.

## Interactive experiment visualization

To test, regenerate experiment traces, and generate the older offline
interactive Plotly dashboard:

```sh
python3 scripts/visualize.py
```

Use `python3 scripts/visualize.py --no-run` for existing data. Open
`outputs/dashboard.html` afterward. The live viewer uses the command above.

The dashboard includes learning curves, budget/world/seed/model/outcome filters,
animated step playback, predicted versus executed state paths, training history,
and correct/incorrect/unknown prediction counts. Gold outlines mark goal facts;
green cards mark true facts. It visualizes the experiment, not individual unit
test execution. Unit tests run first and gate artifact generation.

Playback is exported by the actual Rust predictor and simulator, rather than
reconstructing model behavior in the dashboard. The generator checks trace
continuity and consistency with reported outcomes for all 46,080 task rows.

Plotly.js 3.6.0 is embedded into the generated HTML for offline use. Its downloaded
bundle is in ignored `vendor/plotly`. On a fresh checkout, fetch it once:

```sh
curl -fL https://cdn.plot.ly/plotly-basic-3.6.0.min.js --create-dirs -o vendor/plotly/plotly-basic-3.6.0.min.js
```

Library documentation: https://plotly.com/javascript/plotlyjs-function-reference/

## Current direction: solve new tasks using learned interactions

Iteration 2 restricts experience and compares exact memory, simplest-rule inference,
and agreement across all compatible rules:

```sh
sh scripts/cargo-local.sh run --offline --bin limited-experience
```

Results: `outputs/transfer/report.md`. Raw CSVs separate training experience,
held-out predictions, and task outcomes, including remembered versus inferred
edges in each imagined plan. No evaluation experience is fed back into learning.

The first Rust iteration now tests **task composition**, following the clarified
research goal. Run it with the isolated toolchain installed in this project:

```sh
sh scripts/cargo-local.sh run --offline --bin task-composition
sh scripts/cargo-local.sh test --offline
```

It learns from 24 independent one-action examples, then plans sequences for
37 nontrivial start/goal pairs. The example solution releases a latch, opens
a panel, and acquires an object; that full sequence was not demonstrated.
Results and raw training/evaluation CSVs are in `outputs/composition`.

Read [ITERATIONS.md](ITERATIONS.md) for what is implemented, its limitations,
and the next experiment. The original motion experiment below remains useful
for learning continuous prediction and MPC, but no longer defines the research goal.

Start with a small experiment you can run on this Mac. Then move to the official
DINO-WM visual model. These are separate experiments: the first teaches the loop,
and the second is the research baseline.

## Run the local experiment

From this folder:

```sh
python3 experiments/first_world_model.py
```

Python 3.11 and NumPy are already present on this machine. No downloads or GPU
are needed for this command. Results go into `outputs/results.md` and
`outputs/results.json`; fitted weights go into `outputs/learned_dynamics.npy`.

### What you just built

An object moves on a plane. Its state is position and velocity; your action is
a bounded force in two directions. This is an intentionally simple motion
environment, without a robot arm, contact, camera, or obstacles.

1. `collect` records random interactions as `(state, action, next state)` pairs.
2. `fit` learns weights that predict the next state from the current state and
   action. This is the world model. It never receives the environment coefficients.
3. `imagine` repeatedly applies those fitted weights to candidate action sequences.
4. `plan` scores the imagined trajectories by distance to a goal, with small
   penalties on action effort and terminal velocity. Cross-entropy method (CEM)
   repeatedly samples actions, keeps the best sequences, and narrows its search.
5. Model predictive control (MPC) executes only the first action, observes the
   real state, and plans again.

The goal is a desired position, supplied directly. We have not implemented
intent inference from a demonstration. The model learns physics; the planner
uses that physics to pursue a goal. These are different jobs.

### Read the results

- **Nominal:** test on new trajectories from the same physics.
- **Displaced midway:** move the object after step 16. A plan made at the beginning
  cannot see this; MPC gets the updated observation.
- **Unseen drag:** change the physical dynamics while keeping learned weights fixed.
  Feedback may compensate, but it is not online model learning.

Random actions are a basic control baseline. Open-loop plans once; MPC replans.
Their compute budgets and horizons differ, so this is an illustration of feedback,
not a controlled algorithm comparison. The true environment is linear and our
model class contains it, making next-state prediction much easier than robotics.
Success is final position within 0.15 units, regardless of final velocity.

Try changing the unseen drag from `.97` to `.5`, rerun, and compare the held-out
prediction score with task success. The prediction score tests nominal physics;
it does not certify accuracy after the physics change.

## The official DINO-WM baseline

Official source is downloaded in `vendor/dino_wm`. See `UPSTREAM.md` for provenance.
The supplied environment is a Linux x86-64 Conda export containing CUDA packages,
not a usable Apple Silicon environment. The planner selects CUDA if available and
otherwise CPU; it does not select Apple's MPS backend. A Mac port may be possible,
but has not been validated here. The full baseline has not been run.

The official visual pipeline replaces our hand-supplied state with DINOv2 image
patch features and learns to predict future features conditioned on actions.
Its objective compares imagined final features with goal features. It also uses
robot proprioception. The relevant source is:

- `planning/cem.py`: sample and refine candidate actions.
- `planning/mpc.py`: execute actions and replan.
- `planning/objectives.py`: score visual/proprioceptive goal distance.
- `plan.py`: load the checkpoint, dataset, environment, and evaluation.

### Full run on a compatible Linux/NVIDIA machine

1. Clone the official repository into `vendor/dino_wm` if transferring this project
   without the ignored vendor folder:
   `git clone https://github.com/gaoyuezhou/dino_wm.git vendor/dino_wm`.
2. Follow the official environment setup in its README. The broad environment has
   dependencies for other tasks too; do not assume all install unchanged today.
3. Download the official PushT checkpoint and `pusht_noise` dataset from
   https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28.
   Dataset files are needed even for pretrained planning because the upstream
   evaluation loads its validation split and normalization information.
4. Arrange extracted checkpoint files as
   `checkpoints/outputs/pusht/hydra.yaml` and
   `checkpoints/outputs/pusht/checkpoints/model_latest.pth`.
   Verify archive contents; these are the paths expected by the upstream code.
   Dataset files should be under `data/pusht_noise`.
5. From this project's root, in the installed DINO-WM environment, run:

```sh
python scripts/run_dino_pusht.py --checkpoints /absolute/path/checkpoints --data /absolute/path/data
```

The wrapper checks prerequisites, requests one evaluation, disables external
W&B logging, and bypasses the cluster launcher. Output goes to
`outputs/dino_pusht`. It has been syntax-checked, but an end-to-end run requires
the environment, dataset, and pretrained assets above. Do not interpret this
setup as a reproduced paper result.

## The next research change

Once the visual baseline runs, introduce one held-out physical variation and
compare fixed dynamics against adaptation from a brief probe. First establish
matched data and interaction budgets. Track success, planning time, prediction
error, and recovery. Keep entire test trajectories and physical settings out of
training. A high nominal prediction score alone does not establish useful
planning, uncertainty calibration, or generalization.
