# Upstream provenance

## Physical robot simulation added December 1, 2026

MuJoCo 4.1.0: https://github.com/google-deepmind/mujoco (Apache-2.0).

Robot model: https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda

Menagerie checkout: `79a68d43c43bf2a2b281495be4c0fe7759506db2`.
Panda model's Apache-2.0 license is retained in its model directory.
Upstream files are unchanged; the task scene and attached pushing tool are
constructed in memory by `scripts/panda_sim.py`.

Native viewer documentation: https://mujoco.readthedocs.io/en/stable/python.html

## DINO-WM reference

Repository: https://github.com/gaoyuezhou/dino_wm

Checked-out commit: `0a9492fa12044b852ae9e001cc74604b79c8bb0c`

Downloaded October 3, 2026. Upstream files have not been modified.
The ignored `vendor/dino_wm` directory retains its own Git history.
Our teaching experiment and launcher are separate files outside that directory.

Paper: https://arxiv.org/abs/2411.04983

Project: https://dino-wm.github.io/

The original environment export pins Linux and NVIDIA dependencies. No full
visual-model reproduction has been performed on this Apple Silicon host.
