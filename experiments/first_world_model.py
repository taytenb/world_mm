"""Learn dynamics from data, then plan with the learned model. Runs on a Mac.

This is a state-based teaching experiment, NOT DINO-WM or a contact simulator.
Only the environment knows the true dynamics. The planner receives fitted weights.
"""
from pathlib import Path
import json
import numpy as np


def environment(state, action, drag=0.8):
    """State is [x, y, vx, vy]; actions are bounded planar forces."""
    velocity = drag * state[..., 2:] + 0.15 * action
    return np.concatenate((state[..., :2] + velocity, velocity), axis=-1)


def features(state, action):
    return np.concatenate((state, action, np.ones((*state.shape[:-1], 1))), axis=-1)


def collect(seed, episodes=80, length=30):
    rng = np.random.default_rng(seed)
    inputs, targets = [], []
    for _ in range(episodes):
        state = rng.uniform(-1, 1, 4)
        for _ in range(length):
            action = rng.uniform(-1, 1, 2)
            next_state = environment(state, action)
            inputs.append(features(state, action))
            targets.append(next_state)
            state = next_state
    return np.array(inputs), np.array(targets)


def fit(inputs, targets):
    # Supervised next-state prediction; no task reward or expert actions needed.
    return np.linalg.solve(inputs.T @ inputs + 1e-6 * np.eye(7), inputs.T @ targets)


def imagine(state, actions, weights):
    states = [np.broadcast_to(state, (actions.shape[0], 4)).copy()]
    for t in range(actions.shape[1]):
        states.append(features(states[-1], actions[:, t]) @ weights)
    return np.stack(states, axis=1)


def plan(state, goal, weights, rng, horizon=12, samples=256, iterations=6):
    """CEM: sample sequences, imagine them, retain elites, refine the distribution."""
    mean, std = np.zeros((horizon, 2)), np.ones((horizon, 2))
    for _ in range(iterations):
        actions = np.clip(rng.normal(mean, std, (samples, horizon, 2)), -1, 1)
        actions[0] = mean
        future = imagine(state, actions, weights)
        distance = np.sum((future[:, 1:, :2] - goal) ** 2, axis=-1)
        cost = distance.mean(axis=1) + 4 * distance[:, -1]
        cost += 0.2 * np.sum(future[:, -1, 2:] ** 2, axis=1)
        cost += 0.01 * np.mean(actions ** 2, axis=(1, 2))
        elites = actions[np.argsort(cost)[:24]]
        mean, std = elites.mean(axis=0), np.maximum(elites.std(axis=0), 0.06)
    return mean


def trial(weights, initial, goal, seed, mode, disturbance=False, drag=0.8):
    rng = np.random.default_rng(seed)
    state, path = initial.copy(), [initial.copy()]
    actions = plan(state, goal, weights, rng, horizon=40) if mode == 'open_loop' else None
    for t in range(40):
        if mode == 'random':
            action = rng.uniform(-1, 1, 2)
        elif mode == 'open_loop':
            action = actions[t]
        else:
            action = plan(state, goal, weights, rng)[0]
        state = environment(state, action, drag)
        if disturbance and t == 15:
            state[:2] += [0.7, -0.6]
        path.append(state.copy())
    error = float(np.linalg.norm(state[:2] - goal))
    return {'final_distance': error, 'success': error < 0.15,
            'path': np.array(path).tolist()}


def main():
    x, y = collect(0)
    weights = fit(x, y)
    # Separate episodes and random seed, rather than splitting adjacent frames.
    test_x, test_y = collect(1, episodes=20)
    report = {'training_transitions': len(x), 'held_out_transitions': len(test_x),
              'held_out_next_state_mse': float(np.mean((test_x @ weights - test_y) ** 2)),
              'success_threshold': 0.15, 'trials_per_condition': 12, 'conditions': {}}
    rng = np.random.default_rng(2)
    tasks = [(np.r_[rng.uniform(-1, 1, 2), [0., 0.]], rng.uniform(-1, 1, 2))
             for _ in range(12)]
    for condition, disturbance, drag in [('nominal', False, .8),
                                           ('displaced_midway', True, .8),
                                           ('unseen_drag', False, .97)]:
        results = {}
        for mode in ['random', 'open_loop', 'mpc']:
            trials = [trial(weights, s, g, 100 + i, mode, disturbance, drag)
                      for i, (s, g) in enumerate(tasks)]
            results[mode] = {'success_rate': float(np.mean([t['success'] for t in trials])),
                             'mean_final_distance': float(np.mean([t['final_distance'] for t in trials])),
                             'trials': trials}
        report['conditions'][condition] = results
    out = Path(__file__).resolve().parents[1] / 'outputs'
    out.mkdir(exist_ok=True)
    np.save(out / 'learned_dynamics.npy', weights)
    (out / 'results.json').write_text(json.dumps(report, indent=2))
    lines = ['# First world-model experiment', '',
             'A learned linear state model, not a DINO-WM reproduction.', '',
             f'Trained on {len(x)} transitions. Held-out next-state MSE: {report["held_out_next_state_mse"]:.3g}.', '',
             '| Condition | Controller | Success / 12 | Mean final distance |',
             '|---|---|---:|---:|']
    for condition, results in report['conditions'].items():
        for mode, r in results.items():
            lines.append(f'| {condition} | {mode} | {round(r["success_rate"] * 12)} | {r["mean_final_distance"]:.3f} |')
    lines += ['', 'Success means final position within 0.15 units; velocity is not part of the success criterion.',
              'Open-loop plans once for 40 steps; MPC replans every step with a 12-step horizon.',
              'This comparison illustrates feedback; planning compute and horizons are not matched.',
              'Unseen drag changes the environment only. MPC does not update its learned weights.',
              'The true dynamics are linear and the fitted model class contains them, so nominal prediction is unusually easy.',
              'These 12 synthetic trials are a learning exercise, not evidence of robot generalization.']
    (out / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
