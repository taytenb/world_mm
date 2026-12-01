"""Run the official pretrained PushT planner after its environment/assets exist.

Example: python scripts/run_dino_pusht.py --checkpoints /abs/checkpoints --data /abs/data
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--evaluations', type=int, default=1)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1] / 'vendor' / 'dino_wm'
    checkpoints, data = args.checkpoints.resolve(), args.data.resolve()
    needed = [repo / 'plan.py', checkpoints / 'outputs/pusht/hydra.yaml',
              checkpoints / 'outputs/pusht/checkpoints/model_latest.pth', data / 'pusht_noise']
    missing = [str(p) for p in needed if not p.exists()]
    modules = ['torch', 'gym', 'hydra', 'omegaconf', 'submitit', 'wandb', 'einops',
               'pygame', 'pymunk', 'shapely', 'cv2', 'skimage', 'matplotlib']
    missing += ['Python package: ' + m for m in modules if importlib.util.find_spec(m) is None]
    if args.evaluations < 1:
        parser.error('--evaluations must be positive')
    if missing:
        raise SystemExit('DINO-WM prerequisites missing:\n  ' + '\n  '.join(missing))
    os.environ['DATASET_DIR'] = str(data)
    os.environ['WANDB_MODE'] = 'disabled'
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from omegaconf import OmegaConf
    import plan
    config = OmegaConf.to_container(OmegaConf.load(repo / 'conf/plan_pusht.yaml'), resolve=False)
    config.pop('defaults', None)
    config.pop('hydra', None)  # Direct call: no cluster scheduler needed.
    config.update(ckpt_base_path=str(checkpoints), model_name='pusht',
                  n_evals=args.evaluations, n_plot_samples=1, wandb_logging=False)
    out = repo.parents[1] / 'outputs/dino_pusht'
    out.mkdir(parents=True, exist_ok=True)
    config['saved_folder'] = str(out)
    os.chdir(out)
    print(plan.planning_main(config))


if __name__ == '__main__':
    main()
