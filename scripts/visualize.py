"""Run Rust tests/experiment and build a self-contained Plotly dashboard."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def build():
    folder = ROOT / 'outputs/transfer'
    tables = {}
    for name in ['evaluation', 'training', 'predictions', 'playback']:
        with (folder / f'{name}.csv').open() as source:
            tables[name] = list(csv.DictReader(source))
    key = lambda row: tuple(row[c] for c in ['budget', 'world', 'seed', 'model', 'initial', 'goal'])
    steps = defaultdict(list)
    for row in tables['playback']:
        steps[key(row)].append(row)
    aggregates = defaultdict(lambda: [0, 0])
    cases = []
    for row in tables['evaluation']:
        frames = steps[key(row)]
        actions = row['plan'].split()
        if len(frames) != len(actions):
            raise ValueError('Playback length does not match executed plan')
        previous = row['initial']
        imagined = previous
        for index, frame in enumerate(frames):
            if (int(frame['index']) != index or frame['action'] != actions[index]
                    or frame['actual_before'] != previous or frame['imagined_before'] != imagined):
                raise ValueError('Discontinuous playback trace')
            previous, imagined = frame['actual_after'], frame['imagined_after']
        if previous != row['final_state']:
            raise ValueError('Playback final state does not match evaluation')
        satisfied = int(previous) & int(row['goal']) == int(row['goal'])
        if satisfied != (row['success'] == 'true'):
            raise ValueError('Success flag inconsistent with executed outcome')
        agg = aggregates[(row['budget'], row['model'])]
        agg[0] += row['success'] == 'true'
        agg[1] += 1
        cases.append([row[c] for c in ['budget','world','seed','model','initial','goal','success']]
                     + [[list(f[c] for c in ['action','imagined_after','actual_after','source']) for f in frames]])
    payload = {
        'cases': cases,
        'summary': [[b, m, passed, total] for (b, m), (passed, total) in aggregates.items()],
        'training': [[r[c] for c in ['budget','world','seed','index','before','action','after']] for r in tables['training']],
        'predictions': [[r[c] for c in ['budget','world','seed','model','state','action','predicted','actual']] for r in tables['predictions']],
    }
    library = ROOT / 'vendor/plotly/plotly-basic-3.6.0.min.js'
    if not library.exists():
        raise SystemExit(f'Missing Plotly library: {library}. See README visualization setup.')
    template = (ROOT / 'scripts/dashboard.html').read_text()
    template = template.replace('__PLOTLY__', library.read_text())
    template = template.replace('__DATA__', json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c'))
    output = ROOT / 'outputs/dashboard.html'
    output.write_text(template)
    print(f'Validated {len(cases):,} task traces. Dashboard: {output}')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-run', action='store_true', help='Visualize existing artifacts')
    args = parser.parse_args()
    if not args.no_run:
        for command in [['test', '--offline'], ['run', '--offline', '--bin', 'limited-experience']]:
            subprocess.run(['sh', str(ROOT / 'scripts/cargo-local.sh'), *command], cwd=ROOT, check=True)
    build()
