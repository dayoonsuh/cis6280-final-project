"""Recompute expb_summary.json and expa_summary.json from the evaluate.py JSON
reports in ~/eval-runs/expb and ~/eval-runs/expa.

Method: paired bootstrap over scenes on the `max_placed` field (peak boxes
placed per episode), 10,000 resamples, seed 0 -- the same method documented
for expb_summary.json and used to build expa_summary.json (see
scripts/compare_runs.py's `ci()` in the course repo for the same formula).

Each input is a single evaluate.py --out-dir report: a dict with a top-level
'code' and an 'episodes' list, each episode keyed by 'scene_seed' (every file
here has sample_seed=0). Episodes are paired on scene_seed.

This script only reads ~/eval-runs/* and prints; it does not write the
summary JSONs.
"""
import glob
import json
from pathlib import Path

import numpy as np

HOME = Path.home()


def load(path):
    d = json.loads(Path(path).read_text())
    eps = {e['scene_seed']: e for e in d['episodes']}
    return d['code'], eps


def one(label_dir):
    path = glob.glob(str(label_dir / '*.json'))[0]
    return load(path)


def ci(diff, rng, n_boot=10000):
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    boots = diff[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def diff_stats(peak_a, peak_b, rng):
    d = peak_a - peak_b
    lo, hi = ci(d, rng)
    w, t, l = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    return float(d.mean()), lo, hi, w, t, l


def col(eps, keys, field):
    return np.array([eps[k][field] for k in keys], float)


def build_expb(rng):
    base = HOME / 'eval-runs' / 'expb'
    order = ['base_c16', 'n08_c4', 'n08_c8', 'n08_c16', 'n08_c32']
    codes, eps = {}, {}
    for name in order:
        codes[name], eps[name] = one(base / name)

    keys = sorted(set.intersection(*(set(eps[n]) for n in order)))
    peak = {n: col(eps[n], keys, 'max_placed') for n in order}
    agent_s = {n: col(eps[n], keys, 'agent_s') for n in order}
    base_agent_s = agent_s['base_c16'].mean()

    out = {}
    for name in order:
        entry = {
            'mean': round(float(peak[name].mean()), 2),
            'agent_s': round(float(agent_s[name].mean()), 2),
            'ratio': round(float(agent_s[name].mean() / base_agent_s), 3),
        }
        if name != 'base_c16':
            m, lo, hi, w, t, l = diff_stats(peak[name], peak['base_c16'], rng)
            entry['vs_base_c16'] = [round(m, 2), round(lo, 2), round(hi, 2), w, t, l]
        if name != 'n08_c16':
            m, lo, hi, w, t, l = diff_stats(peak[name], peak['n08_c16'], rng)
            entry['vs_n08_c16'] = [round(m, 2), round(lo, 2), round(hi, 2), w, t, l]
        out[name] = entry
    return out


def build_expa(rng):
    base_dir = HOME / 'eval-runs' / 'expb' / 'base_c16'
    n08_dir = HOME / 'eval-runs' / 'expb' / 'n08_c16'
    n07_dir = HOME / 'eval-runs' / 'expa' / 'n07_c16'
    n09_dir = HOME / 'eval-runs' / 'expa' / 'n09_c16'

    codes, eps = {}, {}
    codes['base_c16'], eps['base_c16'] = one(base_dir)
    codes['n08_c16'], eps['n08_c16'] = one(n08_dir)
    codes['n07_c16'], eps['n07_c16'] = one(n07_dir)
    codes['n09_c16'], eps['n09_c16'] = one(n09_dir)

    base_seeds = set(eps['base_c16'])
    checks = {n: {'n_episodes': len(eps[n]), 'same_scene_seeds_as_base_c16': set(eps[n]) == base_seeds}
              for n in eps}

    keys = sorted(set.intersection(*(set(v) for v in eps.values())))
    peak = {n: col(eps[n], keys, 'max_placed') for n in eps}
    agent_s = {n: col(eps[n], keys, 'agent_s') for n in eps}

    out = {}
    for name in ('base_c16', 'n08_c16'):
        out[name] = {
            'code': codes[name],
            'n_episodes': checks[name]['n_episodes'],
            'same_scene_seeds_as_base_c16': checks[name]['same_scene_seeds_as_base_c16'],
            'mean': round(float(peak[name].mean()), 2),
            'agent_s': round(float(agent_s[name].mean()), 2),
        }
    for name in ('n07_c16', 'n09_c16'):
        m, lo, hi, w, t, l = diff_stats(peak[name], peak['base_c16'], rng)
        m2, lo2, hi2, _, _, _ = diff_stats(peak[name], peak['n08_c16'], rng)
        out[name] = {
            'code': codes[name],
            'n_episodes': checks[name]['n_episodes'],
            'same_scene_seeds_as_base_c16': checks[name]['same_scene_seeds_as_base_c16'],
            'mean': round(float(peak[name].mean()), 2),
            'agent_s': round(float(agent_s[name].mean()), 2),
            'ratio': round(float(agent_s[name].mean() / agent_s['base_c16'].mean()), 4),
            'vs_base_c16': [round(m, 2), round(lo, 2), round(hi, 2), w, t, l],
            'vs_n08_c16': [round(m2, 2), round(lo2, 2), round(hi2, 2)],
        }
    return out


def diff_report(name, computed, existing_path):
    existing = json.loads(Path(existing_path).read_text())
    print(f'--- {name} ---')
    if computed == existing:
        print('EXACT MATCH')
        return
    print('DIFFERENCES:')
    keys = sorted(set(computed) | set(existing))
    for k in keys:
        if computed.get(k) != existing.get(k):
            print(f'  {k}:')
            print(f'    computed: {computed.get(k)}')
            print(f'    existing: {existing.get(k)}')


def main():
    rng = np.random.default_rng(0)
    expb = build_expb(rng)
    expa = build_expa(rng)
    diff_report('expb_summary.json', expb, HOME / 'report-notes' / 'expb_summary.json')
    diff_report('expa_summary.json', expa, HOME / 'report-notes' / 'expa_summary.json')


if __name__ == '__main__':
    main()
