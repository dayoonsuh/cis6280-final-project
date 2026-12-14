#!/usr/bin/env python3
"""Failure-mode statistics for assignment.training.planning.evaluate JSON reports.

Usage: failure.py <glob-or-path> [<glob-or-path> ...]
Reads each file's top-level "episodes" list (course evaluate.py report schema:
max_placed, final_count, goal_index, goals, ground_falls, grasp_steps,
lifted_steps, first_placement_step, stage_steps) and pools all episodes
across every matched file.
"""
import glob
import json
import os
import statistics
import sys


def load_episodes(patterns):
    episodes = []
    seen = set()
    for pat in patterns:
        paths = sorted(glob.glob(pat))
        if not paths and os.path.isfile(pat):
            paths = [pat]
        for path in paths:
            if path in seen:
                continue
            seen.add(path)
            with open(path) as f:
                data = json.load(f)
            horizon = (data.get('task') or {}).get('horizon')
            for e in data['episodes']:
                e = dict(e)
                e['_horizon'] = horizon
                episodes.append(e)
    return episodes, sorted(seen)


def mean(xs):
    return statistics.fmean(xs) if xs else float('nan')


def median(xs):
    return statistics.median(xs) if xs else float('nan')


def main():
    patterns = sys.argv[1:]
    if not patterns:
        print('usage: failure.py <glob-or-path> [<glob-or-path> ...]', file=sys.stderr)
        sys.exit(1)
    eps, files = load_episodes(patterns)
    n = len(eps)
    print(f'files matched: {len(files)}')
    for f in files:
        print(f'  {f}')
    print(f'episodes: {n}')
    if n == 0:
        return

    print('\npeak-box distribution (max_placed):')
    peak_hist = {k: 0 for k in range(5)}
    for e in eps:
        peak_hist[min(e['max_placed'], 4)] += 1
    for k in range(5):
        print(f'  {k}: {peak_hist[k]:4d}  ({peak_hist[k] / n:.1%})')

    print('\nP(peak >= k) and conditional funnel P(reach k | reached k-1):')
    reach = {k: sum(1 for e in eps if e['max_placed'] >= k) for k in range(1, 5)}
    for k in range(1, 5):
        line = f'  P(>={k}) = {reach[k] / n:.3f} ({reach[k]}/{n})'
        if k > 1:
            prev = reach[k - 1]
            cond = reach[k] / prev if prev else float('nan')
            line += f'   | P(reach {k} | reached {k - 1}) = {cond:.3f} ({reach[k]}/{prev})'
        print(line)

    ending_lower = sum(1 for e in eps if e['final_count'] < e['max_placed'])
    print(f'\nepisodes ending with fewer boxes than their peak: {ending_lower}/{n} ({ending_lower / n:.1%})')
    all_lost = [e['max_placed'] - e['final_count'] for e in eps]
    lost_only = [d for d in all_lost if d > 0]
    print(f'  boxes lost, mean over ALL episodes: {mean(all_lost):.3f}')
    if lost_only:
        print(f'  boxes lost, mean over episodes that lost >=1 (n={len(lost_only)}): {mean(lost_only):.3f}')
    else:
        print('  boxes lost, mean over episodes that lost >=1: n/a (no episode lost any)')

    reached4 = [e for e in eps if e['max_placed'] == 4]
    if reached4:
        ended4 = sum(1 for e in reached4 if e['final_count'] == 4)
        print(f'\nof episodes that reached peak 4 (n={len(reached4)}): '
              f'{ended4} ended with 4 ({ended4 / len(reached4):.1%})')
    else:
        print('\nno episodes reached peak 4')

    gf = sum(1 for e in eps if e['ground_falls'] > 0)
    print(f'\nground-fall share (episodes with ground_falls>0): {gf}/{n} ({gf / n:.1%})')

    fp = [e['first_placement_step'] for e in eps if e.get('first_placement_step') is not None]
    print(f'\nfirst-placement step median (n={len(fp)} episodes that placed >=1 box): {median(fp):.1f}')

    last_goal = sum(1 for e in eps if e.get('goals', 0) > 0 and e['goal_index'] == e['goals'] - 1)
    print(f'\nepisodes ending on their last subgoal: {last_goal}/{n} ({last_goal / n:.1%})')

    print('\nmean final goal_index per peak group:')
    for k in range(5):
        grp = [e['goal_index'] for e in eps if e['max_placed'] == k]
        if grp:
            print(f'  peak={k} (n={len(grp)}): mean goal_index = {mean(grp):.2f}')

    zero = [e for e in eps if e['max_placed'] == 0]
    print(f'\n--- max_placed == 0 episodes: {len(zero)}/{n} ({len(zero) / n:.1%}) ---')
    if zero:
        both = sum(1 for e in zero if e['grasp_steps'] > 0 and e['lifted_steps'] > 0)
        grasped = sum(1 for e in zero if e['grasp_steps'] > 0)
        lifted = sum(1 for e in zero if e['lifted_steps'] > 0)
        print(f'  grasp_steps>0: {grasped}/{len(zero)} ({grasped / len(zero):.1%})')
        print(f'  lifted_steps>0: {lifted}/{len(zero)} ({lifted / len(zero):.1%})')
        print(f'  grasp_steps>0 AND lifted_steps>0: {both}/{len(zero)} ({both / len(zero):.1%})')
        print(f'  mean grasp_steps: {mean([e["grasp_steps"] for e in zero]):.1f}')
        print(f'  mean lifted_steps: {mean([e["lifted_steps"] for e in zero]):.1f}')
        print(f'  mean final goal_index: {mean([e["goal_index"] for e in zero]):.2f}')
        print(f'  mean ground_falls: {mean([e["ground_falls"] for e in zero]):.2f}')

    gaps = []
    for e in eps:
        ss = e.get('stage_steps') or []
        gaps.extend(b - a for a, b in zip(ss, ss[1:]))
    print(f'\nmedian gap between consecutive placements (pooled across episodes, n={len(gaps)} gaps): '
          f'{median(gaps):.1f}')

    print('\nmean idle tail (steps from last placement to horizon) per peak group:')
    for k in range(1, 5):
        tails = []
        for e in eps:
            if e['max_placed'] == k and e.get('stage_steps') and e.get('_horizon') is not None:
                tails.append(e['_horizon'] - e['stage_steps'][-1])
        if tails:
            print(f'  peak={k} (n={len(tails)}): mean idle tail = {mean(tails):.1f} steps')
    print('  peak=0: n/a (no placement ever occurred, no "last placement" to measure from)')


if __name__ == '__main__':
    main()
