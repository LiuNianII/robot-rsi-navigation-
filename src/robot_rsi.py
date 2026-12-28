"""A bounded, auditable RSI loop for a learned robot navigation harness.

No simulator download, LLM API, or GPU is required. All test maps stay outside
the controller. The improvement operator is fixed; only harness state evolves.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn

ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
SIZE = 12
FEATURES = 27  # 5x5 occupancy + relative goal coordinates


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


@dataclass(frozen=True)
class World:
    grid: np.ndarray
    start: tuple
    goal: tuple
    optimal: int


def free(grid, p):
    return 0 <= p[0] < SIZE and 0 <= p[1] < SIZE and not grid[p]


def distances(grid, goal):
    d = {goal: 0}
    q = deque([goal])
    while q:
        p = q.popleft()
        for dr, dc in ACTIONS:
            n = (p[0] + dr, p[1] + dc)
            if free(grid, n) and n not in d:
                d[n] = d[p] + 1
                q.append(n)
    return d


def worlds(seed, count, density=0.23):
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < count:
        grid = (rng.random((SIZE, SIZE)) < density).astype(np.uint8)
        start = tuple(int(x) for x in rng.integers(SIZE, size=2))
        goal = tuple(int(x) for x in rng.integers(SIZE, size=2))
        grid[start] = grid[goal] = 0
        d = distances(grid, goal)
        if start in d and d[start] >= 8:
            result.append(World(grid, start, goal, d[start]))
    return result


def observation(grid, p, goal):
    # Outside the map is occupied. No expert distance or hidden goal path.
    patch = [0.0 if free(grid, (p[0]+dr, p[1]+dc)) else 1.0
             for dr in range(-2, 3) for dc in range(-2, 3)]
    return patch + [(goal[0]-p[0])/SIZE, (goal[1]-p[1])/SIZE]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.net(x)


def train(seed, directory, map_count=220, epochs=18):
    """Behavior cloning from BFS labels on training-only maps."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = [], []
    train_worlds = worlds(10000 + seed, map_count)
    for world in train_worlds:
        d = distances(world.grid, world.goal)
        positions = list(d)
        rng.shuffle(positions)
        for p in positions[:45]:
            if p == world.goal:
                continue
            target = min(range(4), key=lambda a: d.get(
                (p[0]+ACTIONS[a][0], p[1]+ACTIONS[a][1]), 10000))
            x.append(observation(world.grid, p, world.goal))
            y.append(target)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    model = Policy()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    curve = []
    for epoch in range(epochs):
        order = torch.randperm(len(y))
        loss_sum = 0.0
        for idx in order.split(256):
            logits = model(x[idx])
            loss = nn.functional.cross_entropy(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        with torch.no_grad():
            accuracy = (model(x).argmax(1) == y).float().mean().item()
        curve.append({'epoch': epoch+1, 'train_loss': loss_sum/len(y),
                      'train_action_accuracy': accuracy})
    model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory/'policy.pt')
    write_json(directory/'training.json', {'seed': seed, 'map_count': map_count,
               'examples': len(y), 'epochs': epochs, 'curve': curve,
               'parameter_count': sum(p.numel() for p in model.parameters())})
    return model


@dataclass(frozen=True)
class Harness:
    safety: bool = False
    visit_penalty: float = 0.0
    radius: int = 0
    trigger: int = 4


BASE = Harness()
HAND = Harness(True, 1.0, 2, 4)
SPACE = {'safety': [False, True], 'visit_penalty': [0.0, 0.5, 1.0, 2.0],
         'radius': [0, 2, 4, 6], 'trigger': [2, 4, 8]}


def key(config):
    return tuple(asdict(config).values())


def plan_local(grid, p, goal, visits, radius):
    """Bounded BFS: accesses occupancy only within Manhattan radius of p.

    Uses no full-map distances or expert path. Every node expansion is counted.
    """
    q = deque([p])
    found = {p: (0, -1)}
    expansions = 0
    while q:
        node = q.popleft()
        depth, first = found[node]
        expansions += 1
        for a, (dr, dc) in enumerate(ACTIONS):
            n = (node[0]+dr, node[1]+dc)
            if abs(n[0]-p[0])+abs(n[1]-p[1]) > radius:
                continue
            if free(grid, n) and n not in found:
                found[n] = (depth+1, a if first == -1 else first)
                q.append(n)
    candidates = [n for n in found if n != p]
    if not candidates:
        return None, expansions
    def cost(n):
        return (abs(n[0]-goal[0])+abs(n[1]-goal[1]) +
                0.15*found[n][0] + 2.0*visits[n], found[n][0], n)
    target = min(candidates, key=cost)
    return found[target][1], expansions


def logit_cache(model, maps):
    """Precompute the frozen policy at every position; no feedback is cached."""
    observations = [observation(w.grid, (r, c), w.goal)
                    for w in maps for r in range(SIZE) for c in range(SIZE)]
    with torch.no_grad():
        logits = model(torch.tensor(observations, dtype=torch.float32))
        log_probs = logits.log_softmax(1).numpy()
    return log_probs.reshape(len(maps), SIZE, SIZE, 4)


def episode(world, logits, config, save_path=False):
    p = world.start
    visits = np.zeros((SIZE, SIZE), dtype=np.int32)
    collisions = repeats = expansions = planner_calls = 0
    path = [list(p)]
    limit = 4*SIZE*SIZE
    success = False
    for step in range(1, limit+1):
        visits[p] += 1
        scores = logits[p].copy()
        for a, (dr, dc) in enumerate(ACTIONS):
            n = (p[0]+dr, p[1]+dc)
            if free(world.grid, n):
                scores[a] -= config.visit_penalty*visits[n]
            elif config.safety:
                scores[a] = -1e9
        action = int(np.argmax(scores))
        if config.radius and visits[p] >= config.trigger:
            planned, used = plan_local(world.grid, p, world.goal, visits, config.radius)
            expansions += used
            planner_calls += 1
            if planned is not None:
                action = planned
        dr, dc = ACTIONS[action]
        n = (p[0]+dr, p[1]+dc)
        if free(world.grid, n):
            repeats += int(visits[n] > 0)
            p = n
        else:
            collisions += 1
        if save_path:
            path.append(list(p))
        if p == world.goal:
            success = True
            break
    spl = world.optimal/max(world.optimal, step) if success else 0.0
    # Fixed before experiment. Cost discourages unlimited planner substitution.
    utility = float(success) - 0.10*step/limit - 0.20*collisions/limit - 0.00002*expansions
    result = {'success': int(success), 'steps': step, 'collisions': collisions,
              'revisits': repeats, 'expansions': expansions, 'planner_calls': planner_calls,
              'spl': spl, 'utility': utility,
              'collision_failure': int(not success and collisions > limit/4),
              'loop_failure': int(not success and repeats > limit/4),
              'optimal': world.optimal}
    if save_path:
        result.update({'path': path, 'grid': world.grid.tolist(),
                       'start': list(world.start), 'goal': list(world.goal)})
    return result


def evaluate(maps, cache, config, traces=False):
    rows = [episode(w, z, config, traces) for w, z in zip(maps, cache)]
    metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
               if k not in ['path', 'grid', 'start', 'goal']}
    return metrics, rows


def propose(current, feedback, seen, rng, no_feedback=False):
    """Fixed mutation operator; diagnostic priority depends on current failures.

    Only current incumbent and validation feedback enter this function.
    """
    if no_feedback:
        priorities = ['safety', 'visit_penalty', 'radius', 'trigger']
        rng.shuffle(priorities)
        reason = 'feedback-blind local mutation'
    elif feedback['collisions'] > 0.5 and not current.safety:
        priorities = ['safety', 'visit_penalty', 'radius', 'trigger']
        reason = 'collision feedback prioritizes action safety mask'
    elif feedback['revisits'] > 3:
        priorities = ['visit_penalty', 'radius', 'trigger', 'safety']
        reason = 'revisit feedback prioritizes memory, then bounded recovery'
    else:
        priorities = ['radius', 'trigger', 'visit_penalty', 'safety']
        reason = 'low collision/revisit feedback prioritizes recovery cost tradeoff'
    for field in priorities:
        values = SPACE[field][:]
        # Local ascending memory/radius mutations preserve an interpretable chain.
        if no_feedback:
            rng.shuffle(values)
        for value in values:
            candidate = replace(current, **{field: value})
            if key(candidate) not in seen:
                return candidate, reason + '; mutate ' + field
    # Finite space escape: multi-coordinate mutation, still no test access.
    configs = [Harness(a,b,c,d) for a in SPACE['safety'] for b in SPACE['visit_penalty']
               for c in SPACE['radius'] for d in SPACE['trigger']]
    remaining = [c for c in configs if key(c) not in seen]
    return rng.choice(remaining), reason + '; bounded-space exploration'


def lower_bound(deltas):
    # Heuristic paired uncertainty guard; not a sequentially valid CI.
    deltas = np.asarray(deltas)
    return float(deltas.mean() - 1.64*deltas.std(ddof=1)/math.sqrt(len(deltas)))


def optimize(maps, cache, rounds, seed, mode='feedback', no_rollback=False):
    rng = random.Random(seed)
    current = BASE
    metrics, incumbent_rows = evaluate(maps, cache, current)
    history = [{'round': 0, 'config': asdict(current), 'metrics': metrics,
                'accepted': True, 'reason': 'initial frozen neural policy'}]
    seen = {key(current)}
    for t in range(1, rounds+1):
        before = current
        if mode == 'random':
            while True:
                candidate = Harness(**{k:rng.choice(v) for k,v in SPACE.items()})
                if key(candidate) not in seen:
                    break
            reason = 'uniform random configuration; validation selection only'
        else:
            candidate, reason = propose(current, metrics, seen, rng, mode=='blind')
        seen.add(key(candidate))
        candidate_metrics, candidate_rows = evaluate(maps, cache, candidate)
        deltas = [c['utility']-i['utility'] for c,i in zip(candidate_rows, incumbent_rows)]
        lcb = lower_bound(deltas)
        accepted = no_rollback or (lcb > 0.001 and
                     candidate_metrics['success'] >= metrics['success'])
        history.append({'round': t, 'parent_config': asdict(before),
            'candidate_config': asdict(candidate), 'candidate_metrics': candidate_metrics,
            'paired_mean_gain': float(np.mean(deltas)), 'paired_gain_lower_bound': lcb,
            'accepted': bool(accepted), 'reason': reason,
            'config': asdict(candidate if accepted else current),
            'metrics': candidate_metrics if accepted else metrics})
        if accepted:
            current, metrics, incumbent_rows = candidate, candidate_metrics, candidate_rows
    return current, history


def bootstrap(values, seed=2026, n=10000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, size=(n,len(values)), replace=True).mean(1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'device': 'cpu', 'threads': 1,
        'args': vars(args), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'note': 'test evaluation occurs only after all candidate searches for each seed finish'}
    write_json(out/'manifest.json', manifest)
    all_runs = []
    for seed in range(args.seeds):
        directory = out/f'seed_{seed}'
        model = train(100+seed, directory, args.train_maps, args.epochs)
        val_maps = worlds(20000+seed, args.val_maps)
        val_cache = logit_cache(model, val_maps)
        methods = {'neural': BASE, 'hand_fixed': HAND}
        histories = {}
        for name, mode, no_rollback in [('rsi','feedback',False), ('random_search','random',False),
                 ('blind_mutation','blind',False), ('no_rollback','feedback',True)]:
            config, history = optimize(val_maps, val_cache, args.rounds, 30000+seed,
                                       mode, no_rollback)
            methods[name] = config
            histories[name] = history
            write_json(directory/(name+'_history.json'), history)
            with (directory/(name+'_history.jsonl')).open('w',encoding='utf-8') as f:
                for row in history:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
        # Test maps and policy cache are created after every optimization method.
        test_maps = worlds(40000+seed, args.test_maps)
        test_cache = logit_cache(model, test_maps)
        ood_maps = worlds(50000+seed, args.test_maps, density=0.32)
        ood_cache = logit_cache(model, ood_maps)
        results = {'seed': seed, 'methods': {}}
        for name, config in methods.items():
            metrics, rows = evaluate(test_maps, test_cache, config, traces=(seed==0 and name in ['neural','rsi','hand_fixed']))
            ood_metrics, ood_rows = evaluate(ood_maps, ood_cache, config)
            results['methods'][name] = {'config': asdict(config), 'test': metrics,
                                        'ood': ood_metrics,
                                        'accepted_rounds': sum(h['accepted'] for h in histories.get(name,[])[1:])}
            write_json(directory/(name+'_test_episodes.json'), rows)
            write_json(directory/(name+'_ood_episodes.json'), ood_rows)
        # Frozen test checkpoint evaluation is retrospective: never passed to propose().
        checkpoint = []
        for h in histories['rsi']:
            m, _ = evaluate(test_maps, test_cache, Harness(**h['config']))
            checkpoint.append({'round': h['round'], 'test_success': m['success'],
                               'validation_success': h['metrics']['success']})
        write_json(directory/'rsi_retrospective_curve.json', checkpoint)
        # Remove individual components from the final harness without re-optimizing.
        final = methods['rsi']
        for name, config in [('minus_safety', replace(final,safety=False)),
             ('minus_memory',replace(final,visit_penalty=0)), ('minus_recovery',replace(final,radius=0))]:
            metrics,_=evaluate(test_maps,test_cache,config)
            results['methods'][name]={'config':asdict(config),'test':metrics}
        write_json(directory/'results.json', results)
        all_runs.append(results)
        print(json.dumps({'seed':seed,'test_success':{k:round(v['test']['success'],4)
              for k,v in results['methods'].items()}, 'seconds':round(time.time()-started,1)}),flush=True)
    summary = {'runs': all_runs, 'aggregate': {}, 'elapsed_seconds':time.time()-started}
    for name in all_runs[0]['methods']:
        summary['aggregate'][name] = {}
        for split in ['test','ood']:
            if split not in all_runs[0]['methods'][name]:
                continue
            values = [r['methods'][name][split] for r in all_runs]
            summary['aggregate'][name][split]={k:{'mean':float(np.mean([x[k] for x in values])),
                'sd':float(np.std([x[k] for x in values],ddof=1)) if len(values)>1 else 0.0}
                for k in values[0]}
    summary['paired_comparisons']={}
    for name in ['neural','hand_fixed','random_search','blind_mutation','no_rollback']:
        delta = [r['methods']['rsi']['test']['success']-r['methods'][name]['test']['success'] for r in all_runs]
        summary['paired_comparisons'][name]={'per_seed_success_delta':delta,
              'mean':float(np.mean(delta)), 'seed_bootstrap_95_interval':bootstrap(delta)}
    write_json(out/'summary.json', summary)
    write_json(out/'done.json',{'elapsed_seconds':summary['elapsed_seconds'],'completed':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results/reproduced')
    parser.add_argument('--seeds',type=int,default=5)
    parser.add_argument('--rounds',type=int,default=12)
    parser.add_argument('--train-maps',type=int,default=220)
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--val-maps',type=int,default=60)
    parser.add_argument('--test-maps',type=int,default=120)
    args=parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.seeds < 1 or min(args.val_maps,args.test_maps)<2:
        parser.error('rounds must be 1..100; seeds >=1; evaluation map counts >=2')
    run(args)
