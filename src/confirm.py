"""A fresh-map confirmation after the reference search and all selections.

Run once after freezing configs. This never changes policy or harness settings.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import hashlib
import time
import numpy as np
import torch
from robot_rsi import (Harness,Policy,distances,evaluate,logit_cache,observation,
                       worlds,write_json,bootstrap)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',default='results/reference')
    p.add_argument('--maps',type=int,default=120)
    args=p.parse_args()
    torch.set_num_threads(1)
    root=Path(args.reference)
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    runs=[]
    hashes={}
    for run in summary['runs']:
        seed=run['seed'];directory=root/f'seed_{seed}'
        model=Policy()
        model.load_state_dict(torch.load(directory/'policy.pt',weights_only=True,map_location='cpu'))
        model.eval()
        maps=worlds(60000+seed,args.maps)
        cache=logit_cache(model,maps)
        result={'seed':seed,'map_seed':60000+seed,'methods':{}}
        for name,row in run['methods'].items():
            if name.startswith('minus_'):
                continue
            metrics,episodes=evaluate(maps,cache,Harness(**row['config']))
            result['methods'][name]=metrics
            write_json(directory/(name+'_confirm_episodes.json'),episodes)
        total=correct=0
        for world,z in zip(maps,cache):
            d=distances(world.grid,world.goal)
            for pos in d:
                if pos==world.goal:
                    continue
                # Any optimal action is correct; ties should not penalize predictions.
                a=int(z[pos].argmax());dr,dc=((-1,0),(0,1),(1,0),(0,-1))[a]
                correct+=int(d.get((pos[0]+dr,pos[1]+dc),9999)==d[pos]-1)
                total+=1
        result['heldout_optimal_action_accuracy']=correct/total
        result['heldout_states']=total
        hashes[str(seed)]=hashlib.sha256((directory/'policy.pt').read_bytes()).hexdigest()
        runs.append(result)
    out={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
         'maps_per_seed':args.maps,'map_seed_rule':'60000+seed',
         'policy_sha256':hashes,'runs':runs,'aggregate':{},
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for method in runs[0]['methods']:
        out['aggregate'][method]={k:float(np.mean([r['methods'][method][k] for r in runs]))
                                    for k in runs[0]['methods'][method]}
    delta=[r['methods']['rsi']['success']-r['methods']['random_search']['success'] for r in runs]
    out['rsi_minus_random_success']={'per_seed':delta,'mean':float(np.mean(delta)),
                                    'seed_bootstrap_95_interval':bootstrap(delta)}
    write_json(root/'confirmation.json',out)
    print(json.dumps({'confirm_success':{k:v['success'] for k,v in out['aggregate'].items()},
        'heldout_action_accuracy':[r['heldout_optimal_action_accuracy'] for r in runs]},indent=2))

if __name__=='__main__': main()
