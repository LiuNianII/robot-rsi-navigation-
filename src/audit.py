"""Audit stored feedback, rollback, and summary without importing PyTorch."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',default='results/reference')
    root=Path(p.parse_args().results)
    summary=read(root/'summary.json');manifest=read(root/'manifest.json')
    source=Path(__file__).with_name('robot_rsi.py')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['source_sha256'],'source changed since run'
    count=accepted=0
    for run in summary['runs']:
        directory=root/f"seed_{run['seed']}"
        assert (directory/'policy.pt').is_file(),'missing frozen policy'
        if (root/'confirmation.json').exists():
            hashes=read(root/'confirmation.json')['policy_sha256']
            assert hashlib.sha256((directory/'policy.pt').read_bytes()).hexdigest()==hashes[str(run['seed'])]
        for method in ['rsi','random_search','blind_mutation','no_rollback']:
            history=read(directory/(method+'_history.json'))
            assert len(history)==manifest['args']['rounds']+1
            for before,after in zip(history,history[1:]):
                count+=1
                assert before['config']==after['parent_config']
                if after['accepted']:
                    accepted+=1
                    assert after['config']==after['candidate_config']
                    if method!='no_rollback':
                        assert after['paired_gain_lower_bound']>0.001
                        assert after['candidate_metrics']['success']>=before['metrics']['success']
                else:
                    assert after['config']==before['config']
                    assert after['metrics']==before['metrics']
            assert history[-1]['config']==run['methods'][method]['config']
        for name,row in run['methods'].items():
            path=directory/(name+'_test_episodes.json')
            if path.exists():
                episodes=read(path)
                assert abs(mean(x['success'] for x in episodes)-row['test']['success'])<1e-12
    print(json.dumps({'ok':True,'audited_candidate_rounds':count,'accepted_rounds_all_search_methods':accepted,
                      'policy_and_source_files_available':True},indent=2))

if __name__=='__main__':main()
