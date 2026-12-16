import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
path=root/'runs'/'baseline'/'status.json'
if not path.exists():
    print('Formal campaign has not been launched.'); raise SystemExit(0)
s=json.loads(path.read_text())
print(json.dumps({k:v for k,v in s.items() if k!='progress'},indent=2,ensure_ascii=False))
for run in sorted((root/'runs'/'baseline').glob('seed*')):
    progress=run/'progress.json'
    if progress.exists():
        x=json.loads(progress.read_text())
        print(run.name,json.dumps({k:x.get(k) for k in ('step','updates','epsilon','elapsed_seconds','last_update')},ensure_ascii=False))
    evals=sorted(run.glob('eval_*.json'))
    if evals:
        x=json.loads(evals[-1].read_text())
        print('latest evaluation',evals[-1].name,{k:x[k] for k in ('step','success_count','episode_count','mean_max_x','mean_raw_return')})
