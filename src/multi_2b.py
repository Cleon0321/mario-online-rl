"""The eight independent 1-2 runs and their read-only, compact progress feed."""
from copy import deepcopy
import json
import time

from .gate2b_monitor import root_id
from .live import ROOT, RUNS, dump


def configurations():
    base = json.loads((ROOT / 'configs/gate2b_dqn.json').read_text())
    legacy = json.loads((ROOT / 'configs/gate1b_dqn.json').read_text())
    for i in range(8):
        cfg = deepcopy(base)
        # Both 15 and 30 episodes divide evenly across five evaluation workers.
        cfg['eval_workers'] = 5
        group = 'A%d' % (i % 4)
        if i % 2:
            cfg['actions'].append(['down'])
        if i % 4 >= 2:
            cfg['flag_bonus_raw'] = 500
        if i >= 4:
            del cfg['noisy_net'], cfg['sigma_init']
            for key in ('epsilon_steps', 'epsilon_end'):
                cfg[key] = legacy[key]
        if i:
            strategy = 'noise' if i < 4 else 'eps'
            cfg['tag'] = 'g2b_%s_%s' % (strategy, group.lower())
            cfg['phase'] = '1-2 · %s · %s DQN' % (group, 'NoisyNet' if i < 4 else 'ε-greedy')
            cfg['end_note'] = cfg['phase'] + ' · 训练与终测完成'
        yield cfg


def run_name(cfg):
    return 'exp_%s_seed%d' % (cfg['tag'], cfg['seed'])


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def snapshot(root=RUNS, *, warp=False):
    now = time.time()
    session = read(root / ('warp' if warp else 'multi2b') / 'state.json')
    if warp:
        from .warp import configurations as warp_configs, DESIGNS
    rows = []
    for i, cfg in enumerate(warp_configs() if warp else configurations()):
        name = run_name(cfg)
        meta = session.get('jobs', {}).get(name, {})
        folder = root / name
        data = read(folder / 'progress.json')
        if data.get('name') != name:
            data = {}
        status = data.get('status', '启动中' if meta else '待启动')
        note = data.get('note', '')
        if meta.get('exit') not in (None, 0):
            status, note = '异常', '退出码 %d · 查看 %s.log' % (meta['exit'], name)
        elif status in ('运行中', '启动中') and now - data.get('time', session.get('started', now)) > 90:
            status = '更新超时'
        results = {}
        for item in data.get('evaluations', []):
            key = 'dev' if item['label'].startswith('dev_') else item['label']
            if key in ('dev', 'best', 'last'):
                results[key] = {k: item.get(k) for k in
                                ('step', 'wins', 'n', 'x', 'timeout', 'wall', 'pipe_down', 'level_changes')}
                if warp:
                    results[key].update(warps=item['warps'], warp=item['warp'])
        latest = data.get('latest', {})
        rows.append(dict(slot=i, name=name, gpu=meta.get('gpu'), group='A%d' % (i % 4),
                         mode='NoisyNet' if cfg.get('noisy_net') else 'ε-greedy',
                         actions=len(cfg['actions']), bonus=cfg['flag_bonus_raw'],
                         status=status, note=note, step=data.get('step', 0), total=cfg['total_steps'],
                         updated=data.get('time'), speed=data.get('speed') if data.get('updates') else None,
                         eta=data.get('eta') if data.get('updates') else None,
                         flags=data.get('train_flags'), first=data.get('first_flag'),
                         q=latest.get('q_mean'), td=latest.get('td_loss'), gpu_mib=data.get('gpu_mib'),
                         results=results, live=(folder / 'live.html').is_file()))
        if warp:
            rows[-1].update(group=cfg['warp']['variant'], design=DESIGNS[i % 4],
                            training=data.get('train_warp', {}), first_warp=data.get('first_warp'))
    result = dict(time=now, root_id=root_id(root), rows=rows, started=session.get('started'))
    if warp:
        checks = sorted(root.glob('exp_checkwarp_*_seed0/progress.json'))
        check = read(checks[-1]) if checks else {}
        result.update(study='warp', smoke={k: check.get(k) for k in ('step','total','status','name')})
    return result


def page(frozen=None, *, warp=False):
    template = (ROOT / 'scripts/multi.html').read_text()
    template = template.replace('/*WARP*/false', dump(warp))
    return template.replace('/*SNAPSHOT*/null', dump(frozen).replace('<', r'\u003c'))
