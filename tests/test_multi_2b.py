import json
import time
from types import SimpleNamespace

import pytest

from scripts import run_multi
from src.multi_2b import configurations, run_name, snapshot, page
from src.train_dqn_v2 import exploration
from start import gate2b_config, trial_config


def test_matrix_protocol():
    configs = list(configurations())
    assert len(configs) == len(set(map(run_name, configs))) == 8
    assert sum(c['total_steps'] for c in configs) == 16_000_000
    assert configs[0] == dict(gate2b_config(), eval_workers=5)
    for i, cfg in enumerate(configs):
        ppo = trial_config('A%d' % (i % 4), 0)
        for k in ('seed', 'env_id', 'actions', 'flag_bonus_raw', 'reward_scale', 'extra_death_penalty_raw',
                  'stall_steps', 'total_steps', 'dev_n', 'test_seed0', 'test_n', 'track_level'):
            assert cfg[k] == ppo[k]
        assert cfg['isolated'] and cfg['record_all'] and not cfg['icm']
        assert cfg['num_envs'] == cfg['train_every'] == 4
        if i < 4:
            assert exploration(cfg) == .5 and 'epsilon_steps' not in cfg
        else:
            assert exploration(cfg) is None and 'sigma_init' not in cfg
            assert cfg['epsilon_steps'] == 200000 and cfg['epsilon_end'] == .05
            different = {'tag', 'end_note', 'phase', 'noisy_net', 'epsilon_end', 'epsilon_steps', 'sigma_init'}
            ref = configs[i - 4]
            assert {k for k in cfg.keys() | ref.keys() if cfg.get(k) != ref.get(k)} == different


@pytest.mark.parametrize('mask', ['', '0,1', '0,1,2,3,4,5,6,6', '0,1,2,3,4,5,6,-1'])
def test_bad_masks_are_not_expanded(mask):
    with pytest.raises(SystemExit):
        run_multi.devices(mask)


@pytest.mark.parametrize('mask', [None, '', '4,5,6', '4,5,6,6', '0,1,2,3,4,5,6,7'])
def test_dual_mode_requires_four_explicit_gpus(mask):
    with pytest.raises(SystemExit):
        run_multi.devices(mask, '2')


@pytest.mark.parametrize('order,per_gpu', [('5,3,4,2,6,0,7,1', '1'), ('4,5,6,7', '2')])
def test_launch_and_exit_tracking(tmp_path, monkeypatch, order, per_gpu):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', order)
    monkeypatch.setenv('MARIO_JOBS_PER_GPU', per_gpu)
    def probe(cmd, **kw):
        assert int(cmd[-1]) == len(order.split(','))
        assert kw['env']['CUDA_VISIBLE_DEVICES'] == order
    monkeypatch.setattr(run_multi.subprocess, 'run', probe)
    worker_masks = []
    def spawn(cmd, **kw):
        mask = kw['env']['CUDA_VISIBLE_DEVICES']
        worker_masks.append(mask)
        assert cmd[-2] == 'src.train_dqn_v2'
        index = len(worker_masks)
        return SimpleNamespace(pid=1000 + index, poll=lambda: 1 if index == 2 else 0)
    monkeypatch.setattr(run_multi.subprocess, 'Popen', spawn)
    run_multi.prepare(tmp_path)
    with pytest.raises(SystemExit):
        run_multi.prepare(tmp_path)
    assert run_multi.supervise(tmp_path / 'multi2b') == 1
    assert worker_masks == order.split(',') * int(per_gpu)
    assert [row['gpu'] for row in snapshot(tmp_path)['rows']] == worker_masks
    assert snapshot(tmp_path)['rows'][1]['status'] == '异常'
    assert len(list((tmp_path / 'multi2b').glob('*.log'))) == 8


def test_monitor_isolation(tmp_path):
    start = snapshot(tmp_path)
    assert all(row['status'] == '待启动' and row['step'] == 0 for row in start['rows'])
    name = start['rows'][0]['name']
    folder = tmp_path / name
    folder.mkdir()
    with pytest.raises(SystemExit):
        run_multi.prepare(tmp_path)
    assert not (tmp_path / 'multi2b').exists()
    data = dict(name=name, status='运行中', step=200000, time=time.time() - 100, train_flags=70,
                note='</script>', evaluations=[dict(label='dev_000200000', n=15, wins=2),
                                               dict(label='last', n=30, wins=4)])
    (folder / 'progress.json').write_text(json.dumps(data))
    current = snapshot(tmp_path)
    row = current['rows'][0]
    assert row['status'] == '更新超时' and row['flags'] == 70
    assert row['results']['dev']['wins'] == 2 and row['results']['last']['wins'] == 4
    assert current['rows'][1]['results'] == {}
    assert r'\u003c/script>' in page(current)
