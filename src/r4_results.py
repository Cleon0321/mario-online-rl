"""Validate the complete panel before counting wins or transferring data."""
from collections import Counter
import json
import statistics
from .r4 import config, digest, panel, read, schedule, write


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_panel(path, cfg, label, ckpt, final):
    report = read(path/label/'results.json')
    require(report and report['checkpoint'] == ckpt, str(path/label))
    e = cfg['evaluation']
    modes = e['final_modes'] if final else e['dev_modes']
    tasks = e['final_tasks'] if final else cfg['train_levels']
    expected = {(t, m, *p) for t in tasks for m in modes for p in panel(cfg, final)}
    counts = {m: {t:0 for t in tasks} for m in modes}
    for r in report['episodes']:
        t, m = r['task'], r['mode']
        expected.remove((t, m, r['seed'], r['offset'], r['reset_frames']))
        name = '%s-%s-%d-%d.mp4' % (m, t, r['seed'], r['offset'])
        video = path/label/name
        require(name == r['video'] and video.stat().st_size>100, '录像缺失 '+str(video))
        require(sum(r['action_counts']) == r['decision_steps'] == sum(r['level_steps'].values()) and
                r['end_reason'] != 'stall' and len(r['action_counts']) == 8, '动作或结束记录不一致')
        if t == 'continuous':
            route = cfg['continuous']['ordered_path']
            won = (r['end_reason']=='world_clear' and r['clears']==route[:-1] and
                   [x[2:] for x in r['level_changes']]==[list(z) for z in zip(route, route[1:])] and
                   '2-1' not in r['level_steps'])
        else:
            won = r['end_reason']=='flag_get' and r['flag_get'] and not r['level_changes']
        require(won == r['success'], '通关判定冲突')
        counts[m][t] += int(won)
    require(not expected and counts==report['counts'], '开局表或成绩不完整')
    return report


def verify_job(path, cfg, job, final=False):
    b, e = cfg['base'], cfg['evaluation']
    state, run = read(path/'progress.json'), read(path/'run.json')
    require(run['job']==job and run['seed']==cfg['training_seed'], '组别或训练种子不一致')
    require(state['step']==b['total_steps']==sum(state['levels'].values()) and
            state['updates']==b['total_steps']*b['epochs']//b['batch_size'], '训练预算不符')
    require(read(path/'train.exit.json')==0, '训练退出异常 '+job['id'])
    lines = (path/'metrics.jsonl').read_text().splitlines()
    require(len(lines)==b['rollouts'], '训练日志不完整')
    for i,(line,tasks) in enumerate(zip(lines,schedule(cfg, job)), 1):
        row = json.loads(line)
        require(row['rollout']==i and tuple(row['schedule'])==tasks and
                sum(row['levels'].values())==b['num_envs']*b['rollout_steps'], '课程分配不符')
    checks = []
    for index in range(e['dev_rollout_period'], b['rollouts']+1, e['dev_rollout_period']):
        name = 'round-%04d.pt'%index
        ckpt = dict(rollout=index, file=name, sha256=digest(path/name))
        dev = verify_panel(path, cfg, 'dev-%04d'%index, ckpt, False)
        nums = dev['counts']['argmax'].values()
        checks.append(((sum(nums),min(nums),-index), ckpt))
    pair = dict(last=checks[-1][1], best=max(checks)[1])
    require(pair==read(path/'trained.json'), '权重选择或哈希异常')
    if final:
        require(read(path/'final.exit.json')==0 and read(path/'completion.json')['locked']==pair, '终测退出异常')
        for label in e['weights']:
            verify_panel(path, cfg, label, pair[label], True)
    return pair


def verify(root, smoke=False):
    cfg = config(smoke)
    require(cfg==read(root/'config.json'), '实验版本不符')
    locked = {j['id']:verify_job(root/j['id'], cfg, j, True) for j in cfg['jobs']}
    require(locked==read(root/'locked.json'), '冻结记录不符')
    e, b = cfg['evaluation'], cfg['base']
    per_job = (len(panel(cfg,False))*len(cfg['train_levels'])*(b['rollouts']//e['dev_rollout_period'])+
               len(panel(cfg,True))*len(e['final_tasks'])*len(e['weights'])*len(e['final_modes']))
    return len(locked)*per_job


def summarize(root):
    cfg = read(root/'config.json')
    train = cfg['train_levels']
    cut = cfg['screening']
    seen = {p[2] for p in panel(cfg,False)}
    main, tables = {}, {}
    for job in cfg['jobs']:
        name = job['id']
        folder = root/name
        table = {}
        for label in cfg['evaluation']['weights']:
            data = read(folder/label/'results.json')
            for mode, counts in data['counts'].items():
                rows = [r for r in data['episodes'] if r['mode']==mode]
                if label=='last' and mode=='argmax':
                    main[name] = {(r['task'], r['reset_frames']):r['success'] for r in rows if r['task'] in train}
                route = [r for r in rows if r['task']=='continuous']
                wins = [counts[t] for t in train]
                table[label+'_'+mode] = dict(counts=counts, total=sum(wins), worst=min(wins),
                    levels_sufficient=sum(n>=cut['sufficient_level_wins_of_30'] for n in wins),
                    continuous_candidate=counts['continuous']>=cut['continuous_candidate_wins_of_30'],
                    reached={t:sum(t in r['level_steps'] for r in route) for t in train},
                    cleared={t:sum(t in r['clears'] for r in route) for t in train},
                    unseen_openings={t:sum(r['success'] for r in rows if r['task']==t and r['reset_frames'] not in seen)
                                      for t in counts},
                    max_x_quartiles={t:statistics.quantiles([r['max_x'] for r in rows if r['task']==t],n=4)
                                     for t in counts if t!='continuous'},
                    ends={t:Counter(r['end_reason'] for r in rows if r['task']==t) for t in counts})
        tables[name] = table
    contrasts = {}
    for x,y in ('CB','DB','EB','FE','GD','GF','HB','BA'):
        pairs = Counter(('1' if w else '0')+('1' if main[y][k] else '0') for k,w in main[x].items())
        gain = pairs['10']-pairs['01']
        delta = {t: tables[x]['last_argmax']['counts'][t]-tables[y]['last_argmax']['counts'][t] for t in train}
        contrasts[x+'-'+y] = dict(both=pairs['11'], only_first=pairs['10'], only_second=pairs['01'],
            neither=pairs['00'], gain=gain, by_level=delta, repeat_candidate=(
                gain>=cut['contrast_min_gain_wins_of_120'] and min(delta.values())>=-cut['max_allowed_single_level_loss_of_30']))
    result = dict(groups=tables, contrasts=contrasts)
    write(root/'summary.json',result)
    return result
