"""Run output, checkpoint selection and native-reward evaluation."""
from collections import Counter
import distutils.version
import time
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from .tb_writer import SummaryWriter
from .dqn import model_hash
from .evaluation import GreedyPool, serial, route_hint
from .live import Live,RUNS,ROOT,atomic,dump
from .train import atomic_save
from .warp import counts as count_warps, selection, TARGETS



class BudgetExpired(Exception):
    pass


def seed_all(cfg):
    seed=cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable, training aborted')
    torch.backends.cudnn.benchmark=True


class Run:
    def __init__(self,cfg):
        self.cfg=cfg
        self.path=RUNS/('exp_%s_seed%d'%(cfg['tag'],cfg['seed']))
        self.path.mkdir(parents=True)
        atomic(self.path/'config.json',dump(cfg))
        shutil.copytree(ROOT/'src',self.path/'source'/'src',ignore=shutil.ignore_patterns('__pycache__'))
        self.live=Live(self.path,cfg['phase'],cfg['total_steps'],note='初始化环境和随机权重',
                       group=cfg.get('monitor_group'),isolated=cfg.get('isolated',False))
        if cfg.get("course"):
            self.live.history_limit=32  # All steps remain in events.jsonl and TensorBoard.
        self.tb=SummaryWriter(str(self.path/'tb'),flush_secs=5)
        self.lastbeat=0
        self.best=None
        self.updates=self.step=self.frames=self.flags=self.episodes=0
        self.first_flag=None
        self.level_exits=0
        self.warp_counts=Counter()
        self.r3_counts=Counter()
        self.first_targets={}
        self.first_warp=None
        self.actions=Counter()
        self.started=time.monotonic()
        self.eval_pool=None
        self.live.pulse(updates=0,train_flags=0)

    def prepare_evaluation(self):
        if self.cfg.get('eval_workers',1)>1 and self.eval_pool is None:
            self.eval_pool=GreedyPool(self.cfg,self.path)

    def init(self,model):
        self.initial=model_hash(model)
        self.live.log('initial',sha256=self.initial,device=torch.cuda.get_device_name(),config=self.cfg)
        atomic(self.path/'initial.json',dump(dict(initial_hash=self.initial,device=torch.cuda.get_device_name())))

    def beat(self,note,step=None,force=False,**kw):
        if self.cfg.get('stop_at') and time.time()>=self.cfg['stop_at']:
            raise BudgetExpired()
        now=time.monotonic()
        if force or now-self.lastbeat>=4:
            self.live.pulse(note=note,step=max(self.live.data['step'],self.step if step is None else step),
                            updates=self.updates,train_flags=self.flags,**kw)
            self.lastbeat=now

    def record(self,eps,stats,timing,speed,metrics):
        successes=[e for e in eps if e.get('normal_flag_get',e['flag_get'])]
        self.flags+=len(successes)
        if self.cfg.get('track_level'):
            if successes and self.first_flag is None:
                self.first_flag=min(e.get('decision_at',self.step) for e in successes)
            self.level_exits+=sum(bool(e['level_changes']) for e in eps)
            self.live.data.update(first_flag=self.first_flag,train_exits=self.level_exits)
        if self.cfg.get('warp'):
            self.warp_counts.update(count_warps(eps))
            if self.first_warp is None:
                self.first_warp=min((e['decision_at'] for e in eps if e['warp']['target']),default=None)
            self.live.data.update(train_warp=dict(self.warp_counts),first_warp=self.first_warp)
            stats.update(warps=self.warp_counts['warps'])
            if self.cfg.get('r3_id'):
                from .r3 import aggregate
                self.r3_counts.update(aggregate(eps))
                for ep in eps:
                    target=ep['warp']['target']
                    if target:
                        self.first_targets.setdefault(target,ep['decision_at'])
                self.live.data.update(r3=dict(self.r3_counts),first_targets=self.first_targets,
                                      goal=self.cfg['warp']['goal'])
        self.episodes+=len(eps)
        for e in eps:
            self.live.log('episode',recorded_at=self.step,**e)
        row=dict(step=self.step,updates=self.updates,frames=self.frames,episodes=self.episodes,
                 flags=self.flags,ends=Counter(e['end_reason'] for e in eps),timing=timing,
                 action_counts=self.actions.copy(),**stats)
        if eps:
            row.update(x=float(np.mean([e['max_x'] for e in eps])),
                       raw=float(np.mean([e['episode_raw_reward'] for e in eps])))
            self.live.point(row)
        else:
            self.live.log('update',**row)
        for key,value in row.items():
            if isinstance(value,(int,float)):
                self.tb.add_scalar('train/'+key,value,self.step)
        self.tb.add_scalar('speed/decisions_per_second',speed,self.step)
        if self.cfg.get('noisy_net') or self.cfg.get('resident_replay'):
            self.live.data.update(latest=row)
        self.beat('在线采样与参数更新' if self.updates else '在线预填经验池',force=True,speed=speed,metrics=metrics)
        print(dump(row),flush=True)

    def checkpoint(self,model,opt):
        payload=dict(model=model.state_dict(),model_hash=model_hash(model),step=self.step,config=self.cfg,
                     initial_hash=self.initial,updates=self.updates)
        atomic_save(self.path/'last.pt',payload)
        if self.cfg.get('monitor_group') or self.cfg.get('save_periodic'):
            atomic_save(self.path/('policy_%09d.pt'%self.step),payload)
        if self.cfg['algorithm']=='ppo':
            atomic_save(self.path/'optimizer.pt',dict(optimizer=opt.state_dict(),step=self.step))
        return payload['model_hash']

    @torch.no_grad()
    def evaluate(self,model,label,n,seed0,sample=False):
        training=model.training
        model.eval()
        cfg=self.cfg
        video=label+'.mp4'
        policy_hash=model_hash(model)
        start=time.monotonic()
        parallel=self.eval_pool is not None and not sample
        try:
            if parallel:
                results,actions=self.eval_pool.evaluate(model,label,n,seed0,self.beat)
            else:
                results,actions=serial(model,cfg,self.path,label,n,seed0,sample,self.beat)
        finally:
            model.train(training)
        assert policy_hash==model_hash(model)
        counts=Counter()
        for result in results:
            counts.update(result['action_counts'])
        dist={'+'.join(name):counts[i]/sum(counts.values()) for i,name in enumerate(actions)}
        ends=Counter(e['end_reason'] for e in results)
        row=dict(label=label,n=n,wins=ends['flag_get'],x=float(np.mean([e['max_x'] for e in results])),
                 elapsed_s=time.monotonic()-start,workers=cfg['eval_workers'] if parallel else 1,
                 raw=float(np.mean([e['raw_return'] for e in results])),death=ends['death'],
                 timeout=ends['game_timeout'],video=video,step=self.step,action_dist=dist,end_reason=ends)
        if cfg.get('track_level'):
            row.update(wins=sum(e['normal_flag_get'] for e in results),
                       native_flags=sum(e['flag_get'] for e in results),
                       selection_raw=float(np.mean([e['level_raw'] for e in results])),
                       level_changes=sum(bool(e['level_changes']) for e in results),
                       missing=sum(e['level_missing'] for e in results),
                       targets=Counter(e['route']['target'] for e in results if e['route']['target']),
                       review=[dict(video=e['video'],changes=e['level_changes'],down=e['route']['pipe_down'])
                               for e in results if e['level_changes'] or e['level_missing'] or e['route']['pipe_down']])
            for metric in ('roof','drop','pipe_down','wall'):
                row[metric]=sum(e['route'][metric] for e in results)
        if cfg.get('record_all'):
            row['clips']=[dict(video=e['video'],hint=e['route_hint'],x=e['max_x']) for e in results]
            row['video']=next((e['video'] for e in results if e.get('normal_flag_get',e['flag_get'])),video)
        if cfg.get('warp'):
            totals=count_warps(results)
            row.update(warps=totals['warps'],warp=totals,targets={k:totals[k] for k in TARGETS})
            if cfg.get('r3_id'):
                from .r3 import aggregate
                detail=aggregate(results)
                row.update(goal_hits=detail['goal_hits'],r3=dict(detail),goal=cfg['warp']['goal'])
                self.tb.add_scalar('eval_argmax/goal_hits',row['goal_hits'],self.step)
            for clip,e in zip(row['clips'],results):
                if e['warp']['target']:
                    clip['hint']='跳关至 '+e['warp']['target']
            row['video']=next((e['video'] for e in results if e['warp'].get('goal_hit',e['warp']['target'])),row['video'])
            self.tb.add_scalar('eval_argmax/warps',row['warps'],self.step)
        atomic(self.path/(label+'.json'),dump(dict(summary=row,episodes=results,model_hash=policy_hash,
                                                   stall_steps=None,mode='sample' if sample else 'argmax')))
        self.live.evaluated(row)
        for k in ('x','raw','wins'):
            self.tb.add_scalar(('eval_sample/' if sample else 'eval_argmax/')+k,row[k],self.step)
        return row

    def dev(self,model,opt):
        self.checkpoint(model,opt)
        self.beat('正在进行独立评估',force=True)
        row=self.evaluate(model,'dev_%09d'%self.step,self.cfg['dev_n'],10000)
        key=selection(row)
        if self.best is None or key>self.best:
            self.best=key
            atomic_save(self.path/'best.pt',torch.load(str(self.path/'last.pt'),map_location='cpu'))
        if self.cfg.get('sample_eval'):
            self.evaluate(model,'sample_%09d'%self.step,self.cfg['dev_n'],10000,True)
        return row

    def complete(self,model,benchmark):
        final=model_hash(model)
        if self.initial==final or not self.updates:
            raise AssertionError('parameters did not update')
        self.live.log('benchmark',**benchmark)
        atomic(self.path/'benchmark.json',dump(benchmark))
        original_step=self.step
        for label in ['best','last']:
            ckpt=torch.load(str(self.path/(label+'.pt')),map_location='cpu')
            model.load_state_dict(ckpt['model'])
            self.step=ckpt['step']
            assert model_hash(model)==ckpt['model_hash']
            self.evaluate(model,label,self.cfg['test_n'],self.cfg.get('test_seed0',20000))
            if self.cfg.get('sample_eval'):
                self.evaluate(model,label+'_sample',self.cfg['test_n'],self.cfg.get('test_seed0',20000),True)
        self.step=original_step
        self.live.pulse(step=self.step,initial_hash=self.initial,final_hash=final,
                        benchmark=benchmark,speed=benchmark['decisions_per_second'])
        self.live.finish('已完成',self.cfg['end_note'])

    def close(self):
        if self.eval_pool is not None:
            self.eval_pool.close()
        self.tb.close()
