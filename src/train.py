"""Run a reproducible online DQN experiment, evaluation, and episode-boundary resume."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import importlib.metadata
import numpy as np
import torch
import imageio.v2 as imageio
import distutils.version  # PyTorch 1.10 expects this submodule on Python 3.8
from torch.utils.tensorboard import SummaryWriter
from .dqn import QNetwork, Replay, learn, model_hash
from .mario_env import MarioEnv


def json_write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(str(tmp), str(path))


def event(path, value):
    value = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **value)
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
    if value.get('type') != 'episode':
        print(json.dumps(value, ensure_ascii=False), flush=True)


def atomic_save(path, obj):
    path = Path(path); tmp = path.with_suffix('.tmp')
    # Large NumPy replay arrays need protocol 4. Policy and optimizer files
    # use protocol 2 so torch.load's weights-only reader can open them.
    torch.save(obj, str(tmp), pickle_protocol=4 if "replay" in obj else 2)
    os.replace(str(tmp), str(path))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_resume_source(saved_source, current_source, checkpoint, migration=None):
    """Keep strict source checks; an audited manifest permits one exact repair."""
    if saved_source == current_source:
        return None
    if migration is None:
        raise ValueError('Resume source differs from checkpoint; audit before migration')
    record = json.loads(Path(migration).read_text())
    if (record.get('kind') != 'checkpoint_serialization_v1'
            or record.get('from_source_sha256') != saved_source
            or record.get('to_source_sha256') != current_source
            or record.get('checkpoint_sha256') != file_sha256(checkpoint)):
        raise ValueError('Resume migration does not match checkpoint and both source versions')
    return dict(manifest=str(Path(migration).resolve()), manifest_sha256=file_sha256(migration),
                checkpoint=str(Path(checkpoint).resolve()), **record)


def choose(model, obs, device):
    with torch.no_grad():
        return int(model(torch.as_tensor(obs[None], device=device)).argmax(1).item())


def evaluate(model, config, seeds, device, video=None, random_policy=False):
    model.eval(); results = []
    for j, seed in enumerate(seeds):
        env = MarioEnv(config, seed)
        rng = np.random.default_rng(seed)
        for evaluation_episode in range(config.get('eval_episodes_per_seed', 3)):
            obs = env.reset(); total = scaled = 0.; steps = frames = 0
            writer = imageio.get_writer(str(video), fps=60/config['frame_skip'],
                                       codec='libx264', macro_block_size=1) if video and j == 0 and evaluation_episode == 0 else None
            try:
                if writer: writer.append_data(env.rgb_frame())
                while True:
                    action = int(rng.integers(env.action_space.n)) if random_policy else choose(model,obs,device)
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1; total += info['raw_reward']; scaled += reward
                    frames += info['frames_executed']
                    if writer: writer.append_data(env.rgb_frame())
                    if terminated or truncated: break
                results.append(dict(seed=seed, evaluation_episode=evaluation_episode, raw_return=total, scaled_return=scaled,
                                    decision_steps=steps, raw_env_steps=frames, reset_frames=env.reset_frames,
                                    max_x=int(info['max_x']), flag_get=bool(info.get('flag_get',False)),
                                    terminated=terminated, truncated=truncated, end_reason=info['end_reason']))
            finally:
                if writer: writer.close()
        env.close()
    model.train()
    return dict(policy='uniform_random' if random_policy else 'network_greedy', episodes=results,
                success_count=sum(r['flag_get'] for r in results), episode_count=len(results),
                success_rate=float(np.mean([r['flag_get'] for r in results])),
                mean_raw_return=float(np.mean([r['raw_return'] for r in results])),
                mean_max_x=float(np.mean([r['max_x'] for r in results])))


def budget_evaluations(config, step):
    """Development screening never reads the independent final evaluation seeds."""
    evaluations = []
    if config.get('evaluate_at_budget', False):
        evaluations.append(('budget_development_%09d' % step, config['eval_seeds']))
    if step >= config.get('final_eval_min_steps', 0):
        evaluations.append(('final_budget', config['final_eval_seeds']))
    return evaluations


def run(args):
    config = json.loads(Path(args.config).read_text())
    if args.total_steps is not None: config['total_steps'] = args.total_steps
    run_dir = Path(args.run_dir).resolve(); run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir/'events.jsonl'
    torch.set_num_threads(config['torch_threads'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; refusing an unnoticed CPU fallback')
    device = torch.device('cuda:0')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    probe = MarioEnv(config,args.seed)
    n_actions = probe.action_space.n
    probe.close()
    online, target = QNetwork(n_actions).to(device), QNetwork(n_actions).to(device)
    target.load_state_dict(online.state_dict()); target.requires_grad_(False); target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=config['learning_rate'])
    replay = Replay(config['replay_capacity'])
    step = updates = episode = total_frames = 0
    last_eval = last_checkpoint = 0
    initial_hash = model_hash(online)
    best_score = (-1., -float('inf'))
    previous_elapsed = 0.
    source_migrations = []
    packages = {name:importlib.metadata.version(name) for name in
                ['torch','numpy','gym','gym-super-mario-bros','nes-py','opencv-python','imageio','imageio-ffmpeg']}
    source = {str(p.relative_to(Path(__file__).resolve().parent.parent)):
              hashlib.sha256(p.read_bytes()).hexdigest()
              for p in Path(__file__).resolve().parent.glob('*.py')}
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu')
        old_config = copy.deepcopy(saved['config']); new_config = copy.deepcopy(config)
        for key in ('total_steps','wall_hours'):
            old_config.pop(key); new_config.pop(key)
        if old_config != new_config or args.seed != saved['seed']:
            raise ValueError('Resume configuration or seed differs from saved experiment')
        migration = validate_resume_source(saved['source_sha256'], source, args.resume,
                                           args.resume_migration)
        source_migrations = list(saved.get('source_migrations', []))
        online.load_state_dict(saved['online']); target.load_state_dict(saved['target'])
        optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value): state[key] = value.to(device)
        replay.load_state_dict(saved['replay'])
        step, updates, episode, total_frames = [saved[k] for k in ('step','updates','episode','total_frames')]
        last_eval, last_checkpoint = saved['last_eval'], saved['last_checkpoint']
        rng.bit_generator.state = saved['rng']; random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        initial_hash, best_score = saved['initial_hash'], saved['best_score']
        previous_elapsed = saved['elapsed_seconds']
        del saved
        if migration is not None:
            source_migrations.append(migration)
            event(log, dict(type='source_migration', step=step, **migration))
        event(log, dict(type='resumed', step=step, updates=updates, replay_size=replay.size,
                        checkpoint=str(Path(args.resume).resolve()), model_sha256=model_hash(online)))
    elif (run_dir/'config.json').exists():
        raise FileExistsError('Existing run directory; use --resume or a new name')
    json_write(run_dir/'config.json',dict(config,seed=args.seed))
    json_write(run_dir/'runtime.json',dict(pid=os.getpid(), command=sys.argv, python=sys.executable,
               cwd=os.getcwd(), device=torch.cuda.get_device_name(0),
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), packages=packages,
               source_sha256=source, method='online DQN from random initialization; fresh interaction replay',
               initialization_sha256=initial_hash, seed=args.seed))
    writer = SummaryWriter(str(run_dir/'tensorboard'), purge_step=step if args.resume else None)
    start = time.monotonic(); stopping = [False]
    def stop_handler(signum, frame): stopping[0] = True
    signal.signal(signal.SIGTERM,stop_handler); signal.signal(signal.SIGINT,stop_handler)
    def policy_save(path):
        atomic_save(path,dict(online=online.state_dict(),config=config,step=step,seed=args.seed,
                             model_sha256=model_hash(online), source_sha256=source,
                             source_migrations=source_migrations))
    def checkpoint():
        # Called only between complete episodes. No simulator state is captured/restored.
        elapsed = previous_elapsed + time.monotonic()-start
        atomic_save(run_dir/'latest.pt',dict(online=online.state_dict(),target=target.state_dict(),
            optimizer=optimizer.state_dict(),replay=replay.state_dict(),config=config,seed=args.seed,
            step=step,updates=updates,episode=episode,total_frames=total_frames,
            last_eval=last_eval,last_checkpoint=step,rng=rng.bit_generator.state,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),initial_hash=initial_hash,best_score=best_score,
            elapsed_seconds=elapsed,source_sha256=source,source_migrations=source_migrations))
        event(log,dict(type='checkpoint',step=step,updates=updates,replay_size=replay.size,
                       model_sha256=model_hash(online),bytes=(run_dir/'latest.pt').stat().st_size))
    def assessment(label, seeds, select=True):
        nonlocal best_score
        result = evaluate(online,config,seeds,device,run_dir/(label+'.mp4'))
        result.update(step=step,updates=updates,model_sha256=model_hash(online))
        json_write(run_dir/(label+'.json'),result)
        for key in ('success_rate','mean_raw_return','mean_max_x'):
            writer.add_scalar('evaluation/'+key,result[key],step)
        writer.flush()
        event(log,dict(type='evaluation',label=label,**result))
        policy_save(run_dir/(label+'.pt'))
        score = (result['success_rate'],result['mean_max_x'])
        if select and score > best_score:
            best_score = score; policy_save(run_dir/'best.pt')
        return result
    if not args.resume:
        event(log,dict(type='initialized',step=0,initial_hash=initial_hash,device=str(device)))
        assessment('initial_untrained',config['eval_seeds'])
        baseline = evaluate(online,config,config['eval_seeds'],device,
                            run_dir/'uniform_random.mp4',random_policy=True)
        json_write(run_dir/'uniform_random.json',baseline)
        event(log,dict(type='uniform_random_baseline',step=0,**baseline))
        checkpoint()
    stats = {}; losses = []; recent = []
    while step < config['total_steps'] and not stopping[0]:
        if previous_elapsed+time.monotonic()-start > config['wall_hours']*3600: break
        # Episode-derived seeds make checkpoint resume independent of hidden emulator state.
        episode_seed = int(np.random.SeedSequence([args.seed,episode]).generate_state(1)[0])
        env = MarioEnv(config,episode_seed)
        obs = env.reset(); ep_return = ep_scaled = 0.; ep_steps = 0
        action_counts = [0]*n_actions
        try:
            while True:
                epsilon = max(config['epsilon_end'],config['epsilon_start'] -
                    (config['epsilon_start']-config['epsilon_end'])*step/config['epsilon_decay_steps'])
                action = int(rng.integers(n_actions)) if rng.random() < epsilon else choose(online,obs,device)
                next_obs, reward, terminated, truncated, info = env.step(action)
                replay.add(obs,action,reward,next_obs,terminated)
                obs = next_obs; step += 1; total_frames += info['frames_executed']
                ep_steps += 1; ep_return += info['raw_reward']; ep_scaled += reward
                action_counts[action] += 1
                if step >= config['learning_starts'] and step % config['train_every'] == 0:
                    stats = learn(online,target,optimizer,replay.sample(config['batch_size'],rng,device),
                                  config['gamma'],config['grad_clip'])
                    updates += 1; losses.append(stats['loss'])
                    if updates % 100 == 0:
                        for key,value in stats.items(): writer.add_scalar('train/'+key,value,step)
                if step % config['target_update_steps'] == 0:
                    target.load_state_dict(online.state_dict())
                    event(log,dict(type='target_sync',step=step,updates=updates))
                if step % config['log_every'] == 0:
                    heartbeat = dict(type='progress',pid=os.getpid(),step=step,updates=updates,
                        replay_size=replay.size,epsilon=epsilon,raw_env_steps=total_frames,
                        elapsed_seconds=previous_elapsed+time.monotonic()-start,
                        mean_recent_loss=float(np.mean(losses)) if losses else None,
                        last_update=stats,recent_episodes=recent[-20:],
                        gpu_allocated_bytes=torch.cuda.memory_allocated())
                    json_write(run_dir/'progress.json',heartbeat); event(log,heartbeat); losses=[]
                    writer.add_scalar('train/epsilon',epsilon,step); writer.flush()
                if terminated or truncated: break
        finally: env.close()
        recent.append(dict(raw_return=ep_return,max_x=info['max_x'],flag_get=info['flag_get']))
        recent=recent[-20:]
        event(log,dict(type='episode',episode=episode,episode_seed=episode_seed,
                       reset_frames=env.reset_frames,step=step,updates=updates,
                       episode_steps=ep_steps,raw_return=ep_return,scaled_return=ep_scaled,
                       max_x=info['max_x'],flag_get=info['flag_get'],epsilon=epsilon,
                       terminated=terminated,truncated=truncated,end_reason=info['end_reason'],
                       action_counts=action_counts))
        writer.add_scalar('episode/raw_return',ep_return,step)
        writer.add_scalar('episode/max_x',info['max_x'],step)
        writer.add_scalar('episode/flag_get',int(info['flag_get']),step)
        episode += 1
        if step-last_eval >= config['eval_every']:
            assessment('eval_%09d'%step,config['eval_seeds']); last_eval=step
        if step-last_checkpoint >= config['checkpoint_every']:
            checkpoint(); last_checkpoint=step
    if last_checkpoint != step: checkpoint()
    policy_save(run_dir/'last_policy.pt')
    # Held-out evaluation is recorded once when this configured budget ends.
    reason = 'signal' if stopping[0] else ('budget' if step>=config['total_steps'] else 'wall_limit')
    if reason == 'budget':
        for label, seeds in budget_evaluations(config, step):
            assessment(label,seeds,select=False)
    status = dict(reason=reason,step=step,updates=updates,episodes=episode,raw_env_steps=total_frames,
                  initial_hash=initial_hash,final_hash=model_hash(online),
                  parameters_changed=initial_hash!=model_hash(online),
                  elapsed_seconds=previous_elapsed+time.monotonic()-start)
    json_write(run_dir/'completion.json',status); event(log,dict(type='stopped',**status))
    writer.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True); parser.add_argument('--run-dir',required=True)
    parser.add_argument('--seed',type=int,required=True); parser.add_argument('--resume')
    parser.add_argument('--total-steps',type=int)
    parser.add_argument('--resume-migration', help='Audited manifest for one exact checkpoint/source migration')
    run(parser.parse_args())
