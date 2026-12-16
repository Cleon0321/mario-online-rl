#!/usr/bin/env python
"""Frozen GPU DQN inference with Grad-CAM of the greedy action's Q value.

Example (run from the new project root):
  CUDA_VISIBLE_DEVICES=0 env/bin/python scripts/inspect_policy.py \
      --checkpoint runs/smoke/last_policy.pt --seed 10000 \
      --steps 0 10 20 --output runs/smoke/cam_seed10000

The map is a gradient sensitivity visualization, not a causal explanation or
proof that a highlighted object was recognized. The spatial map depends on all
four input frames; its latest-frame overlay does not isolate temporal credit.
Method reference: https://arxiv.org/abs/1610.02391
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from torch import nn


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.dqn import QNetwork, model_hash
from src.mario_env import MarioEnv


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('Not JSON serializable: ' + type(value).__name__)


def grad_cam(model, observation, device):
    """Spatial-average dQ/dA weights, weighted activation sum, then ReLU."""
    convolutions = [(name, layer) for name, layer in model.named_modules()
                    if isinstance(layer, nn.Conv2d)]
    if not convolutions:
        raise ValueError('No convolutional layer found')
    layer_name, layer = convolutions[-1]
    capture = {}
    def capture_activation(module, inputs, output):
        capture['activation'] = output
    hook = layer.register_forward_hook(capture_activation)
    try:
        # Parameters stay frozen. The input requires gradients solely so that
        # the selected Q output retains an autograd path through convolution.
        inputs = torch.as_tensor(observation[None], device=device, dtype=torch.float32)
        inputs.requires_grad_(True)
        with torch.enable_grad():
            q_values = model(inputs)
            action = int(q_values.argmax(dim=1).item())
            activation = capture['activation']
            gradients = torch.autograd.grad(q_values[0, action], activation)[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            raw = torch.relu((weights * activation).sum(dim=1))[0]
        raw_cam = raw.detach().cpu().numpy()
        if not np.isfinite(raw_cam).all() or not torch.isfinite(q_values).all():
            raise FloatingPointError('Non-finite Grad-CAM or Q value')
        maximum = float(raw_cam.max())
        allzero = maximum == 0.0
        normalized = np.zeros_like(raw_cam) if allzero else raw_cam / maximum
        values = q_values.detach().cpu().numpy()[0].tolist()
        details = dict(layer=layer_name, activation_shape=list(activation.shape),
                       formula='ReLU(sum_k(mean_spatial(dQ_selected/dA_k) * A_k))',
                       normalization='divide nonnegative map by its maximum; zero map stays zero',
                       raw_min=float(raw_cam.min()), raw_max=maximum, allzero=allzero,
                       gradient_l2=float(gradients.norm().item()),
                       target='greedy selected-action Q value')
        return action, values, raw_cam, normalized, details
    finally:
        hook.remove()


def save_sample(output, decision_step, observation, rgb, action, q_values,
                raw_cam, normalized, details, env):
    prefix = 'step_{:06d}'.format(decision_step)
    cam84 = cv2.resize(normalized, (84, 84), interpolation=cv2.INTER_LINEAR)
    gray = observation[-1]
    # Use the actual network input as the overlay base. The raw RGB frame is
    # exported separately because max pooling can differ from the latest RGB.
    base = np.repeat(gray[:, :, None], 3, axis=2)
    heatmap = cv2.applyColorMap(np.uint8(np.clip(cam84 * 255, 0, 255)), cv2.COLORMAP_INFERNO)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    alpha = (0.55 * cam84)[:, :, None]
    overlay = np.uint8(np.clip(base * (1 - alpha) + heatmap * alpha, 0, 255))
    paths = dict(rgb=prefix + '_rgb.png', latest_gray=prefix + '_latest_gray.png',
                 cam_overlay=prefix + '_cam_overlay.png', input_stack=prefix + '_input_stack.npy',
                 raw_cam=prefix + '_raw_cam.npy', normalized_cam=prefix + '_normalized_cam.npy')
    imageio.imwrite(str(output / paths['rgb']), rgb)
    imageio.imwrite(str(output / paths['latest_gray']), gray)
    imageio.imwrite(str(output / paths['cam_overlay']), overlay)
    np.save(str(output / paths['input_stack']), observation, allow_pickle=False)
    np.save(str(output / paths['raw_cam']), raw_cam, allow_pickle=False)
    np.save(str(output / paths['normalized_cam']), normalized, allow_pickle=False)
    record = dict(decision_step=decision_step, action=action,
                  action_buttons=env.actions[action], q_values=q_values,
                  selected_q=q_values[action], observation_sha256=sha256(observation.tobytes()),
                  rgb_sha256=sha256(rgb.tobytes()), cam=details, artifacts=paths)
    (output / (prefix + '.json')).write_text(json.dumps(record, indent=2) + '\n')
    return record


def audit_video(path):
    path = Path(path).resolve()
    reader = imageio.get_reader(str(path))
    try:
        metadata = reader.get_meta_data()
        frames = 0
        shapes = set()
        for frame in reader:
            frames += 1
            shapes.add(tuple(frame.shape))
        if frames == 0:
            raise ValueError('Video contains no decoded frames: ' + str(path))
        return dict(path=str(path), sha256=sha256(path.read_bytes()),
                    frames_decoded=frames, fps=metadata.get('fps'),
                    duration=metadata.get('duration'), frame_shapes=[list(s) for s in sorted(shapes)],
                    complete_decode=True, method='imageio FFmpeg decode; no transcoding')
    finally:
        reader.close()


def run(args):
    checkpoint_path = Path(args.checkpoint).resolve()
    # Restrict this tool to this fresh online-DQN project's own run artifacts.
    try:
        checkpoint_path.relative_to(PROJECT / 'runs')
    except ValueError:
        raise ValueError('Checkpoint must be under this new project\'s runs directory')
    requested_steps = sorted(set(args.steps))
    if not requested_steps or requested_steps[0] < 0:
        raise ValueError('Provide nonnegative decision steps')
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new or empty output directory: ' + str(output))
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This diagnostic requires an available CUDA GPU; no CPU fallback')
    # One read fixes both the evaluated bytes and the hash if training replaces
    # a checkpoint path concurrently through atomic save.
    payload = checkpoint_path.read_bytes()
    checkpoint_hash = sha256(payload)
    saved = torch.load(io.BytesIO(payload), map_location='cpu')
    del payload
    required = {'online', 'config', 'step', 'source_sha256'}
    if not required.issubset(saved):
        raise ValueError('Not a checkpoint produced by this online-DQN project')
    config = saved['config']
    if config.get('method') != 'online_one_step_DQN':
        raise ValueError('Expected online_one_step_DQN provenance')
    current_sources = {key: sha256((PROJECT / key).read_bytes())
                       for key in ('src/dqn.py', 'src/mario_env.py')}
    for key, digest in current_sources.items():
        if saved['source_sha256'].get(key) != digest:
            raise ValueError('Checkpoint source differs from current inference source: ' + key)
    torch.set_num_threads(config.get('torch_threads', 2))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    env = MarioEnv(config, args.seed)
    records = []
    episode_status = None
    last_info = {}
    try:
        model = QNetwork(actions=env.action_space.n).to(device)
        model.load_state_dict(saved['online'])
        model.eval()
        model.requires_grad_(False)
        before_hash = model_hash(model)
        if saved.get('model_sha256', before_hash) != before_hash:
            raise ValueError('Checkpoint model hash does not match stored online weights')
        output.mkdir(parents=True, exist_ok=True)
        observation = env.reset()
        decision_step = 0
        while True:
            if decision_step in requested_steps:
                action, values, raw_cam, normalized, details = grad_cam(model, observation, device)
                records.append(save_sample(output, decision_step, observation, env.rgb_frame(),
                                           action, values, raw_cam, normalized, details, env))
            else:
                with torch.no_grad():
                    action = int(model(torch.as_tensor(observation[None], device=device)).argmax(1).item())
            if decision_step >= requested_steps[-1]:
                episode_status = 'requested_samples_collected'
                break
            observation, _, terminated, truncated, last_info = env.step(action)
            decision_step += 1
            if terminated or truncated:
                episode_status = 'episode_ended_before_remaining_samples'
                break
        after_hash = model_hash(model)
        if after_hash != before_hash or any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError('Inference diagnostic unexpectedly changed or accumulated parameter gradients')
        result = dict(
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            command=sys.argv, python=sys.executable, device=str(device),
            device_name=torch.cuda.get_device_name(device),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            checkpoint=str(checkpoint_path), checkpoint_sha256=checkpoint_hash,
            checkpoint_step=int(saved['step']), training_seed=saved.get('seed'),
            model_sha256=before_hash, model_unchanged=True, evaluation_seed=args.seed,
            source_sha256=current_sources, tool_sha256=sha256(Path(__file__).read_bytes()),
            config=config, actions=env.actions, reset_info=env.last_reset_info,
            requested_decision_steps=requested_steps,
            missing_decision_steps=sorted(set(requested_steps) - {r['decision_step'] for r in records}),
            sampled_states=records, decision_steps_executed=decision_step,
            episode_status=episode_status, last_environment_info=last_info,
            interpretation='Sensitivity of the selected greedy Q value, not a causal explanation. '
                           'The map depends on all four stacked frames; the overlay uses only the '
                           'latest max-pooled grayscale frame as spatial context. Colors are '
                           'normalized independently for each state and are not comparable magnitudes.',
            reference='https://arxiv.org/abs/1610.02391',
            video_checks=[audit_video(path) for path in args.video])
        (output / 'inspection.json').write_text(json.dumps(result, indent=2, default=json_scalar) + '\n')
        print(json.dumps(dict(output=str(output), checkpoint_step=result['checkpoint_step'],
                              collected_steps=[r['decision_step'] for r in records],
                              missing_steps=result['missing_decision_steps'],
                              model_unchanged=True), indent=2))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--steps', type=int, nargs='+', default=[0, 50, 100])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--video', action='append', default=[], help='Existing MP4 to fully decode, without re-encoding')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
