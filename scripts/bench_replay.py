"""Read-only sampling microbenchmark. Uses synthetic tensors and no network or game."""
import argparse
from copy import copy
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dqn_v2 import ParallelReplay


def fixture(cfg):
    replay = ParallelReplay(cfg)
    # Wrapped histories, with distinct terminal frames for truncations.
    for actor, buf in enumerate(replay.buffers):
        n = buf.capacity
        buf.count = n + 109
        pos = np.arange(n)
        ids = np.where(pos < 109, pos + n, pos)
        buf.frames[:] = ((ids + 31*actor) % 251)[:,None,None]
        buf.frames[:,0,:4] = (ids + actor*n).astype(np.uint32).view(np.uint8).reshape(-1,4)
        buf.start[:] = ids - ids % 180
        buf.action[:] = ids % 2
        buf.reward[:] = (ids % 9 - 4)/50.
        buf.term[:] = ids % 360 == 179
        buf.trunc[:] = ids % 360 == 359
        buf.cuts = {i: np.full((84,84), 255, np.uint8) for i in np.flatnonzero(buf.trunc)}
    return replay


def transfer(batch, device):
    # Single H2D copy. Preserve dtype and bit patterns, including float32 discounts.
    chunks = [x.flatten().int() if x.dtype==torch.int64 else x.flatten().view(torch.int32)
              for x in batch]  # Only actions and frame IDs are int64, both fit in int32.
    packed = torch.cat(chunks).to(device)
    parts = packed.split([x.numel() for x in chunks])
    return [(part.long() if x.dtype==torch.int64 else part.view(x.dtype)).view(x.shape)
            for x, part in zip(batch, parts)]


def resident_sampler(replay, cfg, device):
    # Reuse the production 3-step calculation, but gather frame IDs in place of images.
    indices = copy(replay)
    indices.buffers = []
    size = 1 + sum(b.capacity + len(b.cuts) for b in replay.buffers)
    table = torch.empty((size,84,84), dtype=torch.uint8, device=device)
    table[0].zero_()
    offset = 1
    for buf in replay.buffers:
        idx = copy(buf)
        idx.frames = np.arange(offset, offset + buf.capacity).reshape(-1,1,1)
        table[offset:offset+buf.capacity].copy_(torch.from_numpy(buf.frames))
        offset += buf.capacity
        idx.cuts = {}
        if buf.cuts:
            table[offset:offset+len(buf.cuts)].copy_(torch.from_numpy(np.stack(list(buf.cuts.values()))))
            for i in buf.cuts:
                idx.cuts[i] = np.array([[offset]], dtype=np.int64)
                offset += 1
        indices.buffers.append(idx)
    assert offset == size

    def sample(rng, packed=False):
        before, a, r, after, gamma = indices.sample(rng, cfg['batch_size'], 'cpu')
        ids = torch.cat([before, after]).flatten()
        if packed:
            ids, a, r, gamma = transfer([ids, a, r, gamma], device)
        else:
            ids = ids.to(device)
        pixels = table.index_select(0,ids).view(2,cfg['batch_size'],cfg['stack_size'],84,84)
        return pixels[0], a.to(device), r.to(device), pixels[1], gamma.to(device)

    return sample, table.numel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--batches', type=int, default=100)
    parser.add_argument('--packed', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((ROOT/'configs/gate1b_dqn.json').read_text())
    rep = fixture(cfg)
    resident, table_bytes = resident_sampler(rep, cfg, args.device)

    def original(rng):
        return rep.sample(rng, cfg['batch_size'], args.device)

    def packed(rng):
        before,a,r,after,gamma = rep.sample(rng, cfg['batch_size'], 'cpu')
        pixels = torch.stack([before,after]).to(args.device)
        a,r,gamma = transfer([a,r,gamma], args.device)
        return pixels[0], a, r, pixels[1], gamma

    def sync():
        if args.device=='cuda':
            torch.cuda.synchronize()

    methods = {'current':original, 'resident':resident}
    if args.packed:
        methods.update(packed=packed, resident_packed=lambda rng: resident(rng, True))
    streams = {k:np.random.default_rng(97) for k in methods}
    counts = {'terminal':0, 'truncated':0}
    for _ in range(32):
        a = original(streams['current'])
        for key in list(methods)[1:]:
            b = methods[key](streams[key])
            for x, y in zip(a,b):
                assert x.dtype == y.dtype and torch.equal(x,y)
        counts['terminal'] += int((a[4]==0).sum())
        counts['truncated'] += int((a[3][:,-1,1,1]==255).sum())
    assert min(counts.values()) > 0
    results = {k:[] for k in methods}
    for rep_no in range(6):
        for key in list(methods)[::1 if rep_no%2==0 else -1]:
            rng = np.random.default_rng(rep_no)
            sync()
            start = time.perf_counter()
            for _ in range(args.batches):
                methods[key](rng)
            sync()
            results[key].append((time.perf_counter()-start)*1000/args.batches)
    print(json.dumps(dict(device=args.device, capacity=rep.capacity, batch_size=cfg['batch_size'],
                          resident_bytes=table_bytes, equivalent_batches=32, cases=counts,
                          batches_per_round=args.batches, ms=results,
                          median_ms={k:median(v) for k,v in results.items()}), indent=2))


if __name__=='__main__':
    main()
