"""Device-resident uint8 ring with CPU n-step accounting and packed indices."""
import numpy as np
import torch

from .dqn_v2 import ParallelReplay


class ResidentReplay(ParallelReplay):
    def __init__(self, cfg, device='cuda'):
        super().__init__(cfg,indexed=True)
        self.n = len(self.buffers)
        self.stack = cfg['stack_size']
        self.batch = cfg['batch_size']
        self.table = torch.empty((1+self.capacity+self.batch,84,84), device=device,dtype=torch.uint8)
        self.table[0].zero_()  # terminal next-state stacks

    def stage(self, frames, actions):
        offset = (self.buffers[0].count % self.buffers[0].capacity)*self.n+1
        super().stage(frames,actions)
        self.table[offset:offset+self.n].copy_(torch.from_numpy(frames[:,-1]),non_blocking=True)

    def sample(self, rng, batch, device):
        if batch>self.batch or torch.device(device).type!=self.table.device.type:
            raise ValueError('incompatible replay device or batch size')
        before,a,r,after,gamma = self.draw(rng,batch)
        # Cut frames are sparse and do not belong to the next episode. Upload
        # only those in this batch to scratch slots outside the ring.
        cut = np.flatnonzero(after[:,-1,0,0]<0)
        if len(cut):
            frames = []
            for i in cut:
                slot,actor = divmod(-int(after[i,-1,0,0])-1,self.n)
                frames.append(self.buffers[actor].cuts[slot])
            self.table[self.capacity+1:self.capacity+1+len(cut)].copy_(
                torch.from_numpy(np.stack(frames)), non_blocking=True)
            after[cut,-1,0,0] = self.capacity+1+np.arange(len(cut))
        # Float metadata is bit-cast, never rounded to integer values.
        packed = np.concatenate([before.ravel(),after.ravel(),a.astype(np.int32),
                                 r.view(np.int32),gamma.view(np.int32)])
        fields = torch.from_numpy(packed).to(self.table.device,non_blocking=True)
        ids,a,r,gamma = fields.split([2*batch*self.stack,batch,batch,batch])
        pixels = self.table.index_select(0,ids.long()).view(2,batch,self.stack,84,84)
        return pixels[0],a.long(),r.view(torch.float32),pixels[1],gamma.view(torch.float32)

    def memory_bytes(self):
        return super().memory_bytes()+self.table.numel()
