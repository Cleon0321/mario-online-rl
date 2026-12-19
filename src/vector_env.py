"""One long-lived CPU NES process per environment. Fork before any CUDA initialization."""
import multiprocessing as mp
import numpy as np
from .mario_env_v2 import MarioEnv,episode


def worker(conn,buf,i,shape,cfg,seed):
    shared=np.frombuffer(buf,dtype=np.uint8).reshape(shape)[i]
    cls=MarioEnv
    if cfg.get("course") and cfg.get("algorithm")=="dqn":
        from .course_features import CourseEnv
        cls=CourseEnv
    env=cls(cfg,seed,training=True)
    try:
        shared[:]=env.reset()
        conn.send(None)
        while True:
            a=conn.recv()
            if a is None:
                break
            obs,r,t,tr,info=env.step(a)
            done=t or tr
            # Save the real last stack on time cuts, before an automatic reset.
            shared[:]=env.reset() if done else obs
            row=(r,t,tr,info['frames_executed'],episode(info) if done else None,obs if tr else None)
            if cfg.get('rnd'):
                row+=(bool(not done and info['warp']['drop'] and not info['level_missing']),)
            conn.send(row)
    finally:
        env.close()
        conn.close()


class Vector:
    def __init__(self,cfg):
        ctx=mp.get_context('fork')
        n=cfg['num_envs']
        shape=(n,cfg['stack_size'],84,84)
        self.buf=ctx.RawArray('B',int(np.prod(shape)))
        self.obs=np.frombuffer(self.buf,dtype=np.uint8).reshape(shape)
        self.conns=[]
        self.procs=[]
        for i in range(n):
            parent,child=ctx.Pipe()
            seed=int(np.random.SeedSequence([cfg['seed'],i,71]).generate_state(1)[0])
            proc=ctx.Process(target=worker,args=(child,self.buf,i,shape,cfg,seed),daemon=True)
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(parent)
        for c in self.conns:
            c.recv()

    def step(self,acts):
        self.step_async(acts)
        return self.step_wait()

    def step_async(self,acts):
        for c,a in zip(self.conns,acts):
            c.send(int(a))

    def step_wait(self):
        rows=list(zip(*(c.recv() for c in self.conns)))
        if len(rows)==7:
            self.rnd_active=rows.pop()
        return rows

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except OSError:
                pass
        for proc in self.procs:
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
        for c in self.conns:
            c.close()
