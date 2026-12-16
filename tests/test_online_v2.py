import unittest
import numpy as np
import torch
from src.mario_env_v2 import MarioEnv
from src.ppo import Policy,gae,optimize
from src.dqn_v2 import Replay,Dueling,learn
from src.dqn import model_hash
from copy import deepcopy


class Tests(unittest.TestCase):
    def test_advantages(self):
        # Value of the truncated observation is kept. No advantage crosses either kind of reset.
        a=np.array([1.,2.,3.,4.])
        adv,ret=gae(a,np.zeros(4),np.array([0.,10.,10.,0.]),np.array([0,0,1,0],bool),
                    np.array([0,1,0,0],bool),.5,1.)
        np.testing.assert_allclose(adv,[4.5,7.,3.,4.])
        np.testing.assert_allclose(ret,adv)

    def test_env(self):
        for size in (1,4):
            cfg=dict(stack_size=size,reset_noops=0,stall_steps=1,flag_bonus_raw=100,extra_death_penalty_raw=-50)
            train=MarioEnv(cfg,0,training=True)
            test=MarioEnv(cfg,0,training=False)
            try:
                for env in (train,test):
                    self.assertEqual(env.reset().shape,(size,84,84))
                    f=np.zeros((240,256,3),np.uint8)
                    env._env.step=lambda a:(f,2.0,False,{'x_pos':0,'time':200})
                    obs,r,t,tr,info=env.step(0)
                    self.assertEqual(tr,env.training)
                    self.assertFalse(t)
                    self.assertEqual(r,8/50 if env.training else 8.)
                    env.reset()
                    env._env.step=lambda a:(f,3.,True,{'flag_get':True,'time':200})
                    _,r,t,tr,info=env.step(0)
                    self.assertEqual((r,t,tr,info['raw_reward']),(103/50 if env.training else 3.,True,False,3.))
            finally:
                train.close()
                test.close()

    def test_replay(self):
        r=Replay(10,4,3,.5)
        def push(i):
            a=np.full((4,84,84),i,np.uint8)
            r.add(a,0,1.,i==4,i==1,a+1)
        for i in range(10):
            push(i)
        obs,_,rewards,after,disc=r.gather([0,1,2,3,5])
        np.testing.assert_allclose(rewards,[1.5,1,1.75,1.5,1.75])
        np.testing.assert_allclose(disc,[.25,.5,0,0,.125])
        np.testing.assert_equal(obs[2,:,0,0],[2,2,2,2])
        np.testing.assert_equal(after[0,:,0,0],[0,0,1,2])
        np.testing.assert_equal(after[4,:,0,0],[5,6,7,8])
        for i in range(10,14):
            push(i)
        with self.assertRaises(IndexError):
            r.gather([5])
        self.assertFalse(r.cuts)
        np.testing.assert_equal(r.gather([9])[3][0,:,0,0],[9,10,11,12])

    def test_updates(self):
        torch.set_num_threads(1)
        x=torch.randint(0,256,(8,4,84,84),dtype=torch.uint8)
        p=Policy(4,7)
        init=model_hash(p)
        stats,n=optimize(p,torch.optim.Adam(p.parameters()),[x,torch.zeros(8,dtype=torch.long),
                torch.full((8,),-1.95),torch.randn(8),torch.ones(8)],
                dict(epochs=1,batch_size=4,clip=.2,ent_coef=.015,vf_coef=.5,grad_clip=.5))
        self.assertEqual(n,2)
        self.assertNotEqual(model_hash(p),init)
        net=Dueling(4,2)
        target=deepcopy(net).requires_grad_(False)
        init=model_hash(net)
        learn(net,target,torch.optim.Adam(net.parameters()),(x,torch.zeros(8,dtype=torch.long),torch.ones(8),
              x,torch.zeros(8)),dict(tau=.005,grad_clip=10))
        self.assertNotEqual(model_hash(net),init)
        self.assertNotEqual(model_hash(target),init)
        self.assertTrue(all(v.grad is None for v in target.parameters()))

    def test_storage(self):
        r=Replay(400000)
        self.assertLess(r.memory_bytes()+400000//60*84*84,3500000000)

    def test_independent_actors_share_the_latest_weights(self):
        from src.actors import Actors
        runners=Actors(dict(num_envs=2,rollout_steps=8,stack_size=4,seed=0,gamma=.99,gae_lambda=.95))
        try:
            for length in (8,3):
                model=Policy(4,7)
                batch,_,_,counts=runners.collect(model,lambda _: None,'cpu',length)
                x,a,lp,adv,ret=batch
                new=model(x)[0].log_softmax(-1).gather(1,a[:,None]).squeeze(1)
                self.assertTrue(torch.allclose(new,lp,atol=1e-5))
                self.assertTrue(torch.isfinite(ret).all())
                self.assertEqual(int(counts.sum()),2*length)
                self.assertEqual(len(x),2*length)
        finally:
            runners.close()

    def test_parallel_replay_timelines(self):
        from src.dqn_v2 import ParallelReplay
        buf=ParallelReplay(dict(num_envs=4,replay_capacity=48,stack_size=4,n_step=3,gamma=.99))
        actors=np.arange(4)
        for i in range(22):
            frames=np.broadcast_to((actors*50+i)[:,None,None,None],(4,1,84,84))
            cut=[i==16,False,False,False]
            buf.add_batch(frames,actors,actors,[False,i==15,False,False],cut,frames+1)
        states,a,_,after,factor=buf.sample(np.random.default_rng(17),256,'cpu')
        self.assertEqual(set(a.tolist()),set(range(4)))
        self.assertTrue(torch.all(states[:,:,0,0]//50==a[:,None]))
        self.assertTrue(torch.all((after[:,:,0,0]//50==a[:,None])|(factor[:,None]==0)))
        self.assertTrue(torch.any(factor==0))
        self.assertTrue(torch.any(factor==.99))

    def test_gate1_budget(self):
        import json
        from pathlib import Path
        for name in ['gate1a_ppo','gate1b_dqn']:
            cfg=json.loads((Path(__file__).resolve().parents[1]/'configs'/(name+'.json')).read_text())
            self.assertEqual(cfg['total_steps'],3000000)
            self.assertEqual(cfg['total_steps']%cfg['num_envs'],0)
            self.assertEqual((cfg['dev_n'],cfg['test_n']),(15,30))
            if cfg['algorithm']=='ppo':
                self.assertEqual(divmod(cfg['total_steps']//cfg['num_envs'],cfg['rollout_steps']),(366,108))
                self.assertEqual(cfg['lr_steps'],cfg['total_steps'])
            else:
                self.assertEqual((cfg['total_steps']-cfg['learning_starts'])//cfg['train_every'],747500)

    def test_last_frame_and_pool(self):
        for pool in [False,True]:
            env=MarioEnv(dict(reset_noops=0,max_pool=pool),0,training=False)
            try:
                env.reset()
                buffer=np.zeros((240,256,3),np.uint8)
                vals=iter((10,200,50))
                def step(action):
                    val=next(vals)
                    buffer.fill(val)
                    return buffer,1.,val==50,{'flag_get':False,'time':40}
                env._env.step=step
                obs,r,t,tr,info=env.step(0)
                buffer.fill(0)
                self.assertEqual(info['frames_executed'],3)
                self.assertEqual(env.rgb_frame()[0,0,0],50)
                self.assertEqual(obs[-1,0,0],200 if pool else 50)
            finally:
                env.close()
