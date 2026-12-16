from copy import deepcopy
import pytest
import torch
from src.dqn import model_hash
from src.dqn_v2 import Dueling,NoisyLinear,learn
from src.train_dqn_v2 import exploration,noisy_actions
from start import trial_config,gate2b_config


def test_gate2b_protocol():
    a0=trial_config('A0',0)
    cfg=gate2b_config()
    for key in ('actions','env_id','seed','track_level','frame_skip','stack_size','max_pool','reset_noops',
                'gamma','reward_scale','extra_death_penalty_raw','flag_bonus_raw','stall_steps','total_steps',
                'test_seed0','dev_n','test_n','record_all','max_episode_steps'):
        assert a0[key]==cfg[key],key
    assert cfg['total_steps']==2_000_000 and cfg['eval_every']==200_000
    assert cfg['replay_capacity']==400_000 and exploration(cfg)==0.5 and not cfg['sample_eval']
    with pytest.raises(ValueError):
        exploration(dict(cfg,epsilon_end=.05))
    assert exploration({}) is None
    smoke=gate2b_config(True)
    assert smoke['tag']!=cfg['tag'] and smoke['test_seed0']!=cfg['test_seed0']
    assert smoke['total_steps']-smoke['learning_starts']==5000


def test_noise_only_in_train_and_hash_stable():
    torch.manual_seed(20)
    layer=NoisyLinear(4,3,.5)
    x=torch.randn(16,4)
    h=model_hash(layer)
    a=layer(x)
    assert torch.equal(a,layer(x))
    layer.reset_noise()
    assert not torch.equal(a,layer(x))
    assert model_hash(layer)==h
    layer.eval()
    expected=layer(x)
    layer.reset_noise()
    assert torch.equal(expected,layer(x))
    assert torch.equal(expected,torch.nn.functional.linear(x,layer.weight,layer.bias))
    assert set(layer.state_dict())=={'weight','bias','weight_sigma','bias_sigma'}


def test_noisy_double_dqn_and_reload():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cfg=gate2b_config()
    model=Dueling(4,7,.5)
    target=deepcopy(model).requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    x=torch.randint(256,(4,4,84,84),dtype=torch.uint8)
    actions=torch.as_tensor(noisy_actions(model,x.numpy()))
    assert torch.equal(actions,model(x).argmax(1))
    old_noise=model.adv.dw.clone()
    before=model.adv.weight_sigma.detach().clone()
    records=[]
    for net in [model,target]:
        net.register_forward_hook(lambda m,inputs,y:records.append(y.detach()))
    rewards=torch.arange(4).float()
    discount=torch.tensor([0.,.99,.99**3,0.])
    stats=learn(model,target,opt,(x,actions,rewards,x.flip(0),discount),cfg)
    q,online_next,target_next=records[:3]
    expected=rewards+discount*target_next[torch.arange(4),online_next.argmax(1)]
    assert torch.allclose(stats[1],expected.mean())
    assert not torch.equal(before,model.adv.weight_sigma)
    assert not torch.equal(old_noise,model.adv.dw)
    assert not torch.equal(target.adv.dw,model.adv.dw)
    assert all(p.grad is None for p in target.parameters())
    restored=Dueling(4,7,.5).eval()
    restored.load_state_dict(model.state_dict())
    assert torch.equal(restored(x),model.eval()(x))
    assert not Dueling(4,2).noisy
