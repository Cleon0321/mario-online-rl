"""One fresh training job followed by post-hoc Grad-CAM on recorded test observations."""
import sys, inspect
import torch
import cv2
import numpy as np
from .course import config,folder,read,write,digest
from .dqn import model_hash
from .ppo import Policy
from .dqn_v2 import Dueling

def explain(path, cfg):
    torch.set_num_threads(1)
    ppo=cfg['algorithm']=='ppo'
    model=(Policy if ppo else Dueling)(cfg['stack_size'],len(cfg['actions']))
    for name in ('best','last'):
        opts={"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
        data=torch.load(str(path/(name+".pt")),map_location="cpu",**opts)
        model.load_state_dict(data['model'])
        if model_hash(model)!=read(path/(name+'.json'))['model_hash'] or data['config']!=cfg:
            raise ValueError('评估权重不匹配')
    model.eval()
    with np.load(path/'inputs.npz') as inp:
        states=inp['states']
        actions=inp['actions']
        steps=inp['steps']
    f=model.body[:6](torch.from_numpy(states).float()/255.)
    z=model.body[6:](f)
    if ppo:
        scores=model.actor(z)
    else:
        a=model.adv(z)
        scores=model.value(z)+a-a.mean(1,keepdim=True)
    selected=scores[torch.arange(len(actions)),torch.as_tensor(actions)]
    grad=torch.autograd.grad(selected.sum(),f)[0]
    maps=(grad.mean((2,3),keepdim=True)*f).sum(1).relu().detach().numpy()
    if not np.isfinite(maps).all():
        raise ValueError('Grad-CAM 含非有限数值')
    np.save(path/'cam.npy',maps)
    frames=[]
    strip=[]
    for i,mask in enumerate(maps):
        m=cv2.resize(mask,(252,252))
        img=cv2.cvtColor(cv2.resize(states[i,-1],(252,252)),cv2.COLOR_GRAY2BGR)
        overlay=img
        if m.max()>0:
            heat=cv2.applyColorMap((m/m.max()*255).astype(np.uint8),cv2.COLORMAP_JET)
            overlay=cv2.addWeighted(img,.55,heat,.45,0)
        tile=np.vstack([np.hstack([img,overlay]),np.zeros((28,504,3),np.uint8)])
        act='+'.join(cfg['actions'][int(actions[i])])
        cv2.putText(tile,'step %d   %s   %s'%(steps[i],act,'logit' if ppo else 'Q'),(10,272),
                    cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        strip.append(tile)
        frames.append(dict(decision=int(steps[i]),action=act,score=selected[i].item(),max_signal=float(m.max())))
    if not cv2.imwrite(str(path/'cam.png'),np.vstack(strip)):
        raise OSError('CAM 写入失败')
    write(path/'cam.json',dict(layer='body.5',target='logit' if ppo else 'Q',frames=frames,
          policy=digest(path/'last.pt'),best=digest(path/'best.pt'),video=digest(path/'last.mp4'),
          source='last episode 1, decision index starts at 0'))

if __name__=='__main__':
    key,mode=sys.argv[1:]
    smoke=mode=='smoke'
    cfg=config(key,smoke)
    path=folder(key,smoke)
    if cfg['algorithm']=='dqn':
        from .train_dqn_v2 import train
    else:
        from .train_ppo import train
    train(cfg)
    explain(path,cfg)
