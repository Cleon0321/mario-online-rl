"""Only train-time reward accounting and passive telemetry. Never choose a button."""
from .r4_env import World

class Credit:
    """Defer positive airborne dx. Native backwards, time and death costs stay immediate."""
    def __init__(self):
        self.pending=0

    def update(self,dx,ground,flag=False):
        if flag or ground:
            release=self.pending
            self.pending=0
            return release
        if 0<dx<=5:
            self.pending+=dx
            return -dx
        return 0

class LandingWorld(World):
    def __init__(self,cfg,task,seed,training):
        super().__init__(cfg,task,seed,training)
        self.defer=training and self.b['landing']
        self.native_step=self._env.step
        self._env.step=self.track
        self.game=self._raw_env.unwrapped

    def reset(self,*args,**kwargs):
        obs=super().reset(*args,**kwargs)
        self.credit=Credit()
        self.x=int(self.game._x_position)
        self.y=int(self.game._y_position)
        self.dx=0
        self.tape=bytearray()
        self.events=[]
        self.flight=None
        self.adjustment=0
        self.shelf=self.landed=self.beyond=False
        self.stable=0
        self.trace=[]
        self.contact=None
        return obs

    def track(self,a):
        result=self.native_step(a)
        info=result[-1]
        x,y=int(info['x_pos']),int(info['y_pos'])
        dx=x-self.x
        visible=int(self.game._y_viewport)==1
        # SMB v0 movement state is used ONLY for reward timing and diagnostics.
        # Flight apex can have zero velocity. Never infer contact from constant y.
        ground=visible and int(self.game.ram[0x1d])==0 and not result[2]
        if self.defer:
            self.adjustment+=self.credit.update(dx,ground,bool(info['flag_get']))
        # Below is measurement only. No threshold is consulted by Credit or the policy.
        if ground and 540<=x<=642 and y==159:
            self.shelf=True
        high=ground and 620<=x<=760 and y==223
        self.stable=self.stable+1 if high else 0
        if self.stable>=4:
            self.landed=True
        if ground and x>=752:
            self.beyond=True
        if ground and self.flight:
            self.flight['end']=[x,y]
            self.flight=None
        if not ground and visible and self.y==159 and y>159 and 540<=self.x<=642 and self.flight is None:
            self.flight=dict(t=self.episode_steps,x=self.x,decision_x=self.before,
                             vx=self.dx,hold=0,peak=y,end=None)
            self.events.append(self.flight)
        if self.flight and visible:
            self.flight['peak']=max(self.flight['peak'],y)
            if a in (2,4,5) and not self.flight.get('released'):
                self.flight['hold']+=1
            else:
                self.flight['released']=True
        if not self.training or (self.shelf and 550<=x<=785 and len(self.trace)<96):
            self.trace.append((x,y,int(ground)))
        if ground:
            self.contact=[x,y]
        self.x,self.y,self.dx=x,y,dx
        return result

    def step(self,action):
        self.before=self.x
        self.tape.append(48+int(action))
        old=self.adjustment
        obs,reward,term,cut,details=super().step(action)
        reward+=(self.adjustment-old)/self.reward_scale
        row=details[-1]
        if row is not None:
            row.update(actions=self.tape.decode('ascii'),jumps=self.events,shelf=self.shelf,
                       landed=self.landed,beyond=self.beyond,last_contact=self.contact,
                       adjustment=self.adjustment,unpaid=self.credit.pending)
            if not self.training or self.landed or self.beyond or row['max_x']>=900:
                row['trace']=self.trace
        return obs,reward,term,cut,details
