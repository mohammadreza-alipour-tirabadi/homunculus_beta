
import sys
import types
import inspect
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader
sys.path.append("../")
from models.DiTagent import DiTagent
import yaml
with open('../config/config_agent.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
    print(config)
from einops import rearrange
from models.action_gen import LayerAlignedVideoCaptioner
from models.auxilary_functions import *
from models.memory import primitive_memory
from models.bandit import OnlineBanditAgent
from scripts.train_agent import train
import torch 
import torch.nn as nn
import random
import torch
from torch.utils.data import Dataset
import random
from models.vanilla_vae import AutoencoderKL
#from agent.agent_modules import  *
from torch.utils.data import Dataset

class agent(nn.Module):
    def __init__(self,config):
        super(agent,self).__init__()
        self.vae=AutoencoderKL.from_pretrained(config["vae_path"])
        self.wm=DiTagent(config["dit_params"])
        self.episodic_memory=[]
        self.memory=primitive_memory(4)
        
        self.df_buffer=[]
        self.abstractor=OnlineBanditAgent(use_ucb=False, epsilon=0.1, accumulate_steps=8)
        self.action_gen=LayerAlignedVideoCaptioner(
        vocab_size=8, dit_dim=768, n_dit_layers=6,
        dim=256, decoder_depth=6, num_heads=8,
        )
        self.target_seq=None
        self.reward_list=config["reward_list"]
        self.reroll=True
        self.action_plan=[]
        self.abstraction=[[1],[4,1],[12,4,1],[36,16,4,1],[36,12,4],[36,12,],[36]]
        ############### ema start ##################
        self.decay = config["dit_params"]["ema_decay"]
        self.shadow = copy.deepcopy(self.wm.state_dict())
        self.training_state=copy.deepcopy(self.wm.state_dict())
        for p in self.shadow.values():
            p.requires_grad = False
        ############### ema end   ##################
        #self.Vmean= torch.tensor([-0.3267,  0.2832,  0.2116], device='cuda:0').view(1, -1, 1, 1)
        #self.Vstd= torch.tensor([1.7527, 2.0345, 1.2003], device='cuda:0').view(1, -1, 1, 1)
        self.previous_reroll=False
        self.device="cuda"
        self.total_step_count=config["sleep"]["total_step_count"]
        self.sleep_epochs=config["sleep"]["epochs"]
        self.step_count=0
        self.train = types.MethodType(train, self)
   

   
        
        
        
    @torch.no_grad()
    def update_ema(self):
        model_state = self.wm.state_dict()
        for name, param in model_state.items():
            if name in self.shadow:
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1 - self.decay)        
    def post_trauma_stress(self,df,custom_list):
            decrease_mask = df['lives'] < df['lives'].shift(1)
            decrease_positions = np.where(decrease_mask)[0]   # array of integer row numbers
            x_col = df.columns.get_loc('reward')
            for pos in decrease_positions:
                start_pos = pos - 150
                if start_pos >= 0:               # only act if we have at least 150 rows before
                    df.iloc[start_pos:pos, x_col] = self.reward_list
            return df
       
    def save_info(self,epi):
        self.memory.episodes.append((torch.cat(self.episodic_memory,dim=2),epi))
        df=pd.DataFrame(self.df_buffer)
        df=self.post_trauma_stress(df,self.reward_list)
        self.memory.df=pd.concat([self.memory.df,df])
        self.episodic_memory=[]
        self.df_buffer=[]
        
        
    def plan(self,im,sample_depth,sample_width=4):
        batch=im.size(0)
        y=[]
        for idx ,i in enumerate(sample_depth):
            im=im.repeat(sample_width,1,1,1,1)
            hop=torch.tensor([i]).repeat(sample_width)
            sr=[1,2] if i != sample_depth[-1] else [1,self.memory.vid_time-1]
            if idx == 0:
                im=im.repeat(1,1,self.wm.video_time,1,1)
                im=self.wm.euler_sample(im, hop,torch.ones(im.size(0),2).to(im.device), self.device,sample_range=[1,self.memory.vid_time],sample_mode="AR")
            else:
                im=self.wm.euler_sample(im, hop,torch.ones(im.size(0),2).to(im.device), self.device,sample_range=sr,sample_mode="INTR")
            indici=self.wm(im,torch.ones(im.size(0)).to(im.device),torch.ones(im.size(0)).to(im.device)*i,torch.zeros(im.size(0),2).to(im.device))[1].max(dim=0)[1]#reward max
            indici=int(indici)
            im=im[indici:indici+1]
            y.append(im)
            imnew=torch.randn_like(im).to("cuda")
            imnew[:,:,0:1,:,:]=im[:,:,0:1,:,:]
            imnew[:,:,self.wm.video_time-1:,:,:]=im[:,:,1:2,:,:]
            if i!= sample_depth[-1]:
                im=imnew.clone()
        return im
    def configure_optimizers(self, weight_decay=0.01, learning_rate=1e-4, betas=(0.9,0.95), device_type="cuda",
                              lr_a=None, lr_b=None):

        lr_a = lr_a if lr_a is not None else learning_rate
        lr_b = lr_b if lr_b is not None else learning_rate
    
        param_dict = {}
        for prefix, model in (('a', self.wm), ('b', self.action_gen)):
            for pn, p in model.named_parameters():
                param_dict[f"{prefix}.{pn}"] = p
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    
        decay_a   = [p for n, p in param_dict.items() if n.startswith('a.') and p.dim() >= 2]
        nodecay_a = [p for n, p in param_dict.items() if n.startswith('a.') and p.dim() < 2]
        decay_b   = [p for n, p in param_dict.items() if n.startswith('b.') and p.dim() >= 2]
        nodecay_b = [p for n, p in param_dict.items() if n.startswith('b.') and p.dim() < 2]
    
        optim_groups = [
            {'params': decay_a,   'weight_decay': weight_decay, 'lr': lr_a},
            {'params': nodecay_a, 'weight_decay': 0.0,          'lr': lr_a},
            {'params': decay_b,   'weight_decay': weight_decay, 'lr': lr_b},
            {'params': nodecay_b, 'weight_decay': 0.0,          'lr': lr_b},
        ]
    
        for name, params in zip(
            ['decay(A)', 'nodecay(A)', 'decay(B)', 'nodecay(B)'],
            [decay_a, nodecay_a, decay_b, nodecay_b]
        ):
            n_params = sum(p.numel() for p in params)
            print(f"{name}: {len(params)} tensors, {n_params:,} parameters")
    
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
    
        self.optimizer = torch.optim.AdamW(optim_groups, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")
        import math

        total_steps = self.total_step_count
        
        # ---------------------------
        # group A: self.wm schedule
        # ---------------------------
        wm_initial_lr = 1e-4         # set this to the initial lr you want for wm
        wm_plateau_lr = 5e-5
        wm_plateau_steps = max(1, int(total_steps * 0.05))
        wm_plateau_factor = wm_plateau_lr / wm_initial_lr
        
        def lr_lambda_a(step):
            if step < wm_plateau_steps:
                # linear decay from initial_lr to plateau_lr over first 5%
                progress = step / max(1, wm_plateau_steps - 1)
                return 1.0 - (1.0 - wm_plateau_factor) * progress
            return wm_plateau_factor
        
        # ---------------------------
        # group B: action_gen schedule
        # ---------------------------
        action_initial_lr = 3e-4     # set this to 1e-4
        action_min_lr = 8e-5
        action_min_factor = action_min_lr / action_initial_lr
        
        def lr_lambda_b(step):
            t = min(step, total_steps - 1)
            return action_min_factor + (1.0 - action_min_factor) * (
                1.0 + math.cos(math.pi * t / total_steps)
            ) / 2.0
        
        # Apply per-group lambdas
        # optimizer param groups order:
        # [decay_a, nodecay_a, decay_b, nodecay_b]
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=[
                lr_lambda_a,
                lr_lambda_a,
                lr_lambda_b,
                lr_lambda_b,
            ]
        )
        #return optimizer    
    def forward(self,state,previous_reward,previous_stats):
        with torch.no_grad():
            state=self.vae.normalizing_encode(state)
        #print("state shape",state.shape)
        self.episodic_memory.append(state.to("cpu"))
        
        self.df_buffer.extend(previous_stats) 
        #if self.previous_reroll:
            #previous_reward-=0.2
        
        #act=self.abstractor.abs_gen(state,previous_reward)
        act=2 if random.random()<0.75 else 8 
       # print("=============act",act)
       # print("===============action plan",self.action_plan)
        if len(self.action_plan)==0:
            act=2
        if act==7:
           # print("in act 5")
            self.previous_reroll=False
            action=self.action_plan[0]
            self.action_plan=self.action_plan[1:]
            
        elif act <7:
           # print("in other acts")
          with torch.no_grad():
            self.previous_reroll=True
            abstraction=self.abstraction[0]############## test##########################################  ######### ############ #############
        
            
            self.target_seq=self.plan(state,abstraction)#,best_path_recall)
            #print(self.target_seq.shape)
            #print("target seq shape",self.target_seq.shape)
            self.wm(self.target_seq, torch.tensor([abstraction[-1]]), torch.tensor([1]),torch.tensor([[0.,0.]]),mask=torch.ones(401,401).to("cuda"))#reward_max
            self.action_plan=self.action_gen.generate(self.wm.kv[::2], bos_id=5, eos_id=6,
                          max_new_tokens=abstraction[-1]*4+1, temperature=0.9, top_p=0.9)[0]
           # print(abstraction[-1]*4+2)
            #print("just_planned",self.action_plan)
            action=self.action_plan[1]
            self.action_plan=self.action_plan[2:]
        if act == 8:
            action=random.randint(0,5)
        #print("act:",act)
        return int(action) 


# Example: increases until x=5, then stays at 5
rewardlist=[]
for x in range(0, 150):
    rewardlist.append(math.floor(piecewise_plateau(x)))        
config["reward_list"]=rewardlist        

import pandas as pd
import copy
perry=agent(config)
perry.to("cuda")
perry.abstractor.to("cuda")
perry.action_gen.to("cuda")
import time
st=time.time()
print(perry(torch.rand(1,3,1,160,160).to("cuda"),previous_reward=0.2,previous_stats=[{"index":0,"reward":0,"lives":0,"frame_number":0,"episode":0,"action":5}]))
print(perry.target_seq.shape)
time.time()-st
perry.configure_optimizers()
import gymnasium as gym
import ale_py
import numpy as np
from PIL import Image
from IPython.display import display, clear_output
import torch
from torchvision import transforms

resize = transforms.Resize((160, 160))  # (H, W)

def preprocess_state(state):
    state=torch.tensor(state)[:175,:,:]
    state=rearrange(state,"h w c -> c h w")
    state=resize(state)/255
    state=state.unsqueeze(1).unsqueeze(0)
    return state

gym.register_envs(ale_py)

ACTION_MAP = {
    'up': 1, 'w': 1,
    'right': 2, 'd': 2,
    'left': 3, 'a': 3,
    'down': 4, 's': 4,
    'stay': 0, 'noop': 0, '': 0,
}
for epi in range(0,100):
    env = gym.make('ALE/MsPacman-v5', render_mode="rgb_array", frameskip=1)
    obs, info = env.reset()
    perry.episodic_memory=[]
    perry.df_buffer=[]
    # Show initial frame as an image, not an array
    #clear_output(wait=True)
    #display(Image.fromarray(obs))
    
    # Skip the no-op phase (optional, keep if you need it)
    for i in range(280):
        obs, reward, terminated, truncated, info = env.step(0)
    
    terminated = False
    truncated = False
    buffer=[]
    action=0
    rewardsfull=0
    while not (terminated or truncated):
        #cmd = input("Action: ").strip().lower()
        #if cmd == 'quit':
            #break
    
       # action = ACTION_MAP.get(cmd)
        if action is None:
            print("Unknown action – use u/d/l/r or up/down/left/right.")
            continue
        
        # Apply the action once (no inner loop unless you really want 5 identical moves)
        buff8=[]
        buff8img=[]
        rew8=0
        for i in range(8):
            obs, reward, terminated, truncated, info = env.step(action)
            buff8img.append(preprocess_state(obs))
            rew8+=reward
            
            buff8.append({
            
            'reward': reward,
            'lives':info["lives"],
            "frame_number":info["frame_number"],
            "episode":epi,
            "action":action
            })
        rewardsfull+=rew8
        state=torch.cat(buff8img,dim=2).max(dim=2,keepdim=True)[0]
        # Show the resulting frame
        action=perry(state.to("cuda"),rew8,buff8)
        if action >5:
            action=0
        
    
    env.close()
    print("full reward of this episode is:",rewardsfull)
    perry.save_info(epi)
    perry.decay=0.9+min(epi*0.099/60,0.099)
    perry.train()
    if epi&9==0:
        grandstate={
            
            "wmtrain":perry.training_state,
            "wmema":perry.shadow,
            "actiongen":perry.action_gen.state_dict(),
            "abstractor":perry.abstractor.state_dict(),
            "memory":perry.memory.episodes,
            "optimizer":perry.optimizer.state_dict(),
            "absopt":perry.abstractor.optimizer.state_dict(),
           
            "scheduler":perry.scheduler.state_dict(),
            "scaler":perry.scaler.state_dict(),
            "rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state(),
            
        }
        torch.save(grandstate, "./cp/cp"+str(epi%2)+".pth")
        perry.memory.df.to_csv("./cp/memorydf"+str(epi%2)) 
        
if terminated:
    print("Game over (Ms. Pac-Man died).")
elif truncated:
    print("Game truncated (time limit reached).")