import os
import types
#os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import sys
import inspect
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader
import copy
import torchvision
from einops import rearrange
from models.agent_files.action import  VideoTransformer
from models.agent_files.auxilary_functions import *


print("jhgmhjg,jg,yjg")
from models.agent_files.train import train#,train_fine
import torch 
import torch.nn as nn
import random
import torch
from torch.utils.data import Dataset
import random

from models.agent_files.optim import agent_optim
#from agent.agent_modules import  *
from torch.utils.data import Dataset
from models.agent_files.wm import DiTagent
from models.agent_files.memory import primitive_memory
class agent(agent_optim,nn.Module):
    def __init__(self,config):
        super(agent,self).__init__()
        #self.vae=AutoencoderKL.from_pretrained(config["vae_path"])
        self.wm=DiTagent(config["dit_params"])
        
        
        self.memory=primitive_memory("C:/Users/moham/Desktop/QM/dataset/bossfight-1M_E/bossfight/","C:/Users/moham/Desktop/QM/data/bossfight_train_stats.npz",vid_time=4)
        
        
       
        self.target_seq=None
        self.reward_list=config["reward_list"]
    
        self.action_plan=[]
        
        ############### ema start ##################
     
       
       
      
     
        self.device="cuda"
        self.total_step_count=config["sleep"]["total_step_count"]
        self.sleep_epochs=config["sleep"]["epochs"]
        self.step_count=0
        self.opt_step_count=0
        self.train = types.MethodType(train, self)
       
        self.counter = -1
        self.current_goal=0
        self.target_seq=torch.rand(1,3,0,64,64)
        self.log=[]
        #self.counter=10
        self.life_mask=None
        self.alpha=1
        #return optimizer  
    
        
    
    def forward(self,state,previous_reward=None,previous_stats=None,dedicated_action_gen=False,G=20):
           
        self.memory.episodic_memory.append(state.to("cpu"))
        state=state.to("cuda")
        if self.counter<=0:
            with torch.no_grad():
                if dedicated_action_gen:
                    self.target_seq=self.wm.Qplan(state,sample_depth=[2],sample_width=32,action_gen=self.action_gen,G=G)[0]#,best_path_recall)
                else:
                    self.target_seq=self.wm.Qplan(state,sample_depth=[2],sample_width=32)[0]
                self.counter=2
        
        self.counter-=1
        if dedicated_action_gen:
            actions=self.action_gen.predict_inverse_dynamics(self.target_seq[:,:,:1].to("cuda"),self.target_seq[:,:,1:2].to("cuda"))
        else:
            actions=self.wm.state_meta(self.target_seq[:,:,:2].to("cuda"),hops=None,mode="Action_gen")
        return actions 


