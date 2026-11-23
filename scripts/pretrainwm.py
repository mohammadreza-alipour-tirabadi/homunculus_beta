import os
import types
#os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import json
import sys
import inspect
import torch,torchvision
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader
from einops import rearrange
from torchvision.utils import make_grid

sys.path.append("../")
from models.agent_files.memory import primitive_memory
import yaml
with open('..//config/config_agent.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
    print(config)
from models.agent_files.memory import primitive_memory
from models.agent_files.agent import agent

import random  

import pandas as pd
import copy
perry=agent(config)
perry.to("cuda")
#perry.action_gen.to("cuda")
from utils.common import plt_sequence_L




#cpa=torch.load("../../hmncls_code_mean_proc/cp/action_cp/0aX")
def load_matching(model, state_dict, verbose=True):
    model_sd = model.state_dict()
    filtered, skipped = {}, []
    for k, v in state_dict.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape) if k in model_sd else None))
    result = model.load_state_dict(filtered, strict=False)
    if verbose:
        for k, ckpt_shape, model_shape in skipped:
            print(f"skipped {k}: checkpoint {ckpt_shape} vs model {model_shape}")
        print("missing:", result.missing_keys)
        print("unexpected:", result.unexpected_keys)
    return result
#load_matching(perry.action_gen,cpa["actiongen"])
'''cp=torch.load("../../cp/grand_cp/0a",weights_only=False)#0Xgood")
#cpa=torch.load("../../cp/action_cp/1a")
  # should be t_proj.0.weight, t_proj.0.bias, t_proj.2.weight

#missing, unexpected = perry.wm.load_state_dict(filtered, strict=False)
#print("Missing (randomly initialized):", missing)
#print("Unexpected:", unexpected)
perry.wm.training_state=cp["wmtrain"]
perry.wm.shadow=cp["wmema"]
#perry.action_gen.load_state_dict(cp["actiongen"])
#perry.abstractor.load_state_dict(cp["abstractor"])
#perry.memory.episodes=cp["memory"],
#perry.memory.episodes=perry.memory.episodes[0]
#print(len(self.memory.episodes))
perry.wm.optimizer.load_state_dict(cp["optimizer"])
#perry.scaler.load_state_dict=cp["scaler"]
#perry.abstractor.optimizer.load_state_dict(cp["absopt"])
#perry.memory.img=cp["img"]  
perry.step_count=int(cp["step_count"])
perry.opt_step_count=int(cp["opt_step_count"])


# 1. build the optimizer on the NEW model exactly as you did in training


# 2. grab the saved optimizer state


# sanity check: which params got reset?

perry.scheduler.load_state_dict(cp["scheduler"])
perry.step_count=cp["step_count"]
perry.wm.opt_step_count=cp["opt_step_count"]
#perry.memory.df=pd.read_csv("./cpPH/memorydfmpt1")

perry.wm.load_state_dict(perry.wm.shadow)'''
#perry.wm.eval()
# Freeze all parameters
for param in perry.parameters():##########################################################################################################a 
            param.requires_grad = True


perry.wm.configure_optimizers()
log_path = "trainbossfight.txt"
flag=0
print("cur step",perry.opt_step_count)


perry.avg_loss_wm=1
perry.avg_loss_cls=1
perry.lr_log=1
perry.alpha=1
perry.accuracy=0








Eval=primitive_memory("C:/Users/moham/Desktop/QM/dataset/bossfight-1M_E/eval/","../../data/bossfight_train_stats.npz",vid_time=4)

from torch.utils.data import Dataset,DataLoader



with open(log_path, "a") as f: 
    for i in range(0,1000):
        
       
    
        
        my_list = [random.randint(0,2780) for i in range(0,300)]#[random.randint(0, 300) for _ in range(45)]
        perry.memory.pre_load_ep(my_list)   
        perry.memory.length=10000
        perry.sleep_epochs=20
        perry.start_epoch=19
        perry.train(wmX=True,actionX=False)
        print("done",i)
        record = {
            "mode":"train",
            "epoch":i,
            "wm_loss": perry.avg_loss_wm,
    
            "lr": perry.lr_log,
            "alpha" : perry.alpha,
          
        }
       # print(record)
        f.write(json.dumps(record, default=lambda x: x.tolist() if isinstance(x, torch.Tensor) else str(x)) + "\n")
        f.flush()   
        
        if i %29==0 :
            #clear_output(wait=True)
            Eval.pre_load_ep([random.randint(0,290) for i in range(60)])
           
            perry.train(wmX=True,actionX=False,EVAL=True,E_load=Eval)
            record = {
            "mode":"eval",
            "epoch":i,
            "wm_loss": perry.avg_loss_wm,
          
            "lr": perry.lr_log,
            "alpha" : perry.alpha,
          
            }
            f.write(json.dumps(record) + "\n")
            f.flush()   
            if perry.alpha <1:
                break
            if perry.alpha>0:
                postfix="a"
            else:
                postfix="b"
            grandstate={#######################cautionnnnnnnnnnnn #########################################


                
            "wmtrain":perry.wm.training_state,
            "wmema":perry.wm.shadow,
            #"actiongen":perry.action_gen.state_dict(),
            #"abstractor":perry.abstractor.state_dict(),
            #"memory":perry.memory.episodes,
            "wm optimizer":perry.wm.optimizer.state_dict(),
            #"absopt":perry.abstractor.optimizer.state_dict(),
            #"img":perry.memory.img,
            "step_count":perry.step_count,
            "opt_step_count":perry.wm.opt_step_count,
            "scheduler":perry.wm.scheduler.state_dict(),
            "scaler":perry.scaler.state_dict(),
            "rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state(),
            
            }
            
            
            torch.save(grandstate, config["grand_cp_path"]+str(i%2)+postfix)
            
            state=Eval[0][0][:,:1,:,:].unsqueeze(0).to("cuda")
            perry.wm.num_steps=50
            #print(state.shape)
            state=torch.cat([state,torch.randn(1,3,3,64,64).to("cuda")],dim=2)
            #print(state.shape)
            y=perry.wm.euler_sample(state.to("cuda"),torch.tensor([4]).to("cuda"),torch.tensor([0.7]).to("cuda"),"cuda",[1,4]).float()
            rearranged = rearrange(perry.memory.denormalize(y.cpu()), "b c t h w -> (b t) c h w")
            # Scale from [-1,1] to [0,1] and clamp
            ims_final = rearranged 
            
            grid = make_grid(ims_final, nrow=4)
            img = torchvision.transforms.ToPILImage()(grid)
            img.save(os.path.join(config["sample_path"]+"/", f' latent x0_{perry.step_count}.png'))
            img.close()
        
            # ----- Decoded image (VAE output) -----
            
            
            #if perry.alpha ==0:
                #break
print("done")