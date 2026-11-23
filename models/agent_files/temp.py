import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import json
import types
import imageio
import sys
import inspect
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader
from einops import rearrange
import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)
sys.path.append("..//../")
import torch
import numpy as np
import time
import subprocess


def get_gpu_temperature(gpu_id=0):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", str(gpu_id),
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits"
        ],
        text=True
    )
    return float(result.strip())

def throttle_delay(temp):
    if temp >= 85:
        return 2.0       # critical: slow down heavily
    elif temp >= 80:
        return 0.5       # hot
    elif temp >= 75:
        return 0.01       # warm
    else:
        return 0.0       # normal
from IPython.display import Video, display

def decode_latents_to_video(
    latents,           # shape (1, 3, T, 40, 40)
    vae,
    chunk_size=8,       # number of frames decoded per call
    output_path="output.mp4",
    fps=24,
    device="cuda",
):
    """
    Decodes a (1, 3, T, 40, 40) latent video tensor using vae.denormalizing_decode,
    which expects/returns shape (1, 3, B, 40, 40) -> (1, 3, B, H, W), floats in [0, 1].
    Chunks over T to avoid OOM, then saves + displays as mp4 in Jupyter.
    """
    assert latents.dim() == 5 and latents.shape[0] == 1 and latents.shape[1] == 3, \
        "expected shape (1, 3, T, 40, 40)"

    T = latents.shape[2]
    decoded_chunks = []

    vae.eval()
    with torch.no_grad():
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            chunk = latents[:, :, start:end, :, :].to(device)  # (1, 3, chunk_T, 40, 40)

            out = vae.denormalizing_decode(chunk)  # -> (1, 3, chunk_T, H, W), floats in [0, 1]

            if hasattr(out, "sample"):
                out = out.sample

            decoded_chunks.append(out.cpu())

            del chunk, out
            torch.cuda.empty_cache()

    video = torch.cat(decoded_chunks, dim=2)        # (1, 3, T, H, W)
    video = video.squeeze(0)                        # (3, T, H, W)
    video = video.permute(1, 2, 3, 0)                # (T, H, W, C)

    # [0, 1] float -> [0, 255] uint8
    video = video.clamp(0, 1)
    video = (video * 255).round().byte().numpy()     # (T, H, W, C) uint8

    # save as mp4
    imageio.mimwrite(output_path, video, fps=fps, quality=8)

    # display inline in the notebook
    #display(Video(output_path, embed=True))

    return video  # numpy array (T, H, W, C), uint8# numpy array (T, H, W, C), uint8, in case you want it further

import yaml
with open('..//../config/config_agent.yaml', 'r') as file:
    try:
        config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(exc)
    print(config)
from models.agent_files.memory import primitive_memory
from models.agent_files.agent import agent
  

import pandas as pd
import copy
perry=agent(config)
perry.to("cuda")
perry.abstractor.to("cuda")
perry.action_gen.to("cuda")
cpa=torch.load("../../cp/grand_cp/90.pth")
cp=torch.load("../../cp/grand_cp/temp3.pth")
perry.configure_optimizers()

perry.training_state=cp["wmtrain"]
perry.shadow=cp["wmema"]
perry.action_gen.load_state_dict(cpa["actiongen"])
#perry.abstractor.load_state_dict(cp["abstractor"])
#perry.memory.episodes=cp["memory"],
#perry.memory.episodes=perry.memory.episodes[0]
#print(len(self.memory.episodes))
perry.optimizer.load_state_dict(cpa["optimizer"])
#perry.abstractor.optimizer.load_state_dict(cp["absopt"])
#perry.memory.img=cp["img"]  
perry.scheduler.load_state_dict(cpa["scheduler"])

#perry.memory.df=pd.read_csv("./cpPH/memorydfmpt1")    
perry.wm.load_state_dict(perry.shadow)
perry.wm.eval()
for param in perry.wm.parameters():
    param.requires_grad = True
#perry.action_gen.eval()
#perry.sleep_epochs+=0.3
import random
from models.agent_files.train import action_train


from models.agent_files.token_sampler import sample_next_token
class MHIPool(torch.nn.Module):
    """Recency-weighted max-pool over a window of frames (Motion History Image)."""
    def __init__(self, window: int, decay: float):
        super().__init__()
        weights = decay ** torch.arange(window - 1, -1, -1, dtype=torch.float32)
        # shape (T,1,1,1) so it broadcasts over (T,H,W,C)
        self.register_buffer("weights", weights.view(window, 1, 1))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (T,H,W,C) float
        weighted = frames[:,:,:,:,:] * self.weights
        #print(weighted.shape)
        trace, _ = weighted.max(dim=2,keepdim=True)  # (H,W,C)
        return trace


mhi = MHIPool(8, 0.9).to("cpu")
import sys
import types
import inspect
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader

#from models.DiTagent import DiTagent

from einops import rearrange


#from models.memory import primitive_memory wwwwwwwwwwwww
from models.bandit import OnlineBanditAgent


import gymnasium as gym
import ale_py
import numpy as np
from PIL import Image
from IPython.display import display, clear_output
import torch
from torchvision import transforms
from utils.palette_wrapper import PaletteRemapWrapper
resize = transforms.Resize((160, 160))  # (H, W)

def preprocess_state(state):
    state=torch.tensor(state)[:175,:,:]
    state=rearrange(state,"h w c -> c h w")
    state=resize(state)/255
    state=state.unsqueeze(1).unsqueeze(0)
    return state
import gymnasium as gym, ale_py
##from utils.palette_wrapper import PaletteRemapWrapper
gym.register_envs(ale_py)
reward_list=[]
ACTION_MAP = {
    'up': 1, 'w': 1,
    'right': 2, 'd': 2,
    'left': 3, 'a': 3,
    'down': 4, 's': 4,
    'stay': 0, 'noop': 0, '': 0,
}
for epi in range(0,100):
    #env = gym.make('ALE/MsPacman-v5', render_mode="rgb_array", frameskip=1)
    
    
   
    env = gym.make("ALE/MsPacman-v5", render_mode="rgb_array", frameskip=1)
    env = PaletteRemapWrapper(env, lut_path="../../lut.json")
    
    
    obs, info = env.reset()
    perry.memory.episodic_memory=[]
    perry.memory.img=[]
    perry.df_buffer=[]
    # Show initial frame as an image, not an array
    clear_output(wait=True)
    #display(Image.fromarray(obs))
    
    buff8img=[]
    # Skip the no-op phase (optional, keep if you need it)
    for i in range(272):
        obs, reward, terminated, truncated, info = env.step(0)
    for i in range(8):
        obs, reward, terminated, truncated, info = env.step(0)
        buff8img.append(preprocess_state(obs))
    terminated = False
    truncated = False
    buffer=[]
    action=0
    rewardsfull=0
    prev_life=3
    perry.target_seq=torch.rand(1,3,0,40,40)
    perry.current_value=0
    skip=64
    cunt=0
    while not (terminated or truncated):
        #cmd = input("Action: ").strip().lower()
        #if cmd == 'quit':
            #break
        
       # action = ACTION_MAP.get(cmd)
        if action is None:
            print("Unknown action – use u/d/l/r or up/down/left/right.")
            continue
        
        # Apply the action once (no inner loop unless you really want 5 identical moves)
        
        cunt+=1
        
        obs, reward, terminated, truncated, info = env.step(action)
        clear_output(wait=True)
        
        #display(Image.fromarray(obs))
        #if perry.target_seq.size(2)>0:
        #    plt_sequence_L(perry.vae.denormalizing_decode(perry.target_seq))
        buff8img.append(preprocess_state(obs))
        buff8img=buff8img[1:]
        #rew8+=reward
        
        df_entry=[{
        
        'reward': reward,
        'lives':info["lives"],
        "frame_number":info["frame_number"],
        "episode":epi,
        "action":action
        }]
        rewardsfull+=reward
        state=mhi(torch.cat(buff8img,dim=2))
        #plt_sequence_L(extract_pacman_window(state.squeeze()).unsqueeze(1).unsqueeze(0))
        #print(torch.cat(buff8img,dim=2).max(dim=2,keepdim=True)[0].shape)
        #print(state.shape)
        # Show the resulting frame
        #temp = get_gpu_temperature()
        #delay = throttle_delay(temp)
        
        if perry.current_value>-0.8 or skip <0:
            action=perry(state.to("cuda"),reward,df_entry)
            action=int(sample_next_token(action,temperature=0.4))
            skip=64
        else:
            action=0
            skip-=1
        
        #if action >5:
            #action=0
        if prev_life>int(info["lives"]):
            perry.target_seq=torch.rand(1,3,0,40,40)
            prev_life=int(info["lives"])
        #if delay:
        #  time.sleep(delay)
            
    env.close()
    print("full reward of this episode is:",rewardsfull)
    reward_list.append(rewardsfull)
    if epi%5==0:
      with open("list0.4"+str(epi)+".json", "w") as f:
        json.dump(reward_list, f)
    video_np = decode_latents_to_video(
    #latents=torch.cat(perry.memory.episodic_memory,dim=2),   # (1, 3, T, 40, 40)
    latents=torch.cat(perry.memory.episodic_memory,dim=2), 
    vae=perry.vae,
    chunk_size=8,
    output_path="./temp0.4"+str(epi)+".mp4",
    fps=24,
    device="cuda",
     # adjust/remove depending on your VAE
    )
    video_np = decode_latents_to_video(
        #latents=torch.cat(perry.memory.episodic_memory,dim=2),   # (1, 3, T, 40, 40)
        latents=torch.cat([i[0] for i in perry.memory.img],dim=2), 
        vae=perry.vae,
        chunk_size=8,
        output_path="./tempimg0.4"+str(epi)+".mp4",
        fps=8,
        device="cuda",
         # adjust/remove depending on your VAE
    )
    #perry.sleep_epochs-=0.3
     
        
    if terminated:
        print("Game over (Ms. Pac-Man died).")
    elif truncated:
        print("Game truncated (time limit reached).")

