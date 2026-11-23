import torch
import torch 
import torch.nn as nn
import random
import torch
from torch.utils.data import Dataset,DataLoader
from tqdm.auto import tqdm
import math
from torch.nn.utils.rnn import pad_sequence
from torch.amp import GradScaler, autocast
import sys
sys.path.append("..//../")
from models.agent_files.auxilary_functions import  *
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)
import torch
import time

import time

def timed_iter(iterable, label="iter", every=1, total=None):
    """
    Yield items from `iterable`, printing throughput (iter/sec) every `every` iterations.

    Args:
        iterable: anything you'd normally loop over
        label:    prefix for the log line
        every:    print every N iterations
        total:    optional total count (for ETA). If None, tries len(iterable).
    """
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None

    t_start = time.perf_counter()
    t_last = t_start

    for i, item in enumerate(iterable, 1):
        yield item

        if i % every == 0:
            now = time.perf_counter()

            window_dt  = now - t_last       # time since last print
            overall_dt = now - t_start      # time since start

            win_rate = every / window_dt           # iter/sec over the last window
            avg_rate = i / overall_dt              # iter/sec over the whole run
            t_last = now

            msg = f"[{label}] iter {i}"
            if total:
                msg += f"/{total}"
            msg += (f" | window {win_rate:7.2f} it/s"
                    f" | avg {avg_rate:7.2f} it/s")

            if total:
                remaining = total - i
                eta = remaining / avg_rate if avg_rate > 0 else float("inf")
                msg += f" | ETA {eta:.1f}s"

            print(msg, flush=True)
def make_masked_sequences(x):
    """
    x: (B, C, T, H, W)
    returns: (B, T, C, T, H, W) where out[b, i] has frames [0..i-1] zeroed.
    """
    B, C, T, H, W = x.shape
    
    # Expand to (B, T_copy, C, T, H, W)
    out = x.unsqueeze(1).expand(B, T, C, T, H, W).clone()
    
    # Build a mask over the T-frame axis: mask[i, t] = 1 if t >= i (keep), else 0
    t_idx = torch.arange(T, device=x.device)
    mask = (t_idx[None, :] >= t_idx[:, None]).float()   # (T, T)
    
    # Reshape for broadcasting: (1, T, 1, T, 1, 1)
    mask = mask.view(1, T, 1, T, 1, 1)
    
    out = out * mask
    return out

# If you want it flattened to (B*T, C, T, H, W):
def make_masked_sequences_flat(x):
    B, C, T, H, W = x.shape
    out = make_masked_sequences(x)              # (B, T, C, T, H, W)
    return out.reshape(B * T, C, T, H, W)

def collate_fn(batch):
    # batch is a list of tuples: [(v1, v2, v3, ids), (v1, v2, v3, ids), ...]
    # Separate the four elements
    v1_list, v2_list, v3_list, input_ids_list=zip(*batch)#,v12_list, v22_list, v32_list = zip(*batch)

    # --- Handle the first three values ---
    # If they are tensors of the same shape, just stack them.
    # Here we assume v1, v2, v3 are either scalars or fixed-size tensors.
    v1 = torch.stack(v1_list) if isinstance(v1_list[0], torch.Tensor) else torch.tensor(v1_list)
    v2 = torch.stack(v2_list) if isinstance(v2_list[0], torch.Tensor) else torch.tensor(v2_list)
    v3 = torch.stack(v3_list) if isinstance(v3_list[0], torch.Tensor) else torch.tensor(v3_list)
    '''v12 = torch.stack(v12_list) if isinstance(v12_list[0], torch.Tensor) else torch.tensor(v12_list)
    v22 = torch.stack(v22_list) if isinstance(v22_list[0], torch.Tensor) else torch.tensor(v22_list)
    v32 = torch.stack(v32_list) if isinstance(v32_list[0], torch.Tensor) else torch.tensor(v32_list)'''
    # --- Dynamic padding for input_ids ---
    # Convert to list of tensors if not already
    input_ids = list(input_ids_list)
    # Pad to the maximum length in this batch
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=19)
    # Create attention mask: 1 for real tokens, 0 for padding
    attention_mask = (input_ids_padded != 19).long()

    # --- Create labels for causal LM ---
    # Labels = input_ids (the loss will be computed with the standard shift)
   

    # Return a dict (or tuple) with everything needed for the model
    return v1,v2,v3,input_ids_padded,attention_mask
import random
import numpy as np
def worker_init_fn1(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    seed = worker_info.seed  # unique per worker, per epoch if using a base seed
    np.random.seed(seed % 2**32)
    random.seed(seed)








import kornia.augmentation as K
from kornia.augmentation.container import VideoSequential



aug_list = VideoSequential(
    # 1. Blur (mimics over-smoothing from few-step sampling)
    K.RandomGaussianBlur(
        kernel_size=(3, 7), 
        sigma=(0.1, 1.5), 
        p=0.3,  # Apply to 40% of samples
        same_on_batch=False  # Per-sample parameters
    ),
    # 2. Additive noise (mimics sensor/VAE noise)
    K.RandomGaussianNoise(
        mean=0.0, 
        std=0.05, 
        p=0.3,  # Apply to 30% of samples
        same_on_batch=False
    ),
    # 3. Brightness/Contrast (mimics color shifts)
    K.RandomBrightness(
        brightness=(0.8, 1.2), 
        p=0.3, 
        same_on_batch=False
    ),
    # 4. JPEG compression (mimics decoder artifacts)
    
    data_format="BCTHW",  # Specify your tensor format
    same_on_frame=True    # Apply the same transform to all frames in a clip
)



import torch

def expectile_loss(y_true, y_pred, tau):
    """
    y_true: (B, 1)
    y_pred: (B, 1)
    tau: float in (0, 1)
    returns: scalar loss
    """
    e = y_true - y_pred
    weight = torch.abs(tau - (e < 0).float())
    return (weight * e ** 2).mean()


def quantile_loss(y_true, y_pred, q):
    """
    y_true: (B, 1)
    y_pred: (B, 1)
    q: float in (0, 1)
    returns: scalar loss
    """
    e = y_true - y_pred
    return torch.maximum(q * e, (q - 1) * e).mean()
    
def quantile_losses_3(y_true, mu_005, mu_05, mu_095):
    """
    y_true: (B, 1)
    mu_01, mu_05, mu_09: (B, 1) predictions for quantiles 0.1, 0.5, 0.9
    returns: (loss_01, loss_05, loss_09), each a scalar tensor
    """
    l005 = quantile_loss(y_true, mu_005, 0.05)
    l05 = F.mse_loss(y_true, mu_05)
    l095 = quantile_loss(y_true, mu_095, 0.95)
    return l005+ l05+ l095


from einops import rearrange
import time
def train(self,wmX=True,actionX=False,fineX=False,EVAL=False,E_load=None):
        
        #dataloader = DataLoader(dataset,batch_size=4,shuffle=True,pin_memory=True )   # speeds up GPU transfer
        self.wm.load_state_dict(self.wm.training_state)
       
        '''for param in self.wm.parameters():##########################################################################################################a 
            param.requires_grad = True
        for param in self.action_gen.parameters():##########################################################################################################a 
            param.requires_grad = True'''
        self.wm.train()
        
        if self.alpha==1:
            acc_steps=1
        elif self.alpha<1 and self.alpha>0 :
            acc_steps=2
        elif self.alpha ==0:
            acc_steps=8
        #self.configure_optimizers()
        #self.configure_schedule()
        use_fp16_scaler = True
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_fp16_scaler)
        lr=self.wm.scheduler.get_last_lr()
        #wm_loss,cls_loss,action_loss=0,0,0
        preds=torch.zeros(0).to("cuda")
        action_TF=torch.zeros(0).to("cuda")
        self.Rlist=[]
        for epoch in range(self.start_epoch,math.floor(self.sleep_epochs)):
            
            g = torch.Generator()
            g.manual_seed(epoch)
            if not EVAL:
                dataloader = DataLoader(self.memory,batch_size=40,collate_fn=collate_fn,shuffle=True,pin_memory=True ,generator=g,num_workers=0, prefetch_factor=None,worker_init_fn=worker_init_fn1,)  
            else:
                dataloader=DataLoader(E_load,batch_size=16,collate_fn=collate_fn,shuffle=True,pin_memory=True ,generator=g,num_workers=0, prefetch_factor=None,worker_init_fn=worker_init_fn1,)  
            #pbar=tqdm(dataloader, desc=f'Epoch {epoch+1}')
            
            action_loss_list=[]
            wm_loss_list=[]
            cls_loss_list=[]
            #A=time.time()
            acc_list=[]
            
            for  x in timed_iter(dataloader, label="train", every=20):#pbar:
                ####### wm train################################
                im,hops,reward,action_seq,attention_mask=[el.to("cuda") for el in x]
                reward=reward.to(torch.float)
                
                #print(action_seq.shape)
                
                r=torch.nn.functional.tanh(reward/(hops))
               # r=torch.cat([reward,torch.ones(reward.size(0),1).to("cuda")],dim=1)


               # HB = im.size(0)//2
                
                
                im=im.squeeze(1)
               
                if random.random()<0.1:
                    hops = torch.where(hops == 1, 1,
                    torch.where(hops <= 6, 4, torch.where((hops <= 14), 12, torch.where (hops<=40,36,64))))
                   
                #print("batch shape i h r a",im.shape,hops.shape,reward.shape,action_seq.shape)
                with autocast("cuda",dtype=torch.bfloat16):
                   
                ########################action gen trai ##################################
                    if wmX:

                        M=(torch.rand(im.size(0))<0.5).to(im.device)
                        #print(im.shape,hops.shape,r.shape,M.shape)
                        wm_loss=alphaflow_loss(self.wm,im,hops,r,op_mode=M)
    

                        wm_loss_list.append(wm_loss.item())




                        ###########################################################################################################
                        
                    
                    
                    #############################################################################################################################################################################
                    
                    
                #print(loss.item())
                
                loss=wm_loss
                #loss=action_loss
                if self.step_count%200==0 :
                    #print("accuracy shape",preds.shape,action_TF.shape,preds,action_TF)
                    
                    print("wm loss",sum(wm_loss_list)/(len(wm_loss_list)+0.00001))
                   
                    print(lr)
                    alpha = alpha_schedule(int(self.wm.opt_step_count), RFLossArgs)
                    print(alpha)
                    self.avg_loss_wm=sum(wm_loss_list)/(len(wm_loss_list)+0.00001)
                  
                    self.lr_log=lr
                    self.alpha=alpha
                  
                                      # should be True
                
                # after backward:
               
                loss = loss / acc_steps
                self.scaler.scale(loss).backward()
               
                #loss.backward()
                if not EVAL:
                    self.step_count += 1
                #pbar.set_postfix(a_loss=sum(action_loss_list)/(len(action_loss_list)+0.00001),lr=lr)
                if self.step_count % acc_steps == 0 and not EVAL:
                    # ---------- NULL‑PROOF: gradient clipping ----------
                    self.scaler.unscale_(self.wm.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.wm.parameters(), max_norm=0.8)
                    self.scaler.step(self.wm.optimizer)
                    self.scaler.update()
                    self.wm.optimizer.zero_grad()
                    self.wm.scheduler.step()
                    self.wm.update_ema()
                    #print("doo bee do bee do ba dooo be doobe doooba . PERRYYY!!!!")
                    lr=self.wm.scheduler.get_last_lr()
                    self.wm.opt_step_count+=1
                    #time.sleep(0.1) 
               
                
        self.wm.training_state =  {k: v.cpu().clone() for k, v in self.wm.state_dict().items()}
        self.wm.load_state_dict(self.wm.shadow)
        self.wm.eval()
        
        
import torch
import torch.nn.functional as F


def age_weighted_loss(
    logits: torch.Tensor,        # (B, C) raw model outputs (pre-softmax)
    labels: torch.Tensor,        # (B,)   int64 class indices
    ages: torch.Tensor,          # (B,)   float, squished to [-1, +1]
    tau: float = 1.0,            # temperature: smaller => elderly opinion dominates harder
    floor: float = 0.0,          # e.g. 0.05 to mix in uniform and cap confidence
) -> torch.Tensor:
    """
    Soft cross-entropy whose target distribution is tilted by annotator age.

    - age > 0 (elderly): pushes probability *toward* the annotated class
    - age < 0 (young) : pushes probability *away* from the annotated class
    - age = 0         : uniform target, sample is effectively ignored

    Bounded, stable, and differentiable end-to-end.
    """
    B, C = logits.shape
    device = logits.device

    ages = ages.to(device=device, dtype=logits.dtype)
    labels = labels.to(device=device, dtype=torch.long)

    # Signed score vector: only the annotated class is nonzero.
    scores = torch.zeros(B, C, device=device, dtype=logits.dtype)
    scores.scatter_(1, labels.unsqueeze(1), ages.unsqueeze(1))

    # Turn signed scores into a proper target distribution.
    q = F.softmax(scores / tau, dim=-1)            # (B, C)

    if floor > 0.0:
        q = (1.0 - floor) * q + floor / C

    # Soft cross-entropy against q. log_softmax is the numerically stable form.
    logp = F.log_softmax(logits, dim=-1)           # (B, C)
    loss = -(q * logp).sum(dim=-1).mean()
    return loss



def collate_fn2(batch):
    # batch is a list of tuples: [(v1, v2, v3, ids), (v1, v2, v3, ids), ...]
    # Separate the four elements
    v1_list, v2_list, v3_list, input_ids_list = zip(*batch)

    # --- Handle the first three values ---
    # If they are tensors of the same shape, just stack them.
    # Here we assume v1, v2, v3 are either scalars or fixed-size tensors.
    v1 = torch.stack(v1_list) if isinstance(v1_list[0], torch.Tensor) else torch.tensor(v1_list)
    v2 = torch.stack(v2_list) if isinstance(v2_list[0], torch.Tensor) else torch.tensor(v2_list)
    v3 = torch.stack(v3_list) if isinstance(v3_list[0], torch.Tensor) else torch.tensor(v3_list)

    # --- Dynamic padding for input_ids ---
    # Convert to list of tensors if not already
    input_ids = list(input_ids_list)
    # Pad to the maximum length in this batch
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=7)
    # Create attention mask: 1 for real tokens, 0 for padding
    attention_mask = (input_ids_padded != 7).long()

    # --- Create labels for causal LM ---
    # Labels = input_ids (the loss will be computed with the standard shift)
   

    # Return a dict (or tuple) with everything needed for the model
    return v1,v2,v3,input_ids_padded,attention_mask




