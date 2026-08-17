import torch
import torch 
import torch.nn as nn
import random
import torch
from torch.utils.data import Dataset,DataLoader
from tqdm.notebook import tqdm
import math
from torch.nn.utils.rnn import pad_sequence
from torch.amp import GradScaler, autocast
import sys
sys.path.append("../")
from models.auxilary_functions import  rectified_flow_loss
def collate_fn(batch):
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
import torch
import torch 
import torch.nn as nn
import random
import torch
from torch.utils.data import Dataset,DataLoader
from tqdm.notebook import tqdm
import math
from torch.nn.utils.rnn import pad_sequence
from torch.amp import GradScaler, autocast
import sys
sys.path.append("../")
from models.auxilary_functions import  rectified_flow_loss
from notebooks_train_flow.sp100 import *
def train(self):
        
        #dataloader = DataLoader(dataset,batch_size=4,shuffle=True,pin_memory=True )   # speeds up GPU transfer
        self.wm.load_state_dict(self.training_state)
        self.wm.train()
        self.action_gen.train()
        acc_steps=2
        #self.configure_optimizers()
        #self.configure_schedule()
        use_fp16_scaler = True
        self.scaler = torch.cuda.amp.GradScaler(enabled=use_fp16_scaler)
        lr=self.scheduler.get_last_lr()
        for epoch in range(0,math.floor(self.sleep_epochs)):
            
            g = torch.Generator()
            g.manual_seed(epoch)
            dataloader = DataLoader(self.memory,batch_size=16,collate_fn=collate_fn,shuffle=True,pin_memory=True ,generator=g,num_workers=4, prefetch_factor=2,worker_init_fn=worker_init_fn1,)  
            pbar=tqdm(dataloader, desc=f'Epoch {epoch+1}')
            for batch_idx, x in enumerate(pbar):
                ####### wm train################################
                im,hops,reward,action_seq,attention_mask=[el.to("cuda") for el in x]
                reward=reward.to(torch.float)
                #print(action_seq.shape)
                reward=torch.nn.functional.tanh(reward/1000).unsqueeze(1)
                r=torch.cat([reward,torch.ones(reward.size(0),1).to("cuda")],dim=1)
                im=im.squeeze(1)
                hops = torch.where(hops == 1, 1,
                torch.where(hops <= 10, 4, torch.where(hops <= 32, 12, 36)))
                
                with autocast("cuda"):
                   
                ########################action gen trai ##################################
                    loss=rectified_flow_loss(self.wm,im,hops,r)
                
                    _,cls=self.wm(im,torch.ones(r.size(0)).to("cuda"),hops,torch.zeros_like(r).to(im.device),mask=torch.ones(im.size(0),1,401,401).to(im.device))#reward_max
                    #print(cls.shape)
                    #break
                    loss+=torch.nn.functional.mse_loss(cls.squeeze(1),r[:,:1])
                        
                    #print(i[0].shape,i[1].shape,i[2].shape)
                   # _,cls=self.wm(im.squeeze(1),torch.ones(reward.size(0)).to("cuda")*52,hops,torch.zeros_like(reward))#reward_max
                    #print(cls.shape)
                    #break
                    kv=[kv.detach() for kv in self.wm.kv[::2]]
                    seq_pred=self.action_gen(kv,action_seq[:,:-1].to("cuda"),attention_mask[:,:-1]).transpose(2,1)
                    #print(seq_pred.shape)
                    loss+=nn.functional.cross_entropy(seq_pred,action_seq[:,1:],ignore_index=7)#+nn.functional.mse_loss(cls.squeeze(1),reward[:,:1])
                #print(loss.item())
                loss = loss / acc_steps
                self.scaler.scale(loss).backward()
                #loss.backward()
                self.step_count += 1
                
                if self.step_count % acc_steps == 0:
                    # ---------- NULL‑PROOF: gradient clipping ----------
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.wm.parameters(), max_norm=0.8)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.scheduler.step()
                    self.update_ema()
                    #print("doo bee do bee do ba dooo be doobe doooba . selfYYY!!!!")
                    lr=self.scheduler.get_last_lr()
                pbar.set_postfix(loss=loss.item(),lr=lr)  
            if epoch%9==0:
                #im=im[:2]
                self.wm.euler_sample(self.wm,"./p/"+str(self.step_count),perry.vae,im[:2],hops[:2],
             r[:2],"cuda",base_mask=base_mask)
                self.training_state =  {k: v.cpu().clone() for k, v in self.wm.state_dict().items()}
                grandstate={#######################cautionnnnnnnnnnnn #########################################
                    
                    "wmtrain":self.training_state,
                    "wmema":self.shadow,
                    "actiongen":self.action_gen.state_dict(),
                    "abstractor":self.abstractor.state_dict(),
                    "memory":self.memory.episodes,
                    "optimizer":self.optimizer.state_dict(),
                    "absopt":self.abstractor.optimizer.state_dict(),
                   
                    "scheduler":self.scheduler.state_dict(),
                    "scaler":self.scaler.state_dict(),
                    "rng":torch.get_rng_state(),
                    "cuda_rng":torch.cuda.get_rng_state(),
                    
                }
                torch.save(grandstate, "./cp/cp"+str(epoch%2)+".pth")
                self.memory.df.to_csv("./cp/memorydfmpt"+str(epoch%2))
                
        self.training_state =  {k: v.cpu().clone() for k, v in self.wm.state_dict().items()}
        self.wm.load_state_dict(self.shadow)
        self.wm.eval()
        self.action_gen.eval()
        self.sleep_epochs+=0.3