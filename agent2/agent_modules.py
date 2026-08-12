import torch
import torch.nn as nn
from torch.utils.data import Dataset
import  pandas as pd
import random
class ConvDownsampleAttentionBandit(nn.Module):
    def __init__(self,config=False):
        super().__init__()
        if config:
            n_arms, hidden_dim, dropout=config["n_arms"],config["hidden_dim"],config["dropout"]
        else:
            n_arms=5; hidden_dim=64; dropout=0.2
        # Downsampling blocks (keep time = 4, halve H and W twice)
        self.down1 = nn.Sequential(
            nn.Conv3d(3, hidden_dim, kernel_size=3, stride=(1,2,2), padding=1),
            nn.ReLU(),
        )   # (B, hidden_dim, 4, 20, 20)
        self.down2 = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, stride=(1,2,2), padding=1),
            nn.ReLU(),
        )   # (B, hidden_dim, 4, 10, 10)
        self.dropout = nn.Dropout(dropout)
        
        # Per‑arm attention (conv 1x1x1 to get score per position)
        self.arm_attention = nn.ModuleList([
            nn.Conv3d(hidden_dim, 1, kernel_size=1) for _ in range(n_arms)
        ])
        # Small head to convert context vector to scalar reward
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(n_arms)
        ])

    def forward(self, x, arm=None):
        # x: (B, 3, 4, 40, 40)
        f = self.down1(x)
        f = self.down2(f)                     # (B, hidden_dim, 4, 10, 10)
        f = self.dropout(f)
        
        if arm is not None:
            attn = self.arm_attention[arm](f)  # (B, 1, 4, 10, 10)
            B, _, T, H, W = attn.shape
            attn = attn.view(B, -1)           # (B, T*H*W)
            attn = torch.softmax(attn, dim=1) # attention weights
            # Weighted sum of feature vectors
            f_flat = f.view(B, f.shape[1], -1) # (B, hidden_dim, T*H*W)
            context = torch.bmm(f_flat, attn.unsqueeze(-1)).squeeze(-1)  # (B, hidden_dim)
            return self.heads[arm](context)
        else:
            scores = []
            for a in range(len(self.arm_attention)):
                attn = self.arm_attention[a](f)
                B, _, T, H, W = attn.shape
                attn = attn.view(B, -1)
                attn = torch.softmax(attn, dim=1)
                context = torch.bmm(f.view(B, f.shape[1], -1), attn.unsqueeze(-1)).squeeze(-1)
                scores.append(self.heads[a](context))
            return torch.cat(scores, dim=1)

    def predict_with_uncertainty(self, x, n_samples=10, beta=1.0):
        self.train()   # keep dropout active
        preds = []
        for _ in range(n_samples):
            with torch.no_grad():
                q = self.forward(x)
                preds.append(q)
        preds = torch.stack(preds)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0)
        ucb = mean + beta * std
        return ucb.argmax(dim=1), mean, std
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class OnlineBanditAgent(nn.Module):
    def __init__(
        self,
        n_arms=9,
        hidden_dim=64,
        dropout=0.2,
        lr=1e-3,
        accumulate_steps=8,
        epsilon=0.1,
        use_ucb=False,          # if True, uses UCB with dropout MC; else epsilon‑greedy
        ucb_samples=10,
        beta=1.0
    ):
        super(OnlineBanditAgent,self).__init__()
        self.model = ConvDownsampleAttentionBandit(
            config={"n_arms": n_arms, "hidden_dim": hidden_dim, "dropout": dropout}
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.accumulate_steps = accumulate_steps
        self.epsilon = epsilon
        self.use_ucb = use_ucb
        self.ucb_samples = ucb_samples
        self.beta = beta

        # Internal state for remembering the last decision
        self.last_x = None      # tensor of shape (1, 3, 4, 40, 40)
        self.last_arm = None    # integer 0..n_arms-1
        self.step_counter = 0   # counts calls to step (or to learn)
        self.model.train()      # keep dropout active

    def _select_action(self, x):
        """Select an arm for context x, returning arm index (int)."""
        if self.use_ucb:
            # UCB via dropout Monte Carlo
            with torch.no_grad():
                arm, mean, std = self.model.predict_with_uncertainty(
                    x, n_samples=self.ucb_samples, beta=self.beta
                )
            return arm.item().to("cuda")
        else:
            if torch.rand(1) < self.epsilon:
                if torch.rand(1)>0.5:
                        return 8
                    
                return torch.randint(0, self.model.heads.__len__(),(1,)).to("cuda")
                
            else:
                with torch.no_grad():
                    q = self.model(x)           # (1, n_arms)
                return torch.tensor(q.argmax(dim=1).item()).to("cuda")

    def abs_gen(self, x, reward):
        """
        Online learning step:
          - reward: scalar reward obtained from the action taken in the previous step
          - x: new context (pre‑compressed frame sequence) of shape (1, 3, 4, 40, 40)

        Returns: arm (int) to play for the current context x.
        """
        # 1. Learn from the previous interaction (if this is not the very first call)
        if self.last_x is not None and self.last_arm is not None and reward is not None:
            # Forward pass for the chosen arm
            
            pred = self.model(self.last_x, arm=self.last_arm)
            if torch.is_tensor(reward):
                target = reward.detach().reshape(1, 1)
            else:
                target = torch.tensor([[reward]], dtype=torch.float32,device="cuda").detach()
            loss = self.loss_fn(pred, target)
            #print("the error is right")
            # Gradient accumulation: normalise so the total gradient = average loss
            (loss / self.accumulate_steps).backward()

            self.step_counter += 1
            if self.step_counter % self.accumulate_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()

        # 2. Choose new arm for the current context x
        chosen_arm = self._select_action(x)

        # 3. Remember context and action for the next update
        self.last_x = x.detach()
        self.last_arm = chosen_arm

        return chosen_arm

    # Optionally, clean up any remaining accumulated gradients at the end of an episode
    def end_episode(self):
        if self.step_counter % self.accumulate_steps != 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
        self.last_x = None
        self.last_arm = None

class primitive_memory(Dataset):

    def __init__(self,vid_time,length=1000):
        super().__init__()
        
        self.length = length
        self.vid_time=vid_time
        # Keep only movies that are long enough
        self.episodes = []
        self.df=pd.DataFrame()
        self.BOS=torch.tensor([5])
        self.EOS=torch.tensor([6])
        self.pad=torch.tensor([7])
        self.actionseq_len=384#columns=["reward","lives","frame_number","episode","action"])
        print("correct_module")
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Pick a random movie from the filtered list
        n = len(self.episodes)
    
        # Beta(alpha, beta) skewed toward 1 when alpha > beta
        # alpha=2, beta=1 -> mild skew toward higher values
        # alpha=3, beta=1 -> stronger skew toward higher values
        # alpha=1, beta=1 -> uniform (no skew)
        u = random.betavariate(2, 1)
        
        index = int(u * n)
        index = min(index, n - 1)
         # or random.randint(0, len(self.episodes)-1)
        movie = self.episodes[index]
       
        T = movie.size(2)
        max_hop=(T-1)//self.vid_time
        #print("max hop",max_hop)
        hop=random.randint(1,min(self.vid_time**3,max_hop))
        # Random start index such that start + window_size <= T
        window_size=(self.vid_time)*hop
        #print("window size",window_size)
        max_start = T -  window_size
        start = random.randint(0, max_start//hop)
        start=start*hop
        end=(start+window_size)
        # Extract the window and return
        window = movie[:,:, start:end:hop ,:,:]
        #print(start,end)
        df=self.df[self.df["episode"]==index]
        reward=torch.tensor(df.iloc[start*8:end*8]["reward"].sum())
        action_seq=df.iloc[start*8:end*8]["action"]
        action_seq=torch.cat([self.BOS,torch.tensor(action_seq.values)[::8],self.EOS])
        (self.actionseq_len-action_seq.size(-1))
        return window,hop,reward,action_seq
import sys 
import torch
from torch.nn.utils.rnn import pad_sequence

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

from utils.common import plt_sequence_L
# --------------------------------------------------------------------------
from tqdm.notebook import tqdm
from torch.amp import GradScaler, autocast
def sample_timesteps(batch_size: int, device, mode: str = "logit_normal",
                      mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """
    Sample t in (0, 1) for each element of the batch.

    mode="logit_normal": t = sigmoid(z), z ~ N(mean, std)  (SD3 default,
        mean=0, std=1). Concentrates samples around t=0.5 and away from
        the (less informative) extremes near pure noise / pure data.
    mode="uniform": t ~ U(0, 1). Simple baseline, works but is less
        sample-efficient than logit-normal in practice.
    """
    if mode == "uniform":
        t = torch.rand(batch_size, device=device)
    elif mode == "logit_normal":
        z = torch.randn(batch_size, device=device) * std + mean
        t = torch.sigmoid(z)
    else:
        raise ValueError(f"unknown timestep sampling mode: {mode}")
    # keep t away from exact 0 / 1 for numerical safety
    return t.clamp(1e-5, 1.0 - 1e-5)
import math
def piecewise_plateau(x, slope=-0.14, plateau_start=75, plateau_value=-10):
    """
    slope = rate of increase
    plateau_start = x value where plateau begins
    plateau_value = value at plateau
    """
    if x < plateau_start:
        return slope * x
    else:
        return plateau_value
from torch.utils.data import TensorDataset, DataLoader
def rectified_flow_loss(model: nn.Module, x1: torch.Tensor, hops,r,loss_weighting="sd3",device="cuda") -> torch.Tensor:
    """
    x1: clean data batch, shape (B, ...)
    hops: hopsitioning passed straight through to the model (text embeds,
          class labels, or None)
    """
    
    b = x1.shape[0]
    mask_shape=torch.randint(0,2,(b,4)).to(device)
    mask=mask_shape.repeat_interleave(100,dim=-1).to(device)
    mask=torch.cat([torch.ones(b,1).to(device),mask],dim=-1).to(device)
    device = x1.device

    x0 = torch.randn_like(x1).to(device)  # noise endpoint
    t = sample_timesteps(b, device)# mode=args.t_sampling, mean=0, std=1)
    #t = resolution_shift(t, args.timestep_shift)

    # broadcast t over the non-batch dims
    t_ = t.view(b, *([1] * (x1.dim() - 1)))

    x_t = (1.0 - t_) * x0 + t_ * x1
    target_v = x1 - x0  # constant velocity along the straight-line path
    
   
   
    #print(mask_shape)
    mask_exp = mask_shape[:, None, :, None, None].bool()
    x_t = torch.where(mask_exp, x1, x_t)
    #return x_t
    
    
    #print("xt",x_t.shape,"t",t.shape,"hops",hops.shape,"mask",mask.shape,"r",r.shape)
    r=r.to(torch.float)
    v_pred = model(x_t, t,hops, r, mask=mask.unsqueeze(1).unsqueeze(1))[0]

    #loss = (v_pred - target_v).pow(2)
    #loss = loss.mean(dim=list(range(1, loss.dim())))  # per-sample loss
    loss=0
    
    # broadcast mask to full tensor shape
    mask_full = (~mask_exp).expand_as(x_t)  # (b, c, t, h, w)
    
    # squared error only where mask is True
    diff = (target_v - v_pred) ** 2
    masked_diff = diff * mask_full  # zero out unmasked positions
    
    # average over only the valid (masked) elements
    loss = masked_diff.sum() / mask_full.sum().clamp(min=1)
    if loss_weighting == "none":
        weight = 1.0
    elif loss_weighting == "sd3":
        # SD3-style weighting that up-weights mid-range t slightly;
        # optional refinement, uniform weighting is a perfectly valid default.
        weight = (t * (1.0 - t)).clamp_min(1e-3).reciprocal().sqrt()
        weight = weight / weight.mean()
    else:
        raise ValueError(f"unknown loss weighting: {loss_weighting}")

    return (loss * weight).sum()#,x_t,mask