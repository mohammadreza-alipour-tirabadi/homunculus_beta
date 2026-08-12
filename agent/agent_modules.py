import torch
import torch.nn as nn
from torch.utils.data import Dataset
import  pandas as pd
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
        n_arms=10,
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
                return torch.randint(0, self.model.heads.__len__(),(1,)).to("cuda")
            else:
                with torch.no_grad():
                    q = self.model(x)           # (1, n_arms)
                return torch.tensor(q.argmax(dim=1).item()).to("cuda")

    def action_gen(self, x, reward):
        """
        Online learning step:
          - reward: scalar reward obtained from the action taken in the previous step
          - x: new context (pre‑compressed frame sequence) of shape (1, 3, 4, 40, 40)

        Returns: arm (int) to play for the current context x.
        """
        x=x.detach()
        # 1. Learn from the previous interaction (if this is not the very first call)
        if self.last_x is not None and self.last_arm is not None and reward is not None:
            # Forward pass for the chosen arm
            
            pred = self.model(self.last_x, arm=self.last_arm)
            if torch.is_tensor(reward):
                target = reward.detach().reshape(1, 1)
            else:
                target = torch.tensor([[reward]], dtype=torch.float32,device="cuda").detach()
            loss = self.loss_fn(pred, target)
            print("the error is right")
            # Gradient accumulation: normalise so the total gradient = average loss
            (loss / self.accumulate_steps).backward()

            self.step_counter += 1
            if self.step_counter % self.accumulate_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()

        # 2. Choose new arm for the current context x
        chosen_arm = self._select_action(x)

        # 3. Remember context and action for the next update
        self.last_x = x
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
        self.df=pd.DataFrame(columns=["index","reward","lives","frame_number","episode"])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Pick a random movie from the filtered list
        movie = random.choice(self.episodes)
        T = movie.size(2)
        max_hop=(T-1)//self.vid_time
        hop=random.randint(1,min(self.vid_time**3,max_hop))
        # Random start index such that start + window_size <= T
        window_size=self.vid_time*hop
        max_start = T -  window_size
        start = random.randint(0, max_start//hop)

        # Extract the window and return
        window = movie[:,:, start*hop:(start+window_size)*hop:hop ,:,:]
        return window,hop
actor=OnlineBanditAgent(use_ucb=False, epsilon=0.1, accumulate_steps=8)
# ... streaming loop identical to previous answer
actor.to("cuda")