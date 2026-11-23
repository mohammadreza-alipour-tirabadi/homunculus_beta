import os
import types
#os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
import sys
import inspect
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from torch.utils.data import DataLoader
from einops import rearrange
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import  pandas as pd
import random
import numpy as np
from glob import glob
import os
from models.agent_files.auxilary_functions import *
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

def enhance_enemy_episodes_torch(
    episodes,
    tolerance=10,
    grow=1,
):
    """
    episodes: uint8 or floating-point tensor [T, 3, H, W],
              RGB, values in [0, 255].

    Detects pixels close to RGB (74, 54, 50),
    recolors them red, and optionally expands the mask.

    Returns a modified copy; original data remains unchanged.
    """
    out = episodes.clone()

    # Compute color distance in float to avoid integer overflow.
    target = torch.tensor(
        [74, 54, 50],
        device=episodes.device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)

    rgb = episodes.float()
    distance_sq = ((rgb - target) ** 2).sum(dim=1, keepdim=True)
    mask = distance_sq <= tolerance ** 2

    # Dilate each frame's mask independently.
    if grow > 0:
        kernel_size = 2 * grow + 1
        mask = F.max_pool2d(
            mask.float(),
            kernel_size=kernel_size,
            stride=1,
            padding=grow,
        ) > 0

    # Recolor detected regions using channel-first indexing.
    out[:, 0:1] = torch.where(
        mask, 255, out[:, 0:1]
    ).to(out.dtype)

    out[:, 1:2] = torch.where(
        mask, 0, out[:, 1:2]
    ).to(out.dtype)

    out[:, 2:3] = torch.where(
        mask, 0, out[:, 2:3]
    ).to(out.dtype)

    return out
def discounted_future_sumV(z, gamma=0.80):
    """
    Computes the discounted sum of a sequence of rewards.

    z: 1D PyTorch tensor of rewards
    gamma: discount factor (0 < gamma <= 1)

    Returns:
        z[0] + gamma*z[1] + gamma^2*z[2] + ...
    """
    if len(z) == 0:
        return torch.tensor(0.0, device=z.device)

    weights = gamma ** torch.arange(
        len(z),
        device=z.device,
        dtype=z.dtype
    )

    return torch.sum(z * weights)
def discounted_future_sum(z, col='reward', a=None, b=None, gamma=0.5):
    """
    Returns the sum of Z[a:b+1] (inclusive) plus the discounted sum of Z[b+1:].
    
    Parameters:
        df : pandas DataFrame
        col : str, column name
        a, b : int, slice indices (0‑based, inclusive of b)
        gamma : float, discount factor (0 < gamma <= 1)
    """
   # z = df[col].values  # numpy array for speed
    
    # Undiscounted sum from a to b
    if a is None:
        a = 0
    if b is None:
        b = len(z) - 1
    # Ensure indices are valid
    a = max(0, min(a, len(z)-1))
    b = max(0, min(b, len(z)-1))
    if a > b:
        a, b = b, a   # swap if needed
    
    undiscounted = torch.sum(z[a:b+1])
    
    # Discounted sum for indices > b
    if b + 1 < len(z):
        future = z[b+1:]
        # weights: gamma^1, gamma^2, ...
        weights = gamma ** torch.arange(1, len(future) + 1)
        discounted = torch.sum(future * weights)
    else:
        discounted = 0.0
    
    return undiscounted + discounted
class primitive_memory(Dataset):

   

    def __init__(
        self,
        root,
        stat_root,
        smoothing_steps=20,
        terminal_magnitude=10.0,
        terminal_threshold=9.0,
        filename_pattern=None,
        vid_time=4
    ):
        self.root = Path(root)
        self.smoothing_steps = max(1, int(smoothing_steps))
        self.terminal_magnitude = float(terminal_magnitude)
        self.terminal_threshold = float(terminal_threshold)
        self.filename_pattern = filename_pattern
        self.BOS=torch.tensor([16])
        self.EOS=torch.tensor([17])
        self.pad=torch.tensor([18])
        stats = np.load(stat_root)

        self.mean = torch.tensor(stats["mean"], dtype=torch.float32).reshape(3,1,1,1)
        self.std = torch.tensor(stats["std"], dtype=torch.float32).reshape(3,1,1,1)
        self.vid_time=vid_time
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {self.root}"
            )

        self.files = sorted(self.root.glob("*.npz"), key=lambda p: p.name)+sorted(self.root.glob("*.npy"), key=lambda p: p.name)
        self.length=1000
        if not self.files:
            raise FileNotFoundError(f"No .npy files found in {self.root}")
        # Episode ID -> loaded arrays, including the padded metadata row.
        self._loaded = {}

        # Episode ID -> (start, end), with end exclusive.
        # These offsets index frames AND every metadata tensor.
        self.episode_offsets = {}

        self._reset_tensors()

    def _reset_tensors(self):
        """Initialize empty, consistently typed tensors."""
        self.frames = torch.empty(
            (0, 0, 0, 0), dtype=torch.uint8
        )
        self.actions = torch.empty(0, dtype=torch.long)
        self.rewards = torch.empty(0, dtype=torch.float32)
        self.raw_rewards = torch.empty(0, dtype=torch.float32)
        self.dones = torch.empty(0, dtype=torch.bool)
        self.valid_transition = torch.empty(0, dtype=torch.bool)
        self.episode_ids = torch.empty(0, dtype=torch.long)
        self.timesteps = torch.empty(0, dtype=torch.long)

    def __len__(self):
        # Includes the padded terminal-frame row for each episode.
        return self.length

    @property
    def num_transitions(self):
        """Number of real transitions, excluding padded rows."""
        return int(self.valid_transition.sum().item())

    def _path_for(self, episode_id: int) -> Path:
        if not 0 <= episode_id < len(self.files):
            raise IndexError(
                f"Episode index {episode_id} out of range "
                f"for {len(self.files)} files."
            )
    
        return self.files[episode_id]

    '''def _smooth_rewards(self, rewards):
        """
        Smooth terminal rewards over the final K transitions.
    
        Rules:
          - If the final reward is zero, assign a -10 terminal penalty.
          - Smooth terminal rewards of approximately +/-10.
          - Redistribute the terminal component using increasing weights.
          - Preserve the total reward, including any existing small reward
            such as +0.04.
          - The original rewards remain unchanged in raw_rewards.
        """
        smoothed = np.asarray(rewards, dtype=np.float32).copy()
    
        if len(smoothed) == 0:
            return smoothed
    
        terminal = float(smoothed[-1])
    
        # Treat a zero terminal reward as a failure penalty.
        if np.isclose(terminal, 0.0, atol=1e-8, rtol=0.0):
            terminal = -self.terminal_magnitude
            smoothed[-1] = terminal
    
        # Smooth terminal rewards close to +/-10.
        if abs(terminal) < self.terminal_threshold:
            return smoothed
    
        component_magnitude = min(
            abs(terminal),
            self.terminal_magnitude,
        )
        component = float(np.copysign(component_magnitude, terminal))
    
        # Remove the terminal component before redistributing it.
        smoothed[-1] -= component
    
        k = min(self.smoothing_steps, len(smoothed))
    
        # Increasing weights: smaller penalty earlier, larger penalty later.
        weights = np.arange(1, k + 1, dtype=np.float32)
        weights /= weights.sum()
    
        smoothed[-k:] += component * weights
    
        return smoothed'''
    def _smooth_rewards(self, rewards):
        r = np.asarray(rewards, dtype=np.float32).copy()
        if len(r) == 0:
            return r
    
        terminal_indices = np.flatnonzero(
            np.abs(r) >= self.terminal_threshold
        )
    
        if len(terminal_indices):
            i = terminal_indices[-1]
            terminal_sign = np.sign(r[i])
    
            # Remove the original integer-valued terminal bonus.
            # For example, 10.04 becomes 0.04.
            r[i] -= np.round(r[i])
    
        elif not np.isclose(r[-1], 10.0, atol=0.1):
            # Failed episode with no explicit terminal penalty.
            terminal_sign = -1
        else:
            terminal_sign = 0
    
        # Scale capsule rewards, including one on the terminal step.
        r[np.isclose(r, 0.04, atol=1e-5)] = 0.5
    
        # Spread the configured terminal magnitude over the final steps.
        if terminal_sign:
            k = min(self.smoothing_steps, len(r))
            weights = np.arange(1, k + 1, dtype=np.float32)
            weights /= weights.sum()
            r[-k:] += terminal_sign * self.terminal_magnitude * weights
    
        return r
    def pre_load_ep(self, indices, append=False,enemy_enhance=False):
        """
        By default, replace the currently loaded chunk.
        Use append=True only when intentionally accumulating episodes.
        """
        if not append:
            self._loaded.clear()
            self.episode_offsets.clear()
            self._reset_tensors()
    
        self.requested = sorted(set(int(i) for i in indices))
        
        for episode_id in self.requested:
            if episode_id in self._loaded:
                continue

            path = self._path_for(episode_id)

            # Only use allow_pickle=True for trusted dataset files.
            data = np.load(path, allow_pickle=True)
          
            if isinstance(data, np.ndarray) and data.shape == () and not path.suffix==".npz":
                data = data.item()
            
            if not isinstance(data, dict) and not  path.suffix==".npz":
                raise TypeError(
                    f"{path} must contain a dictionary, "
                    f"got {type(data).__name__}"
                )

            required = {
                "observations", "actions", "rewards", "dones"
            }
            missing = required.difference(data.keys())

            if missing:
                raise KeyError(
                    f"{path} is missing required keys: {sorted(missing)}"
                )

            obs = np.asarray(data["observations"])
            actions = np.asarray(data["actions"]).reshape(-1)
            rewards = np.asarray(data["rewards"]).reshape(-1)
            dones = np.asarray(data["dones"]).reshape(-1)

            n = len(actions)

            if n == 0:
                raise ValueError(
                    f"{path} contains no transitions; cannot pad metadata."
                )

            if len(rewards) != n or len(dones) != n:
                raise ValueError(
                    f"{path}: actions, rewards, and dones must have "
                    "the same number of entries."
                )

            if obs.ndim != 4 or obs.dtype != np.uint8:
                raise ValueError(
                    f"{path}: expected observations shaped "
                    f"[T+1,C,H,W] with dtype uint8; "
                    f"got shape={obs.shape}, dtype={obs.dtype}."
                )

            if len(obs) != n + 1:
                raise ValueError(
                    f"{path}: expected T+1 observations for T actions; "
                    f"got {len(obs)} observations and {n} actions."
                )

            if not np.issubdtype(actions.dtype, np.integer):
                if not np.all(np.isfinite(actions)) or not np.all(
                    actions == np.floor(actions)
                ):
                    raise ValueError(
                        f"{path}: actions must contain integer values."
                    )

            # Keep the original rewards separate from training rewards.
            raw_rewards = rewards.astype(np.float32, copy=True)
            train_rewards = self._smooth_rewards(raw_rewards)

            actions = actions.astype(np.int64, copy=True)
            dones = dones.astype(np.bool_, copy=True)

            # Append the final metadata entry so every tensor has T+1 rows.
            actions_aligned = np.concatenate(
                [actions, actions[-1:]]
            )
            rewards_aligned = np.concatenate(
                [train_rewards, train_rewards[-1:]]
            )
            raw_rewards_aligned = np.concatenate(
                [raw_rewards, raw_rewards[-1:]]
            )
            dones_aligned = np.concatenate(
                [dones, dones[-1:]]
            )

            # Last row represents the final observation, not a new transition.
            valid_transition = np.ones(n + 1, dtype=np.bool_)
            valid_transition[-1] = False

            self._loaded[episode_id] = {
                "frames": np.array(obs, dtype=np.uint8, copy=True),
                "actions": actions_aligned,
                "rewards": rewards_aligned,
                "raw_rewards": raw_rewards_aligned,
                "dones": dones_aligned,
                "valid_transition": valid_transition,
            }

        self._rebuild_tensors()
            

        # The concatenated tensors now own the loaded data.
        # Free the temporary NumPy episode cache in replacement mode.
        if not append:
            self._loaded.clear()
    
        if self.frames.numel() == 0:
            return self
    
        # Convert [N, C, H, W] into [1, C, N, H, W].
        # Normalize in-place to avoid allocating another full-size
        # floating-point tensor for the normalization operation.
        if enemy_enhance:
            self.frames=enhance_enemy_episodes_torch(self.frames)
        self.frames = (
            self.frames.transpose(0, 1)
            .unsqueeze(0)
            .to(dtype=torch.float32)
        )
    
        self.frames.div_(255.0)
        self.frames.sub_(self.mean).div_(self.std)
    
        return self
    def _rebuild_tensors(self):
        """Concatenate all loaded episodes into aligned contiguous tensors."""
        self.episode_offsets = {}

        if not self._loaded:
            self._reset_tensors()
            return

        fields = {
            "frames": [],
            "actions": [],
            "rewards": [],
            "raw_rewards": [],
            "dones": [],
            "valid_transition": [],
            "episode_ids": [],
            "timesteps": [],
        }

        offset = 0
        expected_frame_shape = None

        for episode_id in sorted(self._loaded):
            ep = self._loaded[episode_id]
            n = len(ep["frames"])

            # Every field contains one entry per frame.
            for key in (
                "actions",
                "rewards",
                "raw_rewards",
                "dones",
                "valid_transition",
            ):
                if len(ep[key]) != n:
                    raise RuntimeError(
                        f"Episode {episode_id}: {key} is not frame-aligned."
                    )

            frame_shape = tuple(ep["frames"].shape[1:])

            if expected_frame_shape is None:
                expected_frame_shape = frame_shape
            elif frame_shape != expected_frame_shape:
                raise ValueError(
                    f"Episode {episode_id} has frame shape {frame_shape}; "
                    f"expected {expected_frame_shape}."
                )

            self.episode_offsets[episode_id] = (offset, offset + n)

            fields["frames"].append(
                torch.from_numpy(ep["frames"])
            )
            fields["actions"].append(
                torch.from_numpy(ep["actions"])
            )
            fields["rewards"].append(
                torch.from_numpy(ep["rewards"])
            )
            fields["raw_rewards"].append(
                torch.from_numpy(ep["raw_rewards"])
            )
            fields["dones"].append(
                torch.from_numpy(ep["dones"])
            )
            fields["valid_transition"].append(
                torch.from_numpy(ep["valid_transition"])
            )
            fields["episode_ids"].append(
                torch.full((n,), episode_id, dtype=torch.long)
            )
            fields["timesteps"].append(
                torch.arange(n, dtype=torch.long)
            )

            offset += n

        # Contiguous tensors with exactly matching first dimensions.
        for name, parts in fields.items():
            setattr(
                self,
                name,
                torch.cat(parts, dim=0).contiguous(),
            )

    def __getitem__(self, index):
        '''return {
            "frame": self.frames[index],
            "action": self.actions[index],
            "reward": self.rewards[index],
            "raw_reward": self.raw_rewards[index],
            "done": self.dones[index],
            "valid_transition": self.valid_transition[index],
            "episode_id": self.episode_ids[index],
            "timestep": self.timesteps[index],
        }'''
        #n = len(self.episodes)
        
        # Beta(alpha, beta) skewed toward 1 when alpha > beta
        # alpha=2, beta=1 -> mild skew toward higher values
        # alpha=3, beta=1 -> stronger skew toward higher values
        # alpha=1, beta=1 -> uniform (no skew)
        #u = random.betavariate(2, 1)
        
        #index = int(u * n)
        #index = min(index, n - 1)
        #index=random.randint(0,n-1)
        index=random.choice(self.requested)
       # print(index)
         # or random.randint(0, len(self.episodes)-1)
       # print(index)
        sli=self.episode_slice(index)
        movie = self.frames[:,:,sli,...]#skipstart
        actions = self.actions[sli]
        rewards = self.rewards[sli]
        #print("shapes",movie.shape,actions.shape,rewards.shape,"slice",sli)
        #movie=movie[:,:,272:,:,:]
        T = movie.size(2)
        #offset=random.randint(0,7)
        max_hop=min((T-1)//self.vid_time,2)
        #print("max hop",max_hop)
        #print(self.vid_time**3,max_hop)
        
        hop=random.randint(1,max(min(self.vid_time**3,max_hop),1))
        # Random start index such that start + window_size <= T
        window_size=(self.vid_time)*hop
        #print("window size",window_size)
        max_start = T -  window_size
        # print(index,hop,window_size,T)
        start = random.randint(0, max_start//hop)
        start=start*hop
        end=(start+window_size)
        # Extract the window and return
        window = movie[:,:, start:end-hop+1:hop,:,:]
        #print(start,end)
        #df=self.df[self.df["episode"]==index].iloc[272:]#skipstart
        #reward=torch.tensor(df.iloc[start:end-hop]["reward"].sum())
        #print(rewards)
        reward=discounted_future_sumV(rewards[start:start+4])#discounted_future_sum(rewards,a=start,b=end-hop+1)
        action_seq=actions[start:end-hop+1:hop]
        #print(start,end,index)
        action_seq=torch.cat([self.BOS,action_seq,self.EOS])
        #(self.actionseq_len-action_seq.size(-1))
        return window.squeeze(0),hop,reward,action_seq  
    def episode_slice(self, episode_id):
        """Return a slice covering every frame and aligned metadata row."""
        if episode_id not in self.episode_offsets:
            raise KeyError(
                f"Episode {episode_id} has not been preloaded."
            )

        start, end = self.episode_offsets[episode_id]
        return slice(start, end)
    def normalize(self,x):
        return (x-self.mean)/(self.std+1e-6)
    def denormalize (self,x):
        return x*self.std+self.mean