import torch
import torch.nn as nn
from torch.utils.data import Dataset
import  pandas as pd
import random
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
        #u = random.betavariate(2, 1)
        
        #index = int(u * n)
        #index = min(index, n - 1)
        index=random.randint(1,n-1)
         # or random.randint(0, len(self.episodes)-1)
        movie,index = self.episodes[index]#skipstart
        movie=movie[:,:,34:,:,:]
        T = movie.size(2)
        
        
        max_hop=(T-1)//self.vid_time
        #print("max hop",max_hop)
        #print(self.vid_time**3,max_hop)
        if random.random()<0.23:
            hop=1
        else:
            hop=random.randint(1,max(min(self.vid_time**3,max_hop),1))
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
        df=self.df[self.df["episode"]==index].iloc[272:]#skipstart
        reward=torch.tensor(df.iloc[start*8:end*8]["reward"].sum())
        action_seq=df.iloc[start*8:end*8]["action"]
        action_seq=torch.cat([self.BOS,torch.tensor(action_seq.values)[::8],self.EOS])
        (self.actionseq_len-action_seq.size(-1))
        return window,hop,reward,action_seq