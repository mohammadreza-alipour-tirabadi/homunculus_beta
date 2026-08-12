import torch
import pandas as pd
from torch.utils.data import Dataset
import torchvision.transforms as T
from pathlib import Path
from PIL import Image
import math
import random
from typing import List, Tuple, Optional, Callable
from natsort import natsorted
from torchvision.transforms import InterpolationMode
import torch.nn.functional as F
from einops import rearrange
excluded_folders=['100',
 '121',
 '131',
 '135',
 '157',
 '167',
 '172',
 '174',
 '189',
 '209',
 '215',
 '24',
 '245',
 '249',
 '270',
 '277',
 '289',
 '3',
 '312',
 '32',
 '323',
 '329',
 '33',
 '339',
 '347',
 '359',
 '360',
 '365',
 '367',
 '368',
 '397',
 '398',
 '404',
 '420',
 '423',
 '438',
 '496',
 '498',
 '5',
 '524',
 '527',
 '53',
 '548',
 '550',
 '554',
 '565',
 '592',
 '593',
 '607',
 '611',
 '624',
 '77',
 '96']
excluded_folders=set(excluded_folders)


class FrameVideoDatasetgreed(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        root_reward:str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=100000
    ):
        self.root_dir = Path(root_dir)
        
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir() and f.name not in excluded_folders])
        self.rewards_df = pd.read_csv(root_reward)
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=[]
        self.episode_count=len(self.video_folders)
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=[]
        self.device=device
        self.hop_length=1
        self.episode_range=[]
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idxs):
        
        self.episode=[]
        self.total_frames=[]
        self.episode_names=[]
        for idx in range(idxs[0],idxs[1]):
            video=torch.load(str(self.video_folders[idx])+"/latents.pt")["latents"]
            total_frames=video.size(0)
    
            video=rearrange(video," C T H W -> T C H W ")
            
           
            if total_frames>500:
                self.episode.append(video.to(self.device))
                self.total_frames.append(total_frames-35)
                self.episode_names.append(self.video_folders[idx].name)
        self.episode_range=len(self.episode)
        '''video=torch.load(str(self.video_folders[idx])+"/latents.pt")["latents"]
       
        
        # Convert to (C, T, H, W) if needed (most models expect this)
        total_frames=video.size(0)
        
        video=rearrange(video," C T H W -> T C H W ")
        
       
        
        self.episode=video.to(self.device)
        self.total_frames=(total_frames-35)
        if self.total_frames>=510:
            return True
        else :
            return False'''
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,idx):
        hop_length=self.hop_length
        epi=random.randint(0,self.episode_range-1)
        #hop_length+=1
        if  hop_length>self.total_frames[epi]//5:
            hop_length = max(self.total_frames[epi]//5,1)
        frame_pos=math.floor(self.rng.betavariate(6, 2)*max(((self.total_frames[epi]//hop_length)-self.frames_per_clip),0))+34//hop_length
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
       # print(start,end,hop_length,"total good",self.total_frames,"ep",self.episode.shape[1])
        seq=self.episode[epi][:,start:end:hop_length,:,:]
        #seq=vid[:,::hop_length,:,:]
        #seq[:,4:,:,:]=self.episode[:,end:end+1,:,:]
        reward=self.rewards_df[self.rewards_df["episode"]==int(self.episode_names[epi])]["reward"].iloc[start*8:end*8].sum()
            
        return seq,reward,torch.tensor(hop_length).to(self.device)#,(start*8,end*8),self.episode_names[epi],epi
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }

class FrameVideoDatasetgreed1(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=1000
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir() and f.name not in excluded_folders])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=None
        self.episode_count=len(self.video_folders)
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=0
        self.device=device
        self.hop_length=1
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idx):

        frame_paths = self._get_frame_paths(idx)
        
        total_frames = len(frame_paths)

        frames = []
        for frame_idx in range(0,total_frames):
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
        diff_list=[]
        for i in range(5):
           diff_list.append((frames[i][:,92:100,70:90]-frames[i+1][:,92:100,70:90]).sum().abs())
        mindex=0#diff_list.index(max(diff_list))+1
        frames=frames[mindex:]
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
        if video.size(0)%8 !=0:
            video=video[:(video.size(0)//8)*8 ]
        video=rearrange(video,"(T S) C H W ->T S C  H W ",S=8)
        video=video.max(1).values
       
        video = video.permute(1, 0, 2, 3)
        self.episode=video.to(self.device)
        self.total_frames=(total_frames-280)//8
        if self.total_frames>=350:
            return True
        else :
            return False
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
           """Get sorted list of frame paths for a video (files only)"""
           folder = self.video_folders[video_idx]
           # Collect all entries, keep only real files whose names end with the desired extension.
           # If self.frame_ext == '', endswith('') is always True -> all files are kept.
           frame_paths = natsorted([
                     p for p in folder.iterdir()
                     if p.is_file() and p.name.endswith(self.frame_ext)
                     ])
           return frame_paths
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,idx):
        hop_length=self.hop_length
        #hop_length+=1
        if  hop_length>self.total_frames//5:
            hop_length = max(self.total_frames//5,1)
        frame_pos=math.floor(self.rng.betavariate(6, 2)*max(((self.total_frames//hop_length)-self.frames_per_clip),0))+34//hop_length
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
       # print(start,end,hop_length,"total good",self.total_frames,"ep",self.episode.shape[1])
        seq=self.episode[:,start:start+5,:,:]
        
        seq[:,4:,:,:]=self.episode[:,end:end+1,:,:]
        
            
        return seq,5,torch.tensor(hop_length).to(self.device)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }




class FrameVideoDataset5(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=1000
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir() and f.name not in excluded_folders])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=None
        self.episode_count=len(self.video_folders)
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=0
        self.device=device
        self.hop_length=1
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idx):

        frame_paths = self._get_frame_paths(idx)
        
        total_frames = len(frame_paths)

        frames = []
        for frame_idx in range(0,total_frames):
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
        diff_list=[]
        for i in range(5):
           diff_list.append((frames[i][:,92:100,70:90]-frames[i+1][:,92:100,70:90]).sum().abs())
        mindex=0#diff_list.index(max(diff_list))+1
        frames=frames[mindex:]
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
        if video.size(0)%8 !=0:
            video=video[:(video.size(0)//8)*8 ]
        video=rearrange(video,"(T S) C H W ->T S C  H W ",S=8)
        video=video.max(1).values
       
        video = video.permute(1, 0, 2, 3)
        self.episode=video.to(self.device)
        self.total_frames=(total_frames-280)//8
        if self.total_frames>=750:
            return True
        else :
            return False
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
           """Get sorted list of frame paths for a video (files only)"""
           folder = self.video_folders[video_idx]
           # Collect all entries, keep only real files whose names end with the desired extension.
           # If self.frame_ext == '', endswith('') is always True -> all files are kept.
           frame_paths = natsorted([
                     p for p in folder.iterdir()
                     if p.is_file() and p.name.endswith(self.frame_ext)
                     ])
           return frame_paths
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,idx):
        hop_length=self.hop_length
        #hop_length+=1
        if  hop_length>self.total_frames//5:
            hop_length = max(self.total_frames//5,1)
        frame_pos=math.floor(self.rng.betavariate(6, 2)*max(((self.total_frames//hop_length)-self.frames_per_clip),0))+35//hop_length
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
       # print(start,end,hop_length,"total good",self.total_frames,"ep",self.episode.shape[1])
        vid=self.episode[:,start:end,:,:]
        
        seq=vid[:,::hop_length,:,:]
        
            
        return seq,5,torch.tensor(hop_length).to(self.device)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }




class FrameVideoDataset4(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=1000
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir() and f.name not in excluded_folders])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=None
        self.episode_count=len(self.video_folders)
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=0
        self.device=device
        self.hop_length=1
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idx):

        frame_paths = self._get_frame_paths(idx)
        
        total_frames = len(frame_paths)

        frames = []
        for frame_idx in range(0,total_frames):
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
        diff_list=[]
        for i in range(5):
           diff_list.append((frames[i][:,92:100,70:90]-frames[i+1][:,92:100,70:90]).sum().abs())
        mindex=diff_list.index(max(diff_list))+1
        frames=frames[mindex:]
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
        if video.size(0)%4 !=0:
            video=video[:(video.size(0)//4)*4 ]
        video=rearrange(video,"(T S) C H W ->T S C  H W ",S=4)
        video=video.max(1).values
       
        video = video.permute(1, 0, 2, 3)
        self.episode=video.to(self.device)
        self.total_frames=(total_frames-280)//4
        if self.total_frames>=750:
            return True
        else :
            return False
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
        """Get sorted list of frame paths for a video"""
        folder = self.video_folders[video_idx]
        frame_paths = natsorted(list(folder.glob(f"*{self.frame_ext}")))
        return frame_paths
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,idx):
        hop_length=self.hop_length
        #hop_length+=1
        if  hop_length>self.total_frames//5:
            hop_length = max(self.total_frames//5,1)
        frame_pos=math.floor(self.rng.betavariate(6, 2)*max(((self.total_frames//hop_length)-self.frames_per_clip),0))+70//hop_length
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
       # print(start,end,hop_length,"total good",self.total_frames,"ep",self.episode.shape[1])
        vid=self.episode[:,start:end,:,:]
        
        seq=vid[:,::hop_length,:,:]
        
            
        return seq,5,torch.tensor(hop_length).to(self.device)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }


class FrameVideoDataset3(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=1000
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir()])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=None
        self.episode_count=len(self.video_folders)
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=0
        self.device=device
        self.hop_length=1
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idx):
        """
        Returns:
            video: Tensor of shape (C, T, H, W) or (T, C, H, W) depending on transform
            label: Tensor label (or -1 if no labels)
        """
        # Get frame paths
        frame_paths = self._get_frame_paths(idx)
        
        total_frames = len(frame_paths)
        
       
        
      
        # Load and transform frames
        frames = []
        for frame_idx in range(0,total_frames,4):
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
      
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
       
        video = video.permute(1, 0, 2, 3)
        self.episode=video.to(self.device)
        self.total_frames=total_frames//4
    
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
        """Get sorted list of frame paths for a video"""
        folder = self.video_folders[video_idx]
        frame_paths = natsorted(list(folder.glob(f"*{self.frame_ext}")))
        return frame_paths
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,idx):
        hop_length=self.hop_length
        #hop_length+=1
        if  hop_length>self.episode.shape[1]//5:
            hop_length = self.episode.shape[1]//5
        frame_pos=math.floor(self.rng.betavariate(6, 2)*((self.total_frames//hop_length)-self.frames_per_clip))
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
        
        vid=self.episode[:,start:end,:,:]
        
        seq=vid[:,::hop_length,:,:]
        shape=list(vid.shape)
        shape[1]=1
        
        im1=vid[:,:vid.shape[1]//2,:,:].mean(dim=1)

        im2=vid[:,vid.shape[1]//2:,:,:].mean(dim=1)
       
        msk=(torch.abs(im1-im2)>0.01)
       
        msk=torch.logical_or(torch.logical_or(msk[0],msk[1]),msk[2])
            
        return seq,msk,torch.tensor(hop_length).to(self.device)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }
class FrameVideoDataset2(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1,
        device = "cuda" if torch.cuda.is_available() else "cpu",
        len_per_ep=1000
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.frame_ext = frame_ext
        self.len_per_ep=len_per_ep
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir()])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
       
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        self.episode=None
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
        self.total_frames=0
        self.device=device
    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def set_episode(self,idx):
        """
        Returns:
            video: Tensor of shape (C, T, H, W) or (T, C, H, W) depending on transform
            label: Tensor label (or -1 if no labels)
        """
        # Get frame paths
        frame_paths = self._get_frame_paths(idx)
        
        total_frames = len(frame_paths)
        
       
        
      
        # Load and transform frames
        frames = []
        for frame_idx in range(0,total_frames,4):
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
      
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
       
        video = video.permute(1, 0, 2, 3)
        self.episode=video.to(self.device)
        self.total_frames=total_frames//4
    
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
        """Get sorted list of frame paths for a video"""
        folder = self.video_folders[video_idx]
        frame_paths = natsorted(list(folder.glob(f"*{self.frame_ext}")))
        return frame_paths
    
   
   
    def __len__(self) -> int:
        return self.len_per_ep
    
    def __getitem__ (self,hop_length):
        hop_length+=1
        if  hop_length>self.episode.shape[1]//5:
            hop_length = self.episode.shape[1]//5
        frame_pos=math.floor(self.rng.betavariate(6, 2)*((self.total_frames//hop_length)-self.frames_per_clip))
        start=frame_pos*hop_length
        end=frame_pos*hop_length+hop_length*self.frames_per_clip
        
        vid=self.episode[:,start:end,:,:]
        
        seq=vid[:,::hop_length,:,:]
        shape=list(vid.shape)
        shape[1]=1
        msk=torch.zeros(shape).to(self.device)
        
        old=vid[:,:1,:,:]
       # print(start,end)
        for i in range(1,vid.shape[1]):
            
            new=vid[:,i:i+1,:,:]
           
            msk=torch.logical_or(msk,new-old)
            old=new
            
        return seq,msk,hop_length.to(self.device)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }
class FrameVideoDataset(Dataset):
    
    def __init__(
        self,
        root_dir: str,
        frames_per_clip: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        frame_crop=(224,224),
        temporal_stride = None,
        
        transform: Optional[Callable] = None,
        frame_ext: str = '',
        label_file: Optional[str] = None,
        pos_dist="uniform",
        mask=0.1
    ):
        self.root_dir = Path(root_dir)
        self.frames_per_clip = frames_per_clip
        self.frame_size = frame_size
        self.temporal_stride = temporal_stride
        self.pos_dist=pos_dist
        self.frame_ext = frame_ext
        self.rng=random.Random(0)
        self.mask_threshold=mask
        # Get all video folders
        self.video_folders = natsorted([f for f in self.root_dir.iterdir() if f.is_dir()])
        self.crop=frame_crop
        if not self.video_folders:
            raise ValueError(f"No video folders found in {root_dir}")
        
        print(f"Found {len(self.video_folders)} videos in {root_dir}")
        
        # Load labels if provided
        self.labels = self._load_labels(label_file) if label_file else None
        
        # Cache frame counts for each video
        self.frame_counts = self._get_frame_counts()
        
        # Default transform if none provided
        #mean=[1.82881173e-07, 1.50662705e-07, 3.10376712e-07]
        #std=[0.00038973, 0.00024829 ,0.00039544]
        mean = [0.485, 0.456, 0.406]
        std  = [0.229, 0.224, 0.225]
        if transform is None:
            self.transform = T.Compose([
                T.Resize(frame_size),
               # T.ToTensor()
                #T.transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform
    

    def set_epoch(self,epoch):
        self.rng=random.Random(epoch)
    def _get_frame_counts(self) -> List[int]:
        """Count frames in each video folder"""
        counts = []
        for folder in self.video_folders:
            frames = list(folder.glob(f"*{self.frame_ext}"))
            #print(f"*{self.frame_ext}*")
            counts.append(len(frames))
            
            # Print info for first few videos
            if len(counts) <= 5:
                print(f"  {folder.name}: {len(frames)} frames")
        
        # Summary
        print(f"\nFrame counts: min={min(counts)}, max={max(counts)}, avg={sum(counts)/len(counts):.1f}")
        return counts
    
    def _get_frame_paths(self, video_idx: int) -> List[Path]:
        """Get sorted list of frame paths for a video"""
        folder = self.video_folders[video_idx]
        frame_paths = natsorted(list(folder.glob(f"*{self.frame_ext}")))
        return frame_paths
    
    def _sample_frame_indices(self, total_frames: int) -> List[int]:
        """Get indices for sampling frames"""
        
        indices=[]
        if  self.temporal_stride :
            hop_length=self.temporal_stride
        else:
            hop_length=(self.rng.randint(4,total_frames//self.frames_per_clip)//4)*4
        # hop length is how much the frame jumps from frame to frame
        if self.pos_dist=="uniform":
            print("yee uniform")
            frame_pos=self.rng.randint(0,(total_frames//hop_length)-self.frames_per_clip)
        else:
            frame_pos=int(math.floor(self.rng.betavariate(6, 2)*(total_frames//hop_length)-self.frames_per_clip))
        # frame pos is what is the position of the window we start gathering the sequence from , like we wanna gather 16 frames with 3 hop length so we consider the total frames as 
        #blocks of 3 and we choose randomly from these positions
        start=frame_pos*hop_length
        # the start frame is the position x window langth , self explanatory.
        for i in range(self.frames_per_clip):
            indices.append(i*hop_length+start)
        #print(indices,hop_length)
        return indices,hop_length
    def process_msk(self, frame_paths, indices_st, indices_end):
        total_frames = len(frame_paths)
        mask = torch.zeros(3,175,160).to("cuda")  #Correctly initialises mask

        # Pre-load all images
        images = [Image.open(path).convert('RGB') for path in frame_paths]
        frames = [T.functional.to_tensor(img) for img in images]

        # Initialize old_frame
        old_frame = frames[indices_st]
        old_frame = old_frame[:self.crop[0],:self.crop[1]].to("cuda")  # Crop immediately


        for frame_idx in range(indices_st+1,indices_end):
            if frame_idx >= total_frames:
                frame_idx = total_frames - 1

            img = images[frame_idx]
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]].to("cuda")

            if self.transform:
                frame = self.transform(frame)

            # Efficient comparison
            diff = frame - old_frame
            mask = torch.logical_or(mask, (diff > self.mask_threshold).to(old_frame.dtype))  # Use to(old_frame.dtype)
            old_frame = frame

        return mask
    def __len__(self) -> int:
        return len(self.video_folders)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            video: Tensor of shape (C, T, H, W) or (T, C, H, W) depending on transform
            label: Tensor label (or -1 if no labels)
        """
        # Get frame paths
        frame_paths = self._get_frame_paths(idx)
        total_frames = len(frame_paths)
        
        if total_frames == 0:
            print(f"Warning: Video {self.video_folders[idx].name} has no frames!")
            # Return zero tensor
            video = torch.zeros((3, self.frames_per_clip, self.frame_size[0], self.frame_size[1]))
            label = torch.tensor(-1, dtype=torch.long)
            return video, label
        
        # Sample frame indices
        indices,hop = self._sample_frame_indices(total_frames)
        indices_st,indices_end=indices[0],indices[-1]
        # Load and transform frames
        frames = []
        for frame_idx in indices:
            if frame_idx >= total_frames:
                frame_idx = total_frames - 1  # Handle edge case
            
            # Load frame
            img = Image.open(frame_paths[frame_idx]).convert('RGB')
            frame = T.functional.to_tensor(img)
            frame = frame[:self.crop[0],:self.crop[1]]
            #print("frame shape:",frame.shape)
            # Apply transform
            if self.transform:
                frame = self.transform(frame)
                  
            
           # frame=(frame-frame.min())/(frame.max()-frame.min())#minmax norm
            frames.append(frame)

            
        mask=self.process_msk(frame_paths,indices_st,indices_end)
        # Stack frames along time dimension
        # frames: list of (C, H, W) -> stack to (T, C, H, W)
        video = torch.stack(frames, dim=0)
        
        # Convert to (C, T, H, W) if needed (most models expect this)
        if video.dim() == 4 and video.shape[0] == self.frames_per_clip:
            video = video.permute(1, 0, 2, 3)  # (T, C, H, W) -> (C, T, H, W)
            
        
        return video,self.get_video_info(idx),hop,((mask.to(torch.float)).mean(dim=0)>0).to(torch.float)
    
    def get_video_info(self, idx: int) -> dict:
        """Get information about a specific video"""
        folder = self.video_folders[idx]
        frame_paths = self._get_frame_paths(idx)
        
        # Get sample frame dimensions
        if frame_paths:
            with Image.open(frame_paths[0]) as img:
                orig_width, orig_height = img.size
        
        return {
            'video_name': folder.name,
            #'num_frames': len(frame_paths),
            #'frame_size': (orig_width, orig_height) if frame_paths else (0, 0),
            
        }
from torch.utils.data import Dataset
from PIL import Image
import os

class imageDataset(Dataset):
    def __init__(self, frames_dir, transform=None):
        self.frames_dir = frames_dir
        self.files = natsorted(os.listdir(frames_dir))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.frames_dir, self.files[idx])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img
'''mean=[1.82881173e-07 ,1.50662705e-07, 3.10376712e-07]
std=[0.00038973, 0.00024829 ,0.00039544]'''
# Example 1: Basic usage
'''dataset = FrameVideoDataset(
        root_dir="../data/mspacman/atari_v1/screens/mspacman/",  # Your folder path
        frames_per_clip=16,
        frame_size=(256, 256),
        temporal_stride=0,
        
    )'''
 
