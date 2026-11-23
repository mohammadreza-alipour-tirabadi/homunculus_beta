import sys
sys.path.append("../")
import torch
import torch.nn as nn
from einops import rearrange
from models.agent_files.patch_embed_agent import PatchEmbedding
from models.agent_files.token_sampler import sample_next_token
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import math
import time
import subprocess
import torch.nn.functional as F
import copy    
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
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
        return 0.6       # critical: slow down heavily
    elif temp >= 80:
        return 0.4       # hot
    elif temp >= 75:
        return 0.05       # warm
    else:
        return 0.0       # normal
def get_delay(temp, min_temp=70, max_temp=85, aggressiveness=2.0,
              max_delay=1.0):

    # Below minimum temperature: no throttling
    if temp <= min_temp:
        return 0.0

    # Normalize temperature to 0..1
    x = (temp - min_temp) / (max_temp - min_temp)
    x = max(0.0, min(1.0, x))

    # Aggressiveness controls the curve
    x = x ** aggressiveness

    return x * max_delay
import torch
import torch.nn as nn
#from models.patch_embed import PatchEmbedding
from models.agent_files.transformer_layer import TransformerLayer
from einops import rearrange
import json
from pathlib import Path
import inspect
def get_time_embedding(time_steps, temb_dim):
    r"""
    Convert time steps tensor into an embedding using the
    sinusoidal time embedding formula
    :param time_steps: 1D tensor of length batch size
    :param temb_dim: Dimension of the embedding
    :return: BxD embedding representation of B time steps
    """
    assert temb_dim % 2 == 0, "time embedding dimension must be divisible by 2"

    # factor = 10000^(2i/d_model)
    factor = 10000 ** ((torch.arange(
        start=0,
        end=temb_dim // 2,
        dtype=torch.float32,
        device=time_steps.device) / (temb_dim // 2))
    )

    # pos / factor
    # timesteps B -> B, 1 -> B, temb_dim
    t_emb = time_steps[:, None].repeat(1, temb_dim // 2) / factor
    t_emb = torch.cat([torch.sin(t_emb), torch.cos(t_emb)], dim=-1)
    return t_emb
def get_time_embedding_CL(t, dim, f_max=64.0):                  # t in [0, 1]; float all the way, no .long()
    half = dim // 2
    freqs = torch.exp(torch.linspace(0, math.log(f_max), half, device=t.device))   # 1 .. f_max rad per unit t
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)
class DiTagent(nn.Module):
    def __init__(self,   config):
        super().__init__()
        self.config=config
        num_layers = int(config['num_layers'])
        self.video_time= int(config["video_time"])
        self.video_height = int(config["video_height"])
        self.video_width = int(config["video_width"])
        self.im_channels = int(config["video_channels"])
        self.hidden_size = int(config['hidden_size'])
        self.patch_time = int(config['patch_time'])
        self.patch_height = int(config['patch_height'])
        self.patch_width = int(config['patch_width'])
        self.tpf = self.patch_height*self.patch_width
        self.timestep_emb_dim = config['timestep_emb_dim']
        self.action_dim = config["action_dim"]
        # Number of patches along height and width
        self.nt = self.video_time // self.patch_time
        self.nh = self.video_height // self.patch_height
        self.nw = self.video_width // self.patch_width

        # Patch Embedding Block
        self.patch_embed_layer = PatchEmbedding(video_time=self.video_time,
                                                video_height=self.video_height,
                                                video_width=self.video_width,
                                                im_channels=self.im_channels,
                                                patch_time=self.patch_time,
                                                patch_height=self.patch_height,
                                                patch_width=self.patch_width,
                                                hidden_size=self.hidden_size)

        # Initial projection from sinusoidal time embedding
        self.t_proj = nn.Sequential(
            nn.Linear(self.timestep_emb_dim*4, self.hidden_size*2),
            nn.SiLU(),
            nn.Linear(self.hidden_size*2, self.hidden_size)
        )
       


        self.get_reward_embedding=nn.Linear(2,self.timestep_emb_dim)
        
        # All Transformer Layers
        self.layers = nn.ModuleList([
            TransformerLayer(config) for _ in range(num_layers)
        ])

        # Final normalization for unpatchify block
        self.norm = nn.LayerNorm(self.hidden_size, elementwise_affine=False, eps=1E-6)

        # Scale and Shift parameters for the norm
        self.adaptive_norm_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.hidden_size, 2 * self.hidden_size, bias=True)
        )

        # Final Linear Layer
        self.proj_out = nn.Linear(self.hidden_size,
                                  self.patch_height * self.patch_width * self.im_channels*self.patch_time)
        self.proj_out_cls=nn.Sequential(        nn.Linear(self.hidden_size, self.hidden_size*2),
                                                nn.SiLU(),
                                                nn.Linear(self.hidden_size*2,1),
                                                nn.Tanh())
        
        self.proj_out_actions=nn.Sequential(    nn.Linear(self.hidden_size, self.hidden_size*2),
                                                nn.SiLU(),
                                                nn.Linear(self.hidden_size*2,self.action_dim),
                                            )
        
       
        
        
        ############################
        # DiT Layer Initialization #
        ############################
        nn.init.normal_(self.t_proj[0].weight, std=0.02)
        nn.init.normal_(self.t_proj[2].weight, std=0.02)

        nn.init.constant_(self.adaptive_norm_layer[-1].weight, 0)
        nn.init.constant_(self.adaptive_norm_layer[-1].bias, 0)

        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)
        self.num_steps=5
        ar = torch.tril(torch.ones(self.video_time, self.video_time)).repeat_interleave(self.tpf, dim=-1)
        ar = torch.cat([torch.ones(ar.size(0), 1), ar], dim=-1).bool()      # bool, not float
        self.opt_step_count=0
        intr = ar.clone()
        intr[:, -self.tpf:] = True                                                # last frame is an anchor
        self.Q_cache=0
        self.action_cache=0
        self.register_buffer("AR_basemask", ar)
        self.register_buffer("INTR_basemask", intr)
        self.kv=[]
        for i in range(num_layers):
            self.kv.append([])
        #del ar
        self.decay = config["ema_decay"]   
        self.shadow = copy.deepcopy(self.state_dict())
        self.training_state=copy.deepcopy(self.state_dict())
        for p in self.shadow.values():
            p.requires_grad = False
    def Qplan(self,state,sample_depth=[4,1],sample_width=4,cond=True,G=20,action_gen=None):
        batch=state.size(0)
        y=[]
        print(sample_depth)
        #state_value
        for idx ,i in enumerate(sample_depth):
           # print(idx)
            #print(state.shape," state shape")
            #print(sample_width,"sample width")
            state=state.repeat(sample_width,1,1,1,1)
            hops=torch.tensor([i]).repeat(sample_width).to("cuda")
            sr=[1,2]#[1,2] if i != sample_depth[-1] else [1,self.video_time-1]
            reward=torch.rand(sample_width)*0.9
            #reward=torch.zeros(sample_width,1)
            if not cond :
                reward=torch.zeros_like(reward)
            if idx == 0:
                state=state.repeat(1,1,self.video_time,1,1)
                #print(state.shape)
                state=self.euler_sample(state, hops,reward, state.device,sample_range=[1,2],sample_mode="AR",guidance_scale=G)
                print("fresh genstate shape:",state.shape)
                #plt_sequence_L(perry.vae.denormalizing_decode(im))
            else:
                state=self.euler_sample(state, hops,reward, state.device,sample_range=[1,2],sample_mode="INTR",guidance_scale=G)
                #plt_sequence_L(perry.vae.denormalizing_decode(state))

                
            if i!=sample_depth[-1] and len(sample_depth)>1:
                value=self.state_meta(state[:,:,1:2],hops,mode="V*_value")
            else:
                #print(state.shape,hops.shape)
                if action_gen is None:
                    actions=self.state_meta(state[:,:,:2],hops,mode="Action_gen").max(dim=-1)[1].unsqueeze(1)
                else:
                    #print("state shape",state.shape)
                    actions=action_gen.predict_inverse_dynamics(state[:,:,:1],state[:,:,1:2]).max(dim=-1)[1].unsqueeze(1)
                #print("act shape",actions.shape,"one_hot",F.one_hot(actions).shape)
                self.action_cache=actions
                self.state_cache=state
                self.Q_cache=action_gen(state[:,:,:1],actions)#self.state_meta(state[:,:,:1],hops,mode="Q_value",actions=actions)
                
                value=self.Q_cache
          
          
            
            indici=value.max(dim=0)[1]#reward max
            indici=int(indici)
            y.append(state)
            state=state[indici:indici+1]
           
            state_new=torch.randn_like(state).to("cuda")
            state_new[:,:,0:1,:,:]=state[:,:,0:1,:,:]
            state_new[:,:,self.video_time-1:,:,:]=state[:,:,1:2,:,:]
            if i!= sample_depth[-1]:
                #print("yeee")
                state_new=state_new.clone()
        return state,y  


    def save_pretrained(self, save_dir):
        """
        Save model weights and config, similar to HuggingFace AutoencoderKL.
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save weights
        torch.save(self.state_dict(), save_path / "pytorch_model.bin")

        # Save config
        with open(save_path / "config.json", "w") as f:
            json.dump(self.config, f, indent=4)

        print(f"✅ Model saved to {save_dir}")
    @classmethod
    def from_pretrained(cls, load_dir, map_location=None):
        """
        Load model and config, mimicking HuggingFace from_pretrained logic.
        """
        load_path = Path(load_dir)
        with open(load_path / "config.json", "r") as f:
            config = json.load(f)

        model = cls(config=config)
        state_dict = torch.load(load_path / "pytorch_model.bin", map_location=map_location)
        model.load_state_dict(state_dict)
        model.eval()

        print(f"🔄 Loaded model from {load_dir} in eval mode")
        return model

    

    @torch.no_grad()
    def update_ema(self):
        model_state = self.state_dict()
        #print(self.shadow)
        for name, param in model_state.items():
            if name in self.shadow:
                if self.shadow[name].device != param.device:
                    self.shadow[name] = self.shadow[name].to(param.device)
                
                (self.shadow[name].to(torch.float)).mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def configure_optimizers(
        self,
        learning_rate=1e-4,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        warmup_steps=1000,
        total_steps=200_000,
        min_lr_ratio=0.5,
    ):
        """
        Configure AdamW optimizer and warmup + cosine LR scheduler.
    
        Args:
            learning_rate: Peak learning rate.
            weight_decay: Weight decay applied to matrix-like weights.
            betas: AdamW momentum coefficients.
            eps: AdamW numerical stability constant.
            warmup_steps: Number of linear warmup steps.
            total_steps: Total number of optimizer steps.
            min_lr_ratio: Minimum LR as a fraction of peak LR.
    
        Sets:
            self.optimizer
            self.scheduler
        """
    
        assert total_steps > 0
        assert 0 <= warmup_steps < total_steps
        assert 0 <= min_lr_ratio <= 1
    
        decay_params = []
        no_decay_params = []
    
        for name, param in self.named_parameters():
    
            if not param.requires_grad:
                continue
    
            # Biases and 1D parameters should not receive weight decay.
            if param.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
    
        # AdamW with decoupled weight decay.
        self.optimizer = AdamW(
            [
                {
                    "params": decay_params,
                    "weight_decay": weight_decay,
                },
                {
                    "params": no_decay_params,
                    "weight_decay": 0.0,
                },
            ],
            lr=learning_rate,
            betas=betas,
            eps=eps,
        )
    
        # Linear warmup followed by cosine decay.
        def lr_lambda(step):
    
            if step < warmup_steps:
                return (step + 1) / max(1, warmup_steps)
    
            progress = (step - warmup_steps) / max(
                1, total_steps - warmup_steps
            )
    
            progress = min(progress, 1.0)
    
            cosine_decay = 0.5 * (
                1.0 + torch.cos(
                    torch.tensor(progress * torch.pi)
                ).item()
            )
    
            return min_lr_ratio + (
                1.0 - min_lr_ratio
            ) * cosine_decay
    
        self.scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=lr_lambda,
        )
    
        return self.optimizer, self.scheduler



    # ----------------------------------------------------------------------
    # Sampler.  Paste into your model class as a method, or attach it:
    #     YourModel.euler_sample = euler_sample
    # ----------------------------------------------------------------------
    
    @torch.no_grad()
    def euler_sample(
        self,
        xt,
        hop,
        r,
        device,
        sample_range,
        sample_mode="AR",
        num_steps=50,
        velocity_mode=True,
        dtype=torch.bfloat16,
        mode=1,
        guidance_scale=2.0,
    ):
    
        import torch
    
        self.eval()
    
        B, C, T, H, W = xt.shape
        print("yeeee b")
        # Preserve original input conditioning
        xt = xt.clone().to(dtype)
        r_cond = r.to(device=device, dtype=dtype)
        hop = hop.to(device=device, dtype=dtype) if torch.is_tensor(hop) else hop
    
        # Mode 0 = unconditional
        # Mode 1 = reward conditional
        op_mode_uncond = torch.zeros(B, device=device, dtype=torch.bool)
        op_mode_cond = torch.ones(B, device=device, dtype=torch.bool)
    
        
    
        # Unconditional reward condition
        r_uncond = torch.zeros_like(r_cond,dtype=dtype)
    
        tokens_per_frame = self.tpf
    
        def build_attn_mask(
            frame_attn_mask: torch.Tensor,
            tokens_per_frame: int = 100
        ):
            m = frame_attn_mask.unsqueeze(1).unsqueeze(1)
            m = m.repeat_interleave(tokens_per_frame, dim=-1)
    
            n = m.size(-1)
    
            
    
            m = m.repeat_interleave(n, dim=-2)
    
           
            return m
    
        def frame_attn(mode, group, T, B, device):
            idx = torch.arange(T, device=device)
            last = max(group)
    
            if mode == "AR":
                attn = idx <= last
    
            elif mode == "INTR":
                attn = (
                    (idx == 0)
                    | (idx == T - 1)
                    | ((idx >= 1) & (idx <= last))
                )
    
            elif mode == "JOINT":
                attn = torch.ones(
                    T, dtype=torch.bool, device=device
                )
    
            else:
                raise ValueError(f"Unknown sampling mode: {mode}")
    
            return attn.unsqueeze(0).expand(B, T)
    
        def groups_fn(mode, sample_range, T):
    
            if mode == "JOINT":
                return [list(range(T))]
    
            start, end = sample_range
    
            if not (0 <= start < end <= T):
                raise ValueError(
                    f"Invalid sample_range {sample_range} for T={T}"
                )
    
            if mode == "INTR" and not (
                start >= 1 and end <= T - 1
            ):
                raise ValueError(
                    "INTR requires sample_range inside [1, T-1)."
                )
    
            return [[f] for f in range(start, end)]
    
        groups = groups_fn(sample_mode, sample_range, T)
    
        timesteps = torch.linspace(
            0.0, 1.0, num_steps + 1
        ).tolist()
    
        
    
        with torch.autocast("cuda", dtype=dtype):
    
            for group in groups:
    
                attn_f = frame_attn(
                    sample_mode, group, T, B, device
                )
    
                attn_mask = build_attn_mask(
                    attn_f, tokens_per_frame
                )
    
                keep = attn_f.reshape(B, 1, T, 1, 1)
    
                # Sample initial noise once.
                # Both conditional and unconditional passes
                # will use exactly the same xt.
                xt[:, :, group] = torch.randn_like(
                    xt[:, :, group]
                )
    
                for i in range(num_steps):
    
                    t_a = timesteps[i]
                    t_b = timesteps[i + 1]
    
                    t_1 = torch.full(
                        (B,), t_a, device=device
                    )
    
                    t_2 = torch.full(
                        (B,),
                        t_a if velocity_mode else t_b,
                        device=device
                    )
    
                    x_in = torch.where(
                        keep,
                        xt,
                        torch.zeros_like(xt)
                    ).to(dtype)
    
                    # ---------------------------------
                    # Unconditional prediction (mode 0)
                    # ---------------------------------
    
                    u_uncond = self.forward(
                        x_in,
                        t_1,
                        t_2,
                        hop,
                        r_uncond,
                        op_mode_uncond,
                        attn_mask,
                        
                    )
    
                    # ---------------------------------
                    # Conditional prediction (mode 1)
                    # ---------------------------------
    
                    u_cond= self.forward(
                        x_in,
                        t_1,
                        t_2,
                        hop,
                        r_cond,
                        op_mode_cond,
                        attn_mask,
                      
                    )
    
                    # ---------------------------------
                    # Classifier-free guidance
                    # ---------------------------------
    
                    u = (
                        u_uncond
                        + guidance_scale * (
                            u_cond - u_uncond
                        )
                    )
    
                    # Euler integration
                    xt[:, :, group] += (
                        (t_b - t_a) * u[:, :, group]
                    )
    
                    # Keep conditional action prediction
                   
    
              
    
        return xt


    from torchvision.utils import make_grid
    
    def forward(self, x, t1,t2,h,r,reward_condition,mask=None):
        # Patchify
        #print("r_shape",r.shape)
        #print("rc_shape",reward_condition.shape)
        #print(op_mode)
        
        r=torch.where(reward_condition,r,0)
        
       
        r=torch.cat([r.unsqueeze(1),reward_condition.unsqueeze(1)],dim=-1).to(x.dtype)
        # print(x.shape)
        self.patch_embed_layer.video_time=x.size(2)
        self.nt=x.size(2)
        #print("pre pemb shape",actions.shape)
       # print("x d", x.dtype)
        out = self.patch_embed_layer(x)
        #print(out.shape)
        t2=(t1-t2)*50
        t1=t1*50
       # r=r*50
        #print("patch_embd_out",out.shape)
        # Compute Timestep representation
        # t_emb -> (Batch, timestep_emb_dim)
        t1_emb = get_time_embedding_CL(t1.float(), self.timestep_emb_dim).to(x.dtype)
        t2_emb = get_time_embedding_CL(t2.float(), self.timestep_emb_dim).to(x.dtype)
        h_emb = get_time_embedding(h.float(), self.timestep_emb_dim).to(x.dtype)
        #print(r.shape,h.shape)
        r_emb = self.get_reward_embedding(r)
        #print(r_emb)#self.get_reward_embedding(torch.as_tensor(r,device=x.device))
        #print(op_mode.dtype)
        
        #r_emb = get_time_embedding(torch.as_tensor(r,device=x.device).long(), self.timestep_emb_dim)
       # print(t1_emb.device,t2_emb.device,h_emb.device,r_emb.device)
        #print(t1_emb.dtype,t2_emb.dtype,h_emb.dtype,r_emb.dtype)
        #print(t1_emb.shape,t2_emb.shape,h_emb.shape,r_emb.shape)
        t_emb=torch.cat([t1_emb,t2_emb,h_emb,r_emb],dim=-1)
        # (Batch, timestep_emb_dim) -> (Batch, hidden_size)
        t_emb = self.t_proj(t_emb)

        # Go through the transformer layers
        for idx,layer in enumerate(self.layers):
            out = layer(out, t_emb,mask=mask)
            self.kv[idx]=out
        #self.kv=torch.stack(self.kv)
        # Shift and scale predictions for output normalization
        pre_mlp_shift, pre_mlp_scale = self.adaptive_norm_layer(t_emb).chunk(2, dim=1)
        out = (self.norm(out) * (1 + pre_mlp_scale.unsqueeze(1)) +
               pre_mlp_shift.unsqueeze(1))

        # Unpatchify
        # (B,patches,hidden_size) -> (B,patches,channels * patch_width * patch_height)
        #cls=torch.nn.functional.tanh(self.proj_out_cls(out[:,:1,:]))
        
            
            
        
        out = self.proj_out(out)
        #cls=0
        
        out = rearrange(out, 'b (nt nh nw) (pt ph pw c) -> b c (nt pt) (nh ph) (nw pw)',
                        ph=self.patch_height,
                        pw=self.patch_width,
                        pt=self.patch_time,
                        nt=self.nt,
                        nw=self.nw,
                        nh=self.nh)
        return out
