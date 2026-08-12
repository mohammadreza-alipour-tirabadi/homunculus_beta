import sys
sys.path.append("../")
import torch
import torch.nn as nn
from einops import rearrange
from models.patch_embed_agent import PatchEmbedding

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')




import torch
import torch.nn as nn
#from models.patch_embed import PatchEmbedding
from models.transformer_layer import TransformerLayer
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

        self.timestep_emb_dim = config['timestep_emb_dim']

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
            nn.Linear(self.timestep_emb_dim*3, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )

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
        self.proj_out_cls=nn.Sequential(nn.Linear(self.hidden_size,1),
                                       nn.Tanh())
        self.get_reward_embedding=nn.Linear(2,self.timestep_emb_dim)
        ############################
        # DiT Layer Initialization #
        ############################
        nn.init.normal_(self.t_proj[0].weight, std=0.02)
        nn.init.normal_(self.t_proj[2].weight, std=0.02)

        nn.init.constant_(self.adaptive_norm_layer[-1].weight, 0)
        nn.init.constant_(self.adaptive_norm_layer[-1].bias, 0)

        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)
        self.num_steps=50
        ar=torch.tril(torch.ones(4,4)).repeat_interleave(100,dim=-1)
        ar=torch.cat([torch.ones(ar.size(0),1),ar],dim=1)
        self.register_buffer("AR_basemask",ar)
        self.register_buffer("INTR_basemask",ar)
        self.INTR_basemask[:,-100:]=1
        self.AR_basemask.contiguous().to(torch.bool)
        self.INTR_basemask.contiguous().to(torch.bool)
        self.kv=[]
        for i in range(num_layers):
            self.kv.append([])
        #del ar
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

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
    def euler_sample(self,xt, hop,target_reward, device,sample_range,sample_mode="AR"):
        
        B,C,T,H,W=xt.shape
        num_steps=self.num_steps
        if sample_mode == "INTR":
            xt[:,:,sample_range[0]:sample_range[1],:,:] = torch.randn_like(xt)[:,:,sample_range[0]:sample_range[1],:,:]
        elif sample_mode == "AR" :
            xt[:,:,sample_range[0]:,:,:]=torch.randn_like(xt)[:,:,sample_range[0]:,:,:]
        else:
            raise TypeError("Expected sample mode to be AR or INTR got some other shit")
        self.eval()
        base_mask= self.INTR_basemask if sample_mode == "INTR" else self.AR_basemask 
        xt[:,:,sample_range[0]:sample_range[1],:,:] = torch.randn(xt.shape, device=device)[:,:,sample_range[0]:sample_range[1],:,:]
        dt = 1.0 / num_steps
        for frame in range(sample_range[0],sample_range[1]):
            for i in range(num_steps):
                t = torch.full((xt.size(0),), i * dt, device=device)
                v = self.forward(xt, t, hop,target_reward,mask=base_mask[frame-1])
                #print(v[0].shape)
                xt[:,:,frame:frame+1,:,:] = (xt + v[0] * dt)[:,:,frame:frame+1,:,:]
  
        self.train()
        return xt     
    def forward(self, x, t,h,r,mask=None):
        # Patchify
        #print("r_shape",r.shape)
        out = self.patch_embed_layer(x)
        #print(out.shape)
        
        #print("patch_embd_out",out.shape)
        # Compute Timestep representation
        # t_emb -> (Batch, timestep_emb_dim)
        t_emb = get_time_embedding(torch.as_tensor(t,device=x.device).long(), self.timestep_emb_dim)
        h_emb = get_time_embedding(torch.as_tensor(h,device=x.device).long(), self.timestep_emb_dim)
        r_emb = self.get_reward_embedding(torch.as_tensor(r,device=x.device))
        #print(t_emb.device,h_emb.device,r_emb.device)
        t_emb=torch.cat([t_emb,h_emb,r_emb],dim=-1)
        # (Batch, timestep_emb_dim) -> (Batch, hidden_size)
        t_emb = self.t_proj(t_emb)

        # Go through the transformer layers
        for idx,layer in enumerate(self.layers):
            out = layer(out, t_emb,mask=mask)
            self.kv[idx]=out

        # Shift and scale predictions for output normalization
        pre_mlp_shift, pre_mlp_scale = self.adaptive_norm_layer(t_emb).chunk(2, dim=1)
        out = (self.norm(out) * (1 + pre_mlp_scale.unsqueeze(1)) +
               pre_mlp_shift.unsqueeze(1))

        # Unpatchify
        # (B,patches,hidden_size) -> (B,patches,channels * patch_width * patch_height)
        cls=self.proj_out_cls(out[:,:1,:])
        out = self.proj_out(out[:,1:,:])
        
        
        out = rearrange(out, 'b (nt nh nw) (pt ph pw c) -> b c (nt pt) (nh ph) (nw pw)',
                        ph=self.patch_height,
                        pw=self.patch_width,
                        pt=self.patch_time,
                        nt=self.nt,
                        nw=self.nw,
                        nh=self.nh)
        return out,cls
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