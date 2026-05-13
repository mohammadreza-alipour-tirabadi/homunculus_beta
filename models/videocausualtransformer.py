import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import numpy as np
from typing import Optional, Tuple

import json

def tokenize(image_seq):
    B,C,T,H,W = image_seq.shape
    image_seq=rearrange(image_seq,"B C T H W -> (B T) C H W")
    image_seq_encode=vae.encoder(image_seq)
    # B,C,T,H,W = image_seq.shape
    _,tok,_=vae.quantizer(image_seq_encode.flatten(start_dim=2))
    tok=tok.reshape(B,T,H//16,W//16)
    #tok=torch.cat([tok,torch.full(tok.shape, 2049, dtype=torch.int32)[:,:1,:,:]],dim=1)
    return tok
class VideoCausalTransformer(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 d_model: int,
                 nhead: int,
                 num_layers: int,
                 dim_feedforward: int,
                 dropout: float = 0.1,
                 pad_idx: int = 0,
                device="cpu",
                grid_size=(5,10,10),
                seq_len=500):
        super().__init__()
        self.pad_idx = pad_idx
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout,
                                                   batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(device)
        self.output_head = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.device=device
        
        self.pad_idx = pad_idx
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
 
      #  self.token_embedding.weight=self.output_head.weight #weight tiying
        self.pos_emb_dim=self.d_model
        self.grid_size=grid_size
        pos_emb=self.get_patch_position_embedding().to(device)
        self.register_buffer('pos_emb', pos_emb)
        self.to(device)
        start_token=self._make_start_token().detach().to(device)
        self.register_buffer('start_token', start_token)
        causal_mask = self._generate_square_subsequent_mask(seq_len).to(self.device)
        causal_mask[:400,400:] = 0
        self.register_buffer('causal_mask', causal_mask)
    def _make_start_token(self) -> torch.Tensor:
        """Compute the starting token embedding (useful for autoregressive generation)."""
        pos = self.get_grid_position(
            torch.tensor([6], device=self.device),
            torch.tensor([6], device=self.device),
            torch.tensor([6], device=self.device)
        ).squeeze(0)  # (d_model,)
        tok = self.token_embedding(torch.tensor([2049], device=self.device)).squeeze(0)  # (d_model,)
        return pos + tok
    def _generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """Causal mask of shape (sz, sz) with -inf above diagonal."""
        return torch.triu(torch.full((sz, sz), -torch.inf), diagonal=1)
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

        
    def get_patch_position_embedding(self):
        assert self.pos_emb_dim % 6 == 0, 'Position embedding dimension must be divisible by 4'
        grid_size_t,grid_size_h, grid_size_w = self.grid_size
        grid_t = torch.arange(grid_size_t, dtype=torch.float32, device=self.device)
        grid_h = torch.arange(grid_size_h, dtype=torch.float32, device=self.device)
        grid_w = torch.arange(grid_size_w, dtype=torch.float32, device=self.device)
        
        grid = torch.meshgrid(grid_t,grid_h, grid_w, indexing='ij')
        grid = torch.stack(grid, dim=0)
    
        # grid_h_positions -> (Number of patch tokens,)
        grid_t_positions = grid[0]#.reshape(-1)
        grid_h_positions = grid[1]#.reshape(-1)
        grid_w_positions = grid[2]#.reshape(-1)
        # factor = 10000^(2i/d_model)
        
        #print(grid_h_positions.unsqueeze(-1).shape)
       # print(grid_h_positions)
        return self.get_grid_position(grid_t_positions,grid_h_positions,grid_w_positions)
    def get_grid_position(self,grid_t_positions,grid_h_positions,grid_w_positions):
        factor = 10000 ** ((torch.arange(
            start=0,
            end=self.pos_emb_dim // 6,
            dtype=torch.float32,
            device=self.device) / (self.pos_emb_dim // 6))
                           
        )
        grid_t_emb = grid_t_positions.unsqueeze(-1).repeat(1,1,1, self.pos_emb_dim // 6) / factor
        grid_t_emb = torch.cat([torch.sin(grid_t_emb), torch.cos(grid_t_emb)], dim=-1)
        
        grid_h_emb = grid_h_positions.unsqueeze(-1).repeat(1,1,1, self.pos_emb_dim // 6) / factor
        grid_h_emb = torch.cat([torch.sin(grid_h_emb), torch.cos(grid_h_emb)], dim=-1)
        # grid_h_emb -> (Number of patch tokens, pos_emb_dim // 2)
    
        grid_w_emb = grid_w_positions.unsqueeze(-1).repeat(1,1,1, self.pos_emb_dim // 6) / factor
        grid_w_emb = torch.cat([torch.sin(grid_w_emb), torch.cos(grid_w_emb)], dim=-1)
        pos_emb = torch.cat([grid_t_emb,grid_h_emb, grid_w_emb], dim=-1)
    
        # pos_emb -> (Number of patch tokens, pos_emb_dim)
        return pos_emb
    def save_pretrained(self, save_directory: str) -> None:
        """
        Save model weights and configuration.
        Creates the directory if it doesn't exist and writes:
            config.json
            pytorch_model.bin
        """
        os.makedirs(save_directory, exist_ok=True)

        # Save configuration (all init args)
        config = {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "pad_idx": self.pad_idx,
            "grid_size": self.grid_size,
            # device is not saved; user specifies when loading
        }
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        # Save state dict
        state_dict_path = os.path.join(save_directory, "pytorch_model.bin")
        torch.save(self.state_dict(), state_dict_path)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_path: str,
        device: Optional[str] = None,
        **kwargs,
    ) -> "VideoCausalTransformer":
        """
        Load a pretrained model from a directory.
        Reads config.json and pytorch_model.bin, instantiates the model,
        loads the weights, and moves it to the specified device (or cuda if available).
        Additional kwargs can override config parameters.
        """
        config_path = os.path.join(pretrained_model_path, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"config.json not found in {pretrained_model_path}")

        with open(config_path, "r") as f:
            config = json.load(f)

        # Allow overriding config values with kwargs
        config.update(kwargs)

        # Remove device from config if present (we handle it separately)
        if "device" in config:
            del config["device"]

        # Instantiate model
        model = cls(**config)

        # Load state dict
        state_dict_path = os.path.join(pretrained_model_path, "pytorch_model.bin")
        if not os.path.isfile(state_dict_path):
            raise FileNotFoundError(f"pytorch_model.bin not found in {pretrained_model_path}")

        # map_location allows moving the checkpoint to the desired device
        map_location = None
        if device is not None:
            map_location = torch.device(device)
        else:
            # Default: use CUDA if available
            map_location = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        state_dict = torch.load(state_dict_path, map_location=map_location)
        model.load_state_dict(state_dict)

        # Move model to target device and set self.device
        if device is not None:
            model.to(device)
            model.device = device
        else:
            default_device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(default_device)
            model.device = default_device

        # Recompute the fixed start token on the correct device
        model.start_token = model._make_start_token().detach().to(model.device)

        return model
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, seq_len) token indices
        returns: logits (batch_size, seq_len, vocab_size)
        """
        
        # Create padding mask: True where token is PAD_IDX
        #src_key_padding_mask = (x.flatten(start_dim=1) == self.pad_idx)  # (batch_size, seq_len)
        
        # Embed tokens and add positional encoding
        x_emb =  self.token_embedding(x) * math.sqrt(self.d_model)
        # scale
        x_emb += self.pos_emb 
        x_emb =  x_emb.flatten(start_dim=1,end_dim=3)
        # Causal attention mask
        x_emb =  torch.cat([self.start_token.repeat(x_emb.size(0),1,1),x_emb],dim=1)[:,:500,:]
        #print(x_emb.shape)
        
        #print(src_key_padding_mask.shape)
        #print(causal_mask)
        # Transformer encoder with causal mask
        # src_key_padding_mask expects True for padded positions to be ignored
        memory =  self.transformer_encoder(x_emb,
                                          mask=self.causal_mask)
                                          #src_key_padding_mask=src_key_padding_mask)
        logits =  self.output_head(memory)
        return logits