import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence


# ==================================================
# Pre-activation residual block with BatchNorm (PPOResNet style)
# ==================================================

class ProcgenResidualBlock(nn.Module):

    def __init__(self, channels: int, use_batch_norm: bool = True, bn_momentum: float = 0.1):
        super().__init__()

        self.bn1 = nn.BatchNorm2d(channels, momentum=bn_momentum) if use_batch_norm else nn.Identity()
        self.bn2 = nn.BatchNorm2d(channels, momentum=bn_momentum) if use_batch_norm else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=not use_batch_norm)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=not use_batch_norm)

    def forward(self, x):
        identity = x
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        return identity + out


# ==================================================
# Stage: conv -> BN -> ReLU -> maxpool(3,2,1) -> residual blocks
# ==================================================

class ProcgenResNetStage(nn.Module):

    def __init__(self, in_channels, out_channels, num_blocks=2, use_batch_norm=True, bn_momentum=0.1):
        super().__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=not use_batch_norm)
        self.bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum) if use_batch_norm else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.blocks = nn.Sequential(*[
            ProcgenResidualBlock(out_channels, use_batch_norm, bn_momentum)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        x = self.relu(self.bn(self.conv(x)))
        x = self.pool(x)
        return self.blocks(x)


# ==================================================
# Image encoder
# ==================================================

class ProcgenEncoder(nn.Module):

    def __init__(
        self,
        in_channels: int = 3,
        feature_dim: int = 256,
        channels: Sequence[int] = (16, 32, 32),
        blocks_per_stage: Sequence[int] = (2, 2, 2),
        pool_grid: int = 8,
        use_batch_norm: bool = True,
        bn_momentum: float = 0.1,
        feature_relu: bool = False,
    ):
        super().__init__()

        if len(channels) != len(blocks_per_stage):
            raise ValueError("channels and blocks_per_stage must have equal lengths")

        stages, cur = [], in_channels
        for out_c, n in zip(channels, blocks_per_stage):
            stages.append(ProcgenResNetStage(cur, out_c, n, use_batch_norm, bn_momentum))
            cur = out_c

        self.stages = nn.Sequential(*stages)
        self.final_relu = nn.ReLU(inplace=True)
        self.spatial_pool = nn.AdaptiveAvgPool2d((pool_grid, pool_grid))
        self.fc = nn.Linear(channels[-1] * pool_grid * pool_grid, feature_dim)
        self.feature_relu = feature_relu   # False = linear features (what the sweeps used)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.fc.weight, gain=1.0)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = self.final_relu(self.stages(x))
        h = torch.flatten(self.spatial_pool(h), 1)
        h = self.fc(h)
        return F.relu(h) if self.feature_relu else h


def make_mlp(input_dim, output_dim, hidden_dims=(), dropout=0.0):
    layers, cur = [], input_dim
    for h in hidden_dims:
        layers += [nn.Linear(cur, h), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        cur = h
    layers.append(nn.Linear(cur, output_dim))
    return nn.Sequential(*layers)


# ==================================================
# Full model: shared encoder + Q(s,a) head + inverse-dynamics head
# ==================================================

class ChaserModel(nn.Module):

    def __init__(
        self,
        num_actions: int = 16,
        in_channels: int = 3,
        feature_dim: int = 256,
        channels: Sequence[int] = (16, 32, 32),
        blocks_per_stage: Sequence[int] = (2, 2, 2),
        pool_grid: int = 8,
        use_batch_norm: bool = True,
        bn_momentum: float = 0.1,
        feature_relu: bool = False,
        q_head_hidden_dims: Sequence[int] = (512,),
        idm_head_hidden_dims: Sequence[int] = (512,),
        head_dropout: float = 0.0,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.feature_dim = feature_dim

        self.encoder = ProcgenEncoder(
            in_channels, feature_dim, channels, blocks_per_stage,
            pool_grid, use_batch_norm, bn_momentum, feature_relu
        )
        self.q_head = make_mlp(feature_dim + num_actions, 1, q_head_hidden_dims, head_dropout)
        self.idm_head = make_mlp(feature_dim * 2, num_actions, idm_head_hidden_dims, head_dropout)

    def encode(self, x):
        return self.encoder(x)

    def _encode_action(self, action, batch_size, dtype):
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.to(device=next(self.parameters()).device)

        if action.ndim == 2 and action.shape[1] == self.num_actions:
            if action.shape[0] != batch_size:
                raise ValueError("Action batch size does not match image batch size")
            return action.to(dtype=dtype)

        if action.ndim == 2 and action.shape[1] == 1:
            action = action.squeeze(1)
        if action.ndim != 1:
            raise ValueError("Actions must have shape [B], [B,1], or [B,num_actions]")
        if action.shape[0] != batch_size:
            raise ValueError("Action batch size does not match image batch size")

        action = action.long()
        if action.numel() > 0 and (action.min().item() < 0 or action.max().item() >= self.num_actions):
            raise ValueError(f"Action indices must be in [0, {self.num_actions - 1}]")

        return F.one_hot(action, num_classes=self.num_actions).to(dtype=dtype)

    # --- heads on pre-computed features (lets the training loop encode s0,s1 once) ---

    def q_from_features(self, feat, action):
        a = self._encode_action(action, feat.shape[0], feat.dtype)
        return self.q_head(torch.cat([feat, a], dim=1))

    def idm_from_features(self, feat1, feat2):
        return self.idm_head(torch.cat([feat1, feat2], dim=1))

    # --- original public interface ---

    def forward(self, image, action):
        """Q(s,a) -> [B,1]"""
        if image.ndim==5:
            image=image.squeeze(2)
        return self.q_from_features(self.encode(image), action)

    def predict_inverse_dynamics(self, image1, image2):
        """IDM logits -> [B,num_actions]"""
        if image1.ndim==5:
            image1,image2=image1.squeeze(2),image2.squeeze(2)
        if image1.shape[0] != image2.shape[0]:
            raise ValueError("The two image batches must have equal size")
        f1, f2 = self.encode(torch.cat([image1, image2], dim=0)).chunk(2, dim=0)
        return self.idm_from_features(f1, f2)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
