"""Depth Anything V2 with a learnable reciprocal calibration and residual head."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import pipeline


class AttentionalResblock(nn.Module):
    """Full-resolution residual block with local spatial attention; no normalization."""

    def __init__(self, channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.mix1 = nn.Conv2d(channels, channels, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.mix2 = nn.Conv2d(channels, channels, 1)
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels),
            nn.Conv2d(channels, channels, 1),
        )
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x):
        residual = self.mix2(self.conv2(self.activation(self.mix1(self.conv1(x)))))
        gate = torch.sigmoid(self.attention(residual))
        return self.activation(x + residual * gate)


class ResidualNonLocal(nn.Module):
    """Global spatial interaction with linear-memory attention and a residual."""

    def __init__(self, channels=32):
        super().__init__()
        attention_channels = max(1, channels // 4)
        self.query = nn.Conv2d(channels, attention_channels, 1)
        self.key = nn.Conv2d(channels, attention_channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.projection = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        batch, channels, height, width = x.shape
        query = self.query(x).flatten(2).softmax(dim=1)
        key = self.key(x).flatten(2).softmax(dim=2)
        value = self.value(x).flatten(2)
        context = torch.bmm(value, key.transpose(1, 2))
        attended = torch.bmm(context, query).reshape(batch, channels, height, width)
        return x + self.scale * self.projection(attended)


class NonLocalResBlock(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.local = AttentionalResblock(channels)
        self.nonlocal_attention = ResidualNonLocal(channels)

    def forward(self, features):
        return self.nonlocal_attention(self.local(features))


class PretrainedDepthNet(nn.Module):
    """Return (ray-presence probability, final depth), both [B,1,H,W].

    The original depth branch is retained. The mask combines its features
    with features extracted directly from the RGB image.
    """

    def __init__(self, use_precomputed=False):
        super().__init__()
        self.use_precomputed = use_precomputed
        if use_precomputed:
            self.backbone = None
            self.image_processor = None
            print("Using cached Depth Anything maps; backbone not loaded.", flush=True)
        else:
            device = 0 if torch.cuda.is_available() else -1
            pipe = pipeline(
                task="depth-estimation",
                model="depth-anything/Depth-Anything-V2-Small-hf",
                device=device,
            )
            print("Depth Anything weights loaded; building the correction network...", flush=True)
            self.backbone = pipe.model
            self.backbone.requires_grad_(False)
            self.backbone.eval()
            self.image_processor = pipe.image_processor
        self.a = nn.Parameter(torch.tensor(43.5726))
        self.b = nn.Parameter(torch.tensor(9.3075))
        self.input_projection = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.blocks = nn.Sequential(*(NonLocalResBlock(128) for _ in range(3)))
        self.output_head = nn.Conv2d(128, 2, kernel_size=1)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=31, padding=15),
            nn.LeakyReLU(0.1),
        )
        self.rgb_blocks = nn.Sequential(*(NonLocalResBlock(128) for _ in range(2)))
        self.mask_fusion = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        print("Correction network ready.", flush=True)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, rgb, depth_feature=None):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("expected RGB [B,3,H,W]")
        if depth_feature is None:
            if self.backbone is None:
                raise ValueError("cached Depth Anything map is required")
            images = [
                Image.fromarray((image.detach().cpu().permute(1, 2, 0)
                                 .clamp(0, 1).numpy() * 255).round().astype(np.uint8))
                for image in rgb
            ]
            pixels = self.image_processor(images=images, return_tensors="pt").pixel_values
            pixels = pixels.to(device=rgb.device, dtype=rgb.dtype)
            with torch.no_grad():
                x = self.backbone(pixel_values=pixels).predicted_depth.unsqueeze(1)
            x = F.interpolate(x, size=rgb.shape[-2:], mode="bicubic", align_corners=False)
        else:
            if depth_feature.shape != (rgb.shape[0], 1, *rgb.shape[-2:]):
                raise ValueError("cached depth map must have shape [B,1,H,W]")
            x = depth_feature.to(device=rgb.device, dtype=rgb.dtype)
        depth_features = self.blocks(self.input_projection(x))
        correction = self.output_head(depth_features)
        depth_residual = correction[:, :1]
        rgb_features = self.rgb_blocks(self.rgb_stem(rgb))
        mask_logits = self.mask_fusion(torch.cat((depth_features, rgb_features), dim=1))
        mask_probability = torch.sigmoid(mask_logits)
        # Depth Anything predicts nonnegative depth. Keep the denominator
        # positive even if calibration parameters drift during training.
        denominator = x.float() + F.softplus(self.b) + 1e-6
        depth = self.a.float() / denominator + depth_residual.float()
        return mask_probability, depth
