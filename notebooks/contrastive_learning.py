import torch
from torch import nn
from torch.nn import functional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss Function (NT-Xent Loss)
    - Normalized Temperature-scaled Cross Entropy Loss.
    - For a batch of N images, there are 2N samples (each with two views).
    - Each positive pair is contrasted against 2(N - 1) negative pairs.
    - Encourages similar pairs to have high cosine similarity.
    """
    def __init__(self, temp: float = 0.9):
        super().__init__()
        if temp <= 0.0:
            raise ValueError("Temperature must be greater than 0.")
        self.temp = temp

    def forward(self, z1, z2):
        N = z1.size(0)
        if z1.size(0) != z2.size(0):
            raise ValueError("Both views must have the same batch size.")
        z = torch.cat([z1, z2], dim=0)
        z = F.normalize(z, dim=1)
        similarity = z @ z.T
        logits = similarity / self.temp
        mask = torch.eye(
            2 * N,
            dtype=torch.bool,
            device=z.device
        )
        logits = logits.masked_fill(mask, float("-inf"))
        positive_indices = torch.cat([
            torch.arange(N, 2 * N, device=z.device),
            torch.arange(0, N, device=z.device)
        ])
        loss = F.cross_entropy(logits, positive_indices)
        return loss


class SimCLRMonochrome(nn.Module):
    def __init__(self, out_features: int = 1024):
        super().__init__()
        backbone = torch.hub.load(
            'ultralytics/yolov5',
            'yolov5s',
            pretrained=False,
            autoshape=False,
            skip_validation=True
        )
        first_conv = backbone.model[0].conv
        grayscale_conv = nn.Conv2d(
            in_channels=1,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            dilation=first_conv.dilation,
            groups=first_conv.groups,
            bias=(first_conv.bias is not None),
            padding_mode=first_conv.padding_mode
        )
        nn.init.kaiming_normal_(grayscale_conv.weight,mode="fan_out",nonlinearity="relu")
        if grayscale_conv.bias is not None:
            nn.init.zeros_(grayscale_conv.bias)
        backbone.model[0].conv = grayscale_conv
        self.yolo_backbone = nn.Sequential(
            *backbone.model[:10]
        )
        self.embedder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.projector_layer = nn.Sequential(
            nn.Linear(in_features=512,out_features=out_features),
            nn.SiLU(),
            nn.Linear(in_features=out_features,out_features=512)
        )

    def forward(self, x):
        if x.shape[1] != 1:
            raise ValueError(
                f"Expected monochromatic input with 1 channel, "
                f"received {x.shape[1]} channels."
            )
        h = self.yolo_backbone(x)
        h = self.embedder(h)
        z = self.projector_layer(h)
        return h, z


class SimCLRColor(nn.Module):
    def __init__(self, out_features: int=1024):
        super().__init__()
        self.yolo_backbone = torch.hub.load(
            'ultralytics/yolov5',
            'yolov5s',
            pretrained=False,
            autoshape=False,
            skip_validation=True
        )
        self.yolo_backbone = nn.Sequential(
            *self.yolo_backbone.model[:10]
        )
        self.embedder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.projector_layer = nn.Sequential(
            nn.Linear(in_features=512, out_features=out_features),
            nn.SiLU(),
            nn.Linear(in_features=out_features,out_features=512),
        )   

    def forward(self, x):
        h = self.yolo_backbone(x)
        h = self.embedder(h)
        z = self.projector_layer(h)
        return h, z