import torch
from torch import nn
from torch.nn import functional

class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss Function (NT-Xent Loss) 
    - For Normalized Temperature-scaled Cross Entropy Loss.
    - For a batch of N images, there are 2N samples (each with two views).
    - Each positive pair is contrasted against 2(N - 1) negative pairs.
    - Loss encourages similar pairs to have high cosine similarity:
    
    """
    def __init__(self, temp: float = 0.9):
        super().__init__()
        self.temp = temp
        
    def forward(self, z1, z2):
        z = torch.cat([z1, z2], dim=0)
        z = functional.normalize(z, dim=1)
        similarity = z @ z.T
        mask = ~torch.eye(z.size(0), dtype=torch.bool,device=z.device)
        if self.temp <= 0.0:
            raise ZeroDivisionError("Temperature must be a greater than 0")
        expsum = torch.exp(similarity / self.temp)
        denominator = expsum.masked_fill(~mask, 0).sum(dim=1)
        N = z1.size(0)
        positive_indices = torch.cat([torch.arange(N, 2*N,device=z.device),torch.arange(0, N,device=z.device)])
        loss = -torch.log(expsum[torch.arange(2*N,device=z.device),positive_indices]/ denominator)
        return loss.mean()

class SimCLR(nn.Module):
    def __init__(self, out_features: int=1024):
        super().__init__()
        self.yolo_backbone = torch.hub.load(
            'ultralytics/yolov5',
            'yolov5s',
            pretrained=False,
            autoshape=False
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