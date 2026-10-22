from torch import nn
from torchvision.models import resnet50

class SimpleSiameseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet_layer = resnet50()
        self.resnet_layer.fc = nn.Identity()
        self.predictor = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 2048)
        )
        self.projector = nn.Sequential(
            nn.Linear(2048, 2048, bias=False),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2048, bias=False),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2048, bias=False),
            nn.BatchNorm1d(2048, affine=False)
        )

    def forward(self, view1, view2):
        emb1 = self.resnet_layer(view1)
        emb2 = self.resnet_layer(view2)
        z1 = self.projector(emb1)
        z2 = self.projector(emb2)
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        return p1, p2, z1, z2