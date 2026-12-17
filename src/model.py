import torch.nn as nn
import torchvision.models as models


class MyModel(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = ...

    def forward(self, X):
        return self.net(X)
