import torch
import torch.nn as nn

class MultiKernelBlock(nn.Module):
    def __init__(self, Cout):
        super().__init__()
        self.conv1 = nn.Conv2d(1, Cout, kernel_size=(4, 1), stride=(4, 1), padding=(0, 0))
        self.conv2 = nn.Conv2d(1, Cout, kernel_size=(8, 1), stride=(4, 1), padding=(3, 0))
        self.conv3 = nn.Conv2d(1, Cout, kernel_size=(16, 1), stride=(4, 1), padding=(7, 0))
        self.conv4 = nn.Conv2d(1, Cout, kernel_size=(32, 1), stride=(4, 1), padding=(15, 0))
    
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        return torch.concat((x1, x2, x3, x4), dim=2)