from model.multi_scale_feature_extraction import MultiScaleFeatureExtraction
from model.mlp import MLP
import torch
import torch.nn as nn

class MultiScaleModel(nn.Module):
    def __init__(self, input_size):
        super(MultiScaleModel, self).__init__()
        self.feature_extraction = MultiScaleFeatureExtraction()
        self.regressor = MLP(input_size)  #self.regressor = MLP(768)
    
    def forward(self, x):
        feature = self.feature_extraction(x)
        print(feature.shape)
        predict = self.regressor(feature)
        return predict