import torch 
import pandas as pd
import numpy as np

import requests
from model.Model import Model 
from constant import args, URL_CAM #URL phổ
from .serializers import SpectrumSerializer

def get_spectrum(): # lấy phổ lấy đi Khải
    serializer = SpectrumSerializer(data=request.data)
    if serializer.is_valid():
        return serializer.validated_data['data']

# tiền xử lý phổ
class NIRDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, is_train=True):
        data = pd.read_csv(csv_path)
        X = data[[f'Wavelength_{i}' for i in range(1, 513, 1)]].values.reshape(-1, 1, 512, 1)
        self.X = torch.from_numpy(X).type(torch.float)

        def map_func(name):
            if name == 'Apple':
                return 0
            elif name == 'Broccoli':
                return 1
            elif name == 'Leek':
                return 2
            elif name == 'Mushroom':
                return 3
            
        y = data['Name'].values.tolist()
        y = np.array(list(map(map_func, y)))
        self.y = torch.from_numpy(y).type(torch.int64)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, i):
        return self.X[i], self.y[i]
    

def load_model(path_weight):  
    model= Model(
        channel_size=args.channel_out,
        patch_size=4,
        num_layers=args.num_layers,
        embedding_dim=128,
        num_heads=args.num_heads,
        hidden_dim=256,
        dropout=0.1,
        num_classes=args.num_classes,
        type_mlp=args.type_mlp
    )
    model.load_state_dict(
        torch.load(
            path_weight, 
            map_location="cpu"
        )['model_state_dict']
    )

    return model