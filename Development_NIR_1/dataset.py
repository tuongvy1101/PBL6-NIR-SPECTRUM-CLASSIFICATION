import pandas as pd
import torch
import numpy as np

class NIRDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, target):
        df = pd.read_csv(csv_path)
        X = df[[f'Trans_Tot_{i}' for i in range(1, 257)]].values 
        X = np.pad(X, ((0, 0), (128, 128)), 'constant', constant_values=0).reshape(-1, 1, 512)
        self.X = torch.from_numpy(X).type(torch.float)

        y = df[[target]].values
        self.y = torch.from_numpy(y).type(torch.float)
        print(X.shape) #in ra kích thước X
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, i):
        return self.X[i], self.y[i]
    