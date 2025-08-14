import pandas as pd
import torch
import numpy as np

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
    