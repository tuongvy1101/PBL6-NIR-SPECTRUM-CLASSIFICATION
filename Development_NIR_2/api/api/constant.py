import sys
import argparse

sys.argv = ['train_model.py', '--lr', '1e-4', '--batch_size', '64', '--num_epochs', '50']

parser = argparse.ArgumentParser(description='PyTorch NIR Classification')

parser.add_argument('--lr', default=1e-5, type=float, help='learning rate')
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
parser.add_argument('--batch_size', default=1024, type=int)
parser.add_argument('--data_folder', default='/content/drive/MyDrive/PBL6/data/', type=str)
parser.add_argument('--num_epochs', default=200, type=int)

parser.add_argument('--channel_out', default=32, type=int)
parser.add_argument('--num_layers', default=6, type=int)
parser.add_argument('--num_heads', default=8, type=int) # new
parser.add_argument('--type_mlp', default='Dual', type=str)
parser.add_argument('--num_classes', default=4, type=int)

args = parser.parse_args()

URL_CAM= "" # URL để lấy phổ từ user
PATH_WEIGHT= "E:\\study\\Nam4\\myPBL6\\epoch\\32_6_6_Dual_87.105_40_ckpt.pth"