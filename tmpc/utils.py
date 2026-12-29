"""The torch device shared by every model: the GPU if there is one (hide it with CUDA_VISIBLE_DEVICES="")."""
import torch

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
