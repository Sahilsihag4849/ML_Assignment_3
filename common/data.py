import torch, numpy as np
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
from torch.utils.data import random_split
from config import DATA_DIR, SEED, DEVICE

def load_cifar10():
    ds_train=CIFAR10(DATA_DIR,train=True,download=True)
    ds_test=CIFAR10(DATA_DIR,train=False,download=True)
    xtr=torch.tensor(ds_train.data).permute(0,3,1,2).contiguous()
    ytr=torch.tensor(ds_train.targets,dtype=torch.long)
    xte=torch.tensor(ds_test.data).permute(0,3,1,2).contiguous()
    yte=torch.tensor(ds_test.targets,dtype=torch.long)
    # Stratified validation split, exactly 5,000 examples (500/class).
    g=torch.Generator().manual_seed(SEED)
    train_idx=[]; val_idx=[]
    for c in range(10):
        ids=torch.where(ytr==c)[0]
        ids=ids[torch.randperm(len(ids),generator=g)]
        val_idx.extend(ids[:500].tolist()); train_idx.extend(ids[500:].tolist())
    train_idx=torch.tensor(train_idx); val_idx=torch.tensor(val_idx)
    return {
      "train":(xtr[train_idx].to(DEVICE),ytr[train_idx].to(DEVICE)),
      "val":(xtr[val_idx].to(DEVICE),ytr[val_idx].to(DEVICE)),
      "test":(xte.to(DEVICE),yte.to(DEVICE))
    }

def to_float(x): return x.float()/255.0 if x.dtype==torch.uint8 else x.float()

class Normalizer:
    def __init__(self,x):
        x=to_float(x)
        self.mean=x.mean((0,2,3)).view(1,3,1,1)
        self.std=x.std((0,2,3)).view(1,3,1,1).clamp_min(1e-6)
    def __call__(self,x):
        x=to_float(x)
        return (x-self.mean.to(x.device))/(self.std.to(x.device))

def make_pixel_permutation(seed=SEED):
    g=torch.Generator().manual_seed(seed)
    return torch.randperm(32*32,generator=g)

def apply_pixel_permutation(x,perm):
    return x.reshape(len(x),3,-1)[:,:,perm.to(x.device)].reshape_as(x)

def block_shuffle(x, block, generator=None):
    # x: N,C,H,W; shuffle equal-sized spatial tiles independently per image
    n,c,h,w=x.shape
    if h%block or w%block: raise ValueError("Block size must divide image dimensions")
    tiles=x.unfold(2,block,block).unfold(3,block,block)
    tiles=tiles.contiguous().view(n,c,(h//block)*(w//block),block,block)
    outputs=[]
    for i in range(n):
        perm=torch.randperm(tiles.shape[2],generator=generator,device="cpu").to(x.device)
        flat=tiles[i,:,perm]
        grid=flat.view(c,h//block,w//block,block,block).permute(0,1,3,2,4)
        outputs.append(grid.reshape(c,h,w))
    return torch.stack(outputs)

def add_gaussian_noise(x,sigma,generator=None):
    if generator is not None and generator.device != x.device:
        generator = torch.Generator(device=x.device).manual_seed(generator.initial_seed())
    noise=torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=generator)*sigma
    return (x+noise).clamp(0,1)
