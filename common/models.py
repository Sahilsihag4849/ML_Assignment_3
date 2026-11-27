import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self,hidden=(512,512),dropout=0.0):
        super().__init__()
        layers=[]; d=3072
        for h in hidden:
            layers += [nn.Linear(d,h),nn.ReLU()]
            if dropout: layers += [nn.Dropout(dropout)]
            d=h
        layers += [nn.Linear(d,10)]
        self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x.flatten(1))

class SimpleCNN(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),
            nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(width,width*2,3,padding=1),nn.BatchNorm2d(width*2),nn.ReLU(),
            nn.Conv2d(width*2,width*2,3,padding=1),nn.BatchNorm2d(width*2),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(width*2,width*4,3,padding=1),nn.BatchNorm2d(width*4),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(width*4*4*4,512),nn.ReLU(),nn.Linear(512,10))
    def forward(self,x): return self.classifier(self.features(x))

def mlp_width_matching(target_params,n_hidden_layers=2):
    # Estimate width; refine using parameter count around the root.
    def count(h): return (3072*h+h)+(n_hidden_layers-1)*(h*h+h)+(h*10+10)
    lo,hi=1,10000
    while lo<hi:
        mid=(lo+hi)//2
        if count(mid)<target_params: lo=mid+1
        else: hi=mid
    return max(1,lo-1)

class ConvAutoencoder(nn.Module):
    def __init__(self,bottleneck=128):
        super().__init__()
        self.encoder_conv=nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.enc=nn.Linear(128*4*4,bottleneck)
        self.dec=nn.Linear(bottleneck,128*4*4)
        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(128,64,4,stride=2,padding=1),nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,stride=2,padding=1),nn.ReLU(),
            nn.ConvTranspose2d(32,3,4,stride=2,padding=1),nn.Sigmoid())
    def encode(self,x): return self.enc(self.encoder_conv(x).flatten(1))
    def forward(self,x): return self.decoder(self.dec(self.encode(x)).view(-1,128,4,4))

