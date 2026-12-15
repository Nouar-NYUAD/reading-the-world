"""Architecture-matched ResNet-18 state readers, scratch or ImageNet initialized.

All backbone weights and an identical two-layer regression head are trained in
both conditions. Each constituent frame is resized in full to 224x224. For the
three-frame games, a shared ResNet encodes each frame and their pooled features
are concatenated in temporal order. The head therefore receives 512*nf values.
Within a paired learning-rate trial only backbone initialization differs. Input
layout, normalization, head initialization and validation procedures are shared;
the validation-selected learning rate may differ between initializations.
"""
import json
import os
from pathlib import Path

import numpy as np


class ResNetReader:
    def __init__(self, dev, n_out, nf=1, size=224, train=True, initialization=None):
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch,self.dev,self.nf,self.size=torch,dev,int(nf),int(size)
        self.initialization=initialization or os.environ.get('RESNET_INIT','imagenet')
        if self.initialization not in ['scratch','imagenet']:
            raise ValueError(self.initialization)
        weights=ResNet18_Weights.IMAGENET1K_V1 if train and self.initialization=='imagenet' else None
        # Isolate backbone initialization from the regression head's RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.model=resnet18(weights=weights,progress=False)
        self.model.fc=nn.Identity();self.model=self.model.to(dev)
        self.head=nn.Sequential(nn.Linear(512*self.nf,256),nn.SiLU(),nn.Linear(256,n_out)).to(dev).float()
        self.mean=torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1)
        self.dt=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        self.weights_url=ResNet18_Weights.IMAGENET1K_V1.url if weights is not None else None

    def forward(self, frames):
        T=self.torch
        x=T.as_tensor(np.asarray(frames),device=self.dev).permute(0,3,1,2).float()/255.
        b,channels,h,width=x.shape
        if width%self.nf:
            raise ValueError('Frame panel width is not divisible by frame count')
        x=x.reshape(b,channels,h,self.nf,width//self.nf).permute(0,3,1,2,4).reshape(b*self.nf,3,h,width//self.nf)
        x=T.nn.functional.interpolate(x,size=(self.size,self.size),mode='bilinear',align_corners=False,antialias=True)
        x=(x.clamp(0,1)-self.mean)/self.std
        with T.autocast('cuda',dtype=self.dt,enabled=str(self.dev).startswith('cuda')):
            features=self.model(x)
        return self.head(features.float().reshape(b,512*self.nf))

    def params(self, lr, lr_head):
        return [{'params':self.model.parameters(),'lr':lr},{'params':self.head.parameters(),'lr':lr_head}]

    def train_mode(self, on):
        self.model.train(on);self.head.train(on)

    def save(self, directory):
        p=Path(directory);p.mkdir(parents=True,exist_ok=True)
        self.torch.save({'backbone':self.model.state_dict(),'head':self.head.state_dict()},p/'resnet.pt')
        (p/'resnet.json').write_text(json.dumps({'architecture':'resnet18','nf':self.nf,'size_per_frame':self.size,
            'initialization':self.initialization,'pretrained_weights_url':self.weights_url,
            'all_backbone_weights_trainable':True,'normalization':'ImageNet mean/std in both conditions'},indent=2)+'\n')

    def load(self, directory):
        record=self.torch.load(Path(directory)/'resnet.pt',map_location=self.dev,weights_only=True)
        self.model.load_state_dict(record['backbone']);self.head.load_state_dict(record['head'])
        self.train_mode(False)
