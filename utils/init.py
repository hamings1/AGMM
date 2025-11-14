import os

import numpy as np

import torch
import torch.nn as nn
import sys
sys.path.append("..") 

from torch.utils.data import DataLoader
from torch.autograd import Variable
from models.resnet_models_bsnn import HardBinaryConv


def split_weights(net):
    """split network weights into to categlories,
    one are weights in conv layer and linear layer,
    others are other learnable paramters(conv bias,
    bn weights, bn bias, linear bias)

    Args:
        net: network architecture

    Returns:
        a dictionary of params splite into to categlories
    """

    decay = []
    no_decay = []

    for m in net.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear) or isinstance(m, nn.Conv3d) or isinstance(m, nn.Conv1d):
            decay.append(m.weight)
            #print("hello")
            #print(m)
            
            if m.bias is not None:
                no_decay.append(m.bias)
        
        elif isinstance(m, HardBinaryConv):
            decay.append(m.weight)

        else:
            if hasattr(m, 'weight'):
                no_decay.append(m.weight)
            if hasattr(m, 'bias'):
                no_decay.append(m.bias)
            # if hasattr(m, 'alpha'):
            if hasattr(m, 'shift'):
                no_decay.append(m.shift)
            if hasattr(m, 'reset'):
                no_decay.append(m.reset)
                # quant alpha
                # no_decay.append(m.alpha)
            if hasattr(m, 'min_val'):
                no_decay.append(m.min_val)   
            if hasattr(m, 'max_val'):
                no_decay.append(m.max_val)
            if hasattr(m, 'alpha'):
                no_decay.append(m.max_val)
            if hasattr(m, 'beta'):
                no_decay.append(m.max_val)
            
            #print("buhello")
            #print(m)

    assert len(list(net.parameters())) == len(decay) + len(no_decay)

    return [dict(params=decay), dict(params=no_decay, weight_decay=0)]