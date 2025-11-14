import torch
import torch.nn as nn
import random
from models.layers import *
import torch.nn.functional as F
from torch.autograd import Function


__all__ = ['birealnet19', 'birealnet18', 'birealnet34','HardBinaryConv']


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    # which can be switched to HardBinaryConv and apply padding=0 to reduce MAC
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)   
    
class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1, bias=False):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.number_of_weights,1)) * 0.001, requires_grad=True)

    def forward(self, x):
        real_weights = self.weight.view(self.shape)
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights),dim=3,keepdim=True),dim=2,keepdim=True),dim=1,keepdim=True)
        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y

    
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=None, step=2):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = tdBatchNorm
        
        self.lif1 = LIFSpike(channel=inplanes)
        self.conv1 = HardBinaryConv(inplanes, planes, stride=stride)
        self.bn1 = norm_layer(planes)
        self.conv1_s = tdLayer(self.conv1, self.bn1)

        self.downsample = downsample
        self.stride = stride
        
        self.dup_w = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        residual = x
        out = self.lif1(x)
        out = self.conv1_s(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        
        out1 = torch.mean(out, dim=[2, 3, 4])
        out1 = self.dup_w(out1[:,:,None])
        out1 = self.sigmoid(out1)
        y = out * out1[:, :, None, None]
        return out
    
class BiRealNet_CIFAR(nn.Module):
    def __init__(self, block, layers, num_classes=10, input_c=3, norm_layer=None, step=2,num_b=2):
        super(BiRealNet_CIFAR, self).__init__()
        self.T = step
        self.num_b = num_b
        if norm_layer is None:
            norm_layer = tdBatchNorm
        self._norm_layer = norm_layer

        inplanes = 128
        self.inplanes = 128
        self.conv1 = nn.Conv2d(input_c, self.inplanes, 3, stride=1, padding=1, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.conv1_s = tdLayer(self.conv1, self.bn1)

        self.layer1 = self._make_layer(block, inplanes, layers[0],step=self.T)
        self.layer2 = self._make_layer(block, inplanes*2, layers[1], stride=2,step=self.T)
        self.layer3 = self._make_layer(block, inplanes*4, layers[2], stride=2,step=self.T)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))

        self.fc = ClassifyLinear(nn.Linear(inplanes * 4 * block.expansion, num_classes))
    
    def _make_layer(self, block, planes, blocks, stride=1,step=2):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = SeqToANNContainer(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                conv1x1(self.inplanes, planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample,step=step))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes,step=step))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):
        x += torch.normal(torch.ones_like(x)*0.1,  0.1)
        x = self.conv1_s(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 2)
        x = self.fc(x)
        return x

    def forward(self, x):
        x = add_dimention(x, self.T)
        return self._forward_impl(x)

class BiRealNet(nn.Module):

    def __init__(self, block, layers, num_classes=1000,step=2,zero_init_residual=False, norm_layer=None, input_c=3):
        super(BiRealNet, self).__init__()
        self.inplanes = 64
        self.T = step
        if norm_layer is None:
            norm_layer = tdBatchNorm
        self._norm_layer = norm_layer
        self.conv1 = nn.Conv2d(input_c, 64, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.conv1_s = tdLayer(self.conv1, self.bn1)
        

        self.maxpool = SeqToANNContainer(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = ClassifyLinear(nn.Linear(512 * block.expansion, num_classes))

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = SeqToANNContainer(
                nn.AvgPool2d(kernel_size=2, stride=stride),
                conv1x1(self.inplanes, planes * block.expansion),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):
        x = self.conv1_s(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        
        x = self.avgpool(x)
        
        x = torch.flatten(x, 2)
        x = self.fc(x)

        return x
    
    def forward(self, x):
        x = add_dimention(x, self.T)
        return self._forward_impl(x)

def birealnet19(**kwargs):
    """Constructs a BiRealNet-CIFAR SNN model. """
    model = BiRealNet_CIFAR(BasicBlock, [6, 6, 4], **kwargs)
    return model

def birealnet18(pretrained=False, **kwargs):
    """Constructs a BiRealNet-18 SNN model. """
    model = BiRealNet(BasicBlock, [4, 4, 4, 4], **kwargs)
    return model

def birealnet34(pretrained=False, **kwargs):
    """Constructs a BiRealNet-34 SNN model. """
    model = BiRealNet(BasicBlock, [6, 8, 12, 6], **kwargs)
    return model
