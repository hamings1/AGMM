import random
from models.layers import *
from timm.models.registry import register_model


# ------------------- #
#   ResNet Example    #
# ------------------- #
class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1, bias=False):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.number_of_weights,1)) * 0.001, requires_grad=True)
        self.gama = 1

    def forward(self, x):
        real_weights = self.weight.view(self.shape)
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights),dim=3,keepdim=True),dim=2,keepdim=True),dim=1,keepdim=True)
        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return HardBinaryConv(in_planes, out_planes, kernel_size=3, stride=stride, padding=1)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=None, step=2,num_b=2):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = tdBatchNorm

        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.conv1_s = tdLayer(self.conv1, self.bn1)
        self.lif1 = LIFSpike(channel=planes)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.conv2_s = tdLayer(self.conv2, self.bn2)
        self.lif2 = LIFSpike(channel=planes)

        self.downsample = downsample
        self.stride = stride
        
        self.dup_w = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):


        identity = x

        out = self.conv1_s(x)
        out = self.lif1(out)
        
        out = self.conv2_s(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out1 = torch.mean(out, dim=[2, 3, 4])
        out1 = self.dup_w(out1[:,:,None])
        out1 = self.sigmoid(out1)
        y = out * out1[:, :, None, None]

        return y

class ResNet_CIFAR(nn.Module):
    def __init__(self, block, layers, num_classes=10, input_c=3, norm_layer=None, step=2,num_b=2):
        super(ResNet_CIFAR, self).__init__()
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
        self.lif1 = LIFSpike(channel=self.inplanes)

        self.layer1 = self._make_layer(block, inplanes, layers[0])
        self.layer2 = self._make_layer(block, inplanes*2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, inplanes*4, layers[2], stride=2)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))

        self.fc = ClassifyLinear(nn.Linear(inplanes * 4 * block.expansion, num_classes))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                n = m.weight.size(1)
                m.weight.data.normal_(0, 1.0 / float(n))
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = tdLayer(
                HardBinaryConv(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer, self.T,num_b=self.num_b))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer, step=self.T,num_b=self.num_b))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):


        x = self.conv1_s(x)
        x = self.lif1(x)
        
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


class ResNet_DVSCIFAR(nn.Module):
    def __init__(self, block, layers, num_classes=10, input_c=2, norm_layer=None, step=2,num_b=2):
        super(ResNet_DVSCIFAR, self).__init__()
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
        self.lif1 = LIFSpike()

        self.layer1 = self._make_layer(block, inplanes, layers[0])
        self.layer2 = self._make_layer(block, inplanes*2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, inplanes*4, layers[2], stride=2)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))

        self.fc = ClassifyLinear(nn.Linear(inplanes * 4 * block.expansion, num_classes))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                n = m.weight.size(1)
                m.weight.data.normal_(0, 1.0 / float(n))
                m.bias.data.zero_()


    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = tdLayer(
                HardBinaryConv(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer, self.T,num_b=self.num_b))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer, step=self.T,num_b=self.num_b))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):

        x = x.float().cuda()
        x = self.conv1_s(x)
        x = self.lif1(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 2)
        x = self.fc(x)
        return x

    def forward(self, x):
        return self._forward_impl(x)
    



class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10, input_c=3, norm_layer=None, step=2,num_b=2,pretrained_cfg=None):
        super(ResNet, self).__init__()
        self.T = step
        self.num_b = num_b
        if norm_layer is None:
            norm_layer = tdBatchNorm
        self._norm_layer = norm_layer

        inplanes = 64
        self.inplanes = 64
        self.conv1 = nn.Conv2d(input_c, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.conv1_s = tdLayer(self.conv1, self.bn1)
        self.lif1 = LIFSpike()
        self.maxpool = SeqToANNContainer(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        self.layer1 = self._make_layer(block, inplanes, layers[0])
        self.layer2 = self._make_layer(block, inplanes*2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, inplanes*4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, inplanes*8, layers[3], stride=2)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))

        self.fc = ClassifyLinear(nn.Linear(inplanes * 8 * block.expansion, num_classes))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                n = m.weight.size(1)
                m.weight.data.normal_(0, 1.0 / float(n))
                m.bias.data.zero_()


    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = tdLayer(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer, self.T,num_b=self.num_b))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer, step=self.T,num_b=self.num_b))

        return nn.Sequential(*layers)

    def _forward_impl(self, x):


        x = self.conv1_s(x)
        x = self.lif1(x)
        

        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 2)
        x = self.fc(x)
        x = x.mean(1)
        return x

    def forward(self, x):
        x = add_dimention(x, self.T)
        return self._forward_impl(x)

def resnet19(**kwargs):
    # for CIFAR
    model = ResNet_CIFAR(BasicBlock, [3, 3, 2], **kwargs)
    return model

def resnet19DVS(**kwargs):
    # for CIFAR
    model = ResNet_DVSCIFAR(BasicBlock, [3, 3, 2], **kwargs)
    return model

@register_model
def resnet18(pretrained=False, **kwargs):
    # for ImageNet
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    return model

if __name__ == '__main__':
    model = resnet19(num_classes=10)
    model.T = 3
    x = torch.rand(2,3,32,32)
    y = model(x)
    print(y.shape)