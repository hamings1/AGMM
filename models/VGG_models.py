import random
from models.layers import *

class HardBinaryConv(nn.Module):
    def __init__(self, in_chn, out_chn, kernel_size=3, stride=1, padding=1,bias=False):
        super(HardBinaryConv, self).__init__()
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_chn * out_chn * kernel_size * kernel_size
        self.shape = (out_chn, in_chn, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)
        self.gama = 1

    def forward(self, x):
        real_weights = self.weight
        # real_weights = real_weights - real_weights.view(real_weights.size(0), -1).mean(-1).view(real_weights.size(0), 1, 1, 1)
        # real_weights = real_weights / real_weights.view(real_weights.size(0), -1).std(-1).view(real_weights.size(0), 1, 1, 1)
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights),dim=3,keepdim=True),dim=2,keepdim=True),dim=1,keepdim=True)
        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights
        # binary_weights = BinarySurrogate().apply(real_weights, self.gama) * scaling_factor
        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y
                
class VGG11_BSNN(nn.Module):

    def __init__(self, num_classes=10,step=2,num_b=2,input_c=2):
        super(VGG11_BSNN, self).__init__()
        self.T = step
        self.num_b = num_b
        self.conv0 = nn.Conv2d(input_c, 64, kernel_size=3, padding=1, bias=False)
        self.bn0 = tdBatchNorm(64)
        self.conv0_s = tdLayer(self.conv0,self.bn0)
        self.lif0 = LIFSpike()

        self.conv1 = HardBinaryConv(64, 128, kernel_size=3, padding=1, bias=False)
        self.bn1 = tdBatchNorm(128)
        # self.nonlinear = nn.ReLU(inplace=True)
        self.conv1_s = tdLayer(self.conv1, self.bn1)
        self.lif1 = LIFSpike()

        self.dup_w1 = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)
        self.sigmoid = nn.Sigmoid()

        self.pooling = SeqToANNContainer(nn.MaxPool2d(kernel_size=2,stride=2)) 
        
        self.conv2 = HardBinaryConv(128, 256, kernel_size=3, padding=1, bias=False)
        self.bn2 = tdBatchNorm(256)
        self.conv2_s = tdLayer(self.conv2, self.bn2)
        self.lif2 = LIFSpike()

        self.conv3 = HardBinaryConv(256, 256, kernel_size=3, padding=1, bias=False)
        self.bn3 = tdBatchNorm(256)
        self.conv3_s = tdLayer(self.conv3, self.bn3)
        self.lif3 = LIFSpike()

        self.dup_w3 = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)

        self.conv4 = HardBinaryConv(256, 512, kernel_size=3, padding=1, bias=False)
        self.bn4 = tdBatchNorm(512)
        self.conv4_s = tdLayer(self.conv4, self.bn4)
        self.lif4 = LIFSpike()

        self.conv5 = HardBinaryConv(512, 512, kernel_size=3, padding=1, bias=False)
        self.bn5 = tdBatchNorm(512)
        self.conv5_s = tdLayer(self.conv5, self.bn5)
        self.lif5 = LIFSpike()

        self.dup_w5 = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)

        self.conv6 = HardBinaryConv(512, 512, kernel_size=3, padding=1, bias=False)
        self.bn6 = tdBatchNorm(512)
        self.conv6_s = tdLayer(self.conv6, self.bn6)
        self.lif6 = LIFSpike()

        self.conv7 = HardBinaryConv(512, 512, kernel_size=3, padding=1, bias=False)
        self.dup_w7 = nn.Conv1d(step,step,kernel_size=1,stride=1,padding=0,groups=step)

        self.bn7 = tdBatchNorm(512)
        self.conv7_s = tdLayer(self.conv7, self.bn7)
        self.lif7 = LIFSpike()

        # W = int(48/2/2/2/2)
        self.avgpool = SeqToANNContainer(nn.AdaptiveAvgPool2d((1, 1)))

        self.fc = ClassifyLinear(nn.Linear(512, num_classes))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                n = m.weight.size(1)
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


    def forward(self, x):
        if len(x.shape) == 4:
            x = add_dimention(x, self.T)
        x = self.conv0_s(x)
        x = self.lif0(x)
        
        x = self.conv1_s(x)

        # out = torch.mean(x, dim=[2, 3, 4])
        # out = self.dup_w1(out[:,:,None])
        # out = self.sigmoid(out)
        # x = x * out[:, :, None , None]

        x = self.lif1(x)
        
        x = self.pooling(x)

        x = self.conv2_s(x)
        x = self.lif2(x)
        

        x = self.conv3_s(x)

        # out = torch.mean(x, dim=[2, 3, 4])
        # out = self.dup_w3(out[:,:,None])
        # out = self.sigmoid(out)
        # x = x * out[:, :, None , None]

        x = self.lif3(x)
        

        x = self.pooling(x)

        x = self.conv4_s(x)
        x = self.lif4(x)
        

        x = self.conv5_s(x)
        # out = torch.mean(x, dim=[2, 3, 4])
        # out = self.dup_w5(out[:,:,None])
        # out = self.sigmoid(out)
        # x = x * out[:, :, None , None]
        x = self.lif5(x)
        

        x = self.pooling(x)
        x = self.conv6_s(x)
        x = self.lif6(x)
        

        x = self.conv7_s(x)
        # out = torch.mean(x, dim=[2, 3, 4])
        # out = self.dup_w7(out[:,:,None])
        # out = self.sigmoid(out)
        # x = x * out[:, :, None , None]
        x = self.pooling(x)
        x = self.lif7(x)
        

        x = self.avgpool(x)
        
        x = torch.flatten(x, 2)
        x = self.fc(x)
        return x
    

if __name__ == '__main__':
    model = VGG11_BSNN()
    