import torch.nn as nn
import torch.nn.functional as F


def upsample(x, scale_factor=2, mode='bilinear'):
    if mode == 'nearest':
        return F.interpolate(x, scale_factor=scale_factor, mode=mode)
    else:
        return F.interpolate(x, scale_factor=scale_factor, mode=mode, align_corners=False)



class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False, bn=False,
                 relu=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        y = self.conv(x)
        if self.bn is not None:
            y = self.bn(y)
        if self.relu is not None:
            y = self.relu(y)
        return y




class VGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(VGGBlock, self).__init__()
        self.conv1 = ConvBlock(in_channels,out_channels,bn=True)
        self.conv2 = ConvBlock(out_channels,out_channels,bn=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class VGGDecoder_low(nn.Module):
    def __init__(self):
        super(VGGDecoder_low, self).__init__()


        self.layer0 = VGGBlock(256, 512)
        self.layer1 = VGGBlock(512, 256)
        self.layer2 = VGGBlock(256, 128)
        self.layer3 = VGGBlock(128, 64)



        self.conv_end = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()


    def forward(self, x):  
        x = self.layer0(x)

        x = upsample(x)
        x = self.layer1(x)
        x = upsample(x)
        x = self.layer2(x)
        x = upsample(x)
        x = self.layer3(x)
        x = upsample(x)
        x = self.conv_end(x)
        out = self.sigmoid(x)

        return out


def vgg_decoder():
    """
    Constructs a VGG decoder model.
    """
    model = VGGDecoder_low()
    return model