import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from einops import rearrange
from math import sqrt

from trainers.vgg_decoder_low import VGGDecoder_low
from trainers.vgg_decoder_high import VGGDecoder_high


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


def upsample(x, scale_factor=2, mode='bilinear'):
    if mode == 'nearest':
        return F.interpolate(x, scale_factor=scale_factor, mode=mode)
    else:
        return F.interpolate(x, scale_factor=scale_factor, mode=mode, align_corners=False)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # B C 1 1
        self.conv0 = nn.Conv2d(2, 1, kernel_size=1,  padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg=self.global_avg_pool(x)
        max=torch.amax(x, dim=(2, 3), keepdim=True)     # B C 1 1   
        final=torch.cat([max,avg],dim=2)  #B C 2 1
        fusion = final.permute(0, 2, 1, 3)  # (B, 2, C, 1)
        fusion=self.conv0(fusion)       # (B, 1, C, 1)
        fusion = fusion.permute(0, 2, 1, 3)  # (B, C, 1, 1)
        return self.sigmoid(fusion)




class High_Attention(nn.Module):
    def __init__(self, C=256):
        super(High_Attention, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.conv1 = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # B × 1 × H × W
        avg_out = torch.mean(x, dim=1, keepdim=True)  # B × 1 × H × W
        attn = torch.cat([max_out, avg_out], dim=1)  # B × 2 × H × W
        attn = self.conv1(attn)  # B × 1 × H × W
        attn = self.sigmoid(attn)

        return attn


class DGModel_base(nn.Module):
    def __init__(self, pretrained=True, den_dropout=0.3, cls_dropout=0.3, cls_thrs=0.5):
        super().__init__()

        self.cls_thrs = cls_thrs

        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT if pretrained else None)
        self.enc1 = nn.Sequential(*list(vgg.features.children())[:23])
        self.enc2 = nn.Sequential(*list(vgg.features.children())[23:33])
        self.enc3 = nn.Sequential(*list(vgg.features.children())[33:43])

        self.dec3 = nn.Sequential(
            ConvBlock(512, 1024, bn=True),
            ConvBlock(1024, 512, bn=True)
        )

        self.dec2 = nn.Sequential(
            ConvBlock(1024, 512, bn=True),
            ConvBlock(512, 256, bn=True)
        )

        self.dec1 = nn.Sequential(
            ConvBlock(512, 256, bn=True),
            ConvBlock(256, 128, bn=True)
        )

        self.dec_cls = nn.Sequential(
            ConvBlock(512, 256, kernel_size=1, padding=0, bn=True),
        )

        self.den_dec = nn.Sequential(
            ConvBlock(512 + 256 + 128, 256, kernel_size=1, padding=0, bn=True),
        )

        self.spa_attention = SpatialAttention(3)

        self.h_attention = High_Attention(256)

        self.decoder_H = VGGDecoder_high()

        self.distangler_H = nn.Sequential(
            ConvBlock(256, 256, bn=True),
        )

        self.decoder_L = VGGDecoder_low()

        self.distangler_L = nn.Sequential(
            ConvBlock(256, 256, bn=True),
        )
        self.den_head = nn.Sequential(
            ConvBlock(256, 1, kernel_size=1, padding=0)
        )


        self.cls_head = nn.Sequential(
            ConvBlock(256, 1, kernel_size=1, padding=0, relu=False),
            nn.Sigmoid()
        )

    def LH_loss(self, low1, low2):
        y_in1 = F.softmax(low1, dim=1)
        y_in2 = F.softmax(low2, dim=1)

        acl = F.mse_loss(y_in1, y_in2)

        return acl

    def high_loss(self, high1, high2):


        y_in1 = F.softmax(high1, dim=1)
        y_in2 = F.softmax(high2, dim=1)


        acl = F.mse_loss(y_in1, y_in2)

        return acl

    def att_loss(self, high1, high2):

        acl = F.mse_loss(high1, high2)

        return acl


    def transform_cls_map_gt(self, c_gt):
        return upsample(c_gt, scale_factor=4, mode='nearest')

    def transform_cls_map_pred(self, c):
        c_new = c.clone().detach()
        c_new[c < self.cls_thrs] = 0
        c_new[c >= self.cls_thrs] = 1
        c_resized = upsample(c_new, scale_factor=4, mode='nearest')

        return c_resized

    def transform_cls_map(self, c, c_gt=None):
        if c_gt is not None:
            return self.transform_cls_map_gt(c_gt)
        else:
            return self.transform_cls_map_pred(c)

    def low_high(self, y_cat, x3):
        y_den_H = self.distangler_H(y_cat)
        y_den_L = self.distangler_L(x3)


        re_den_L = self.decoder_L(y_den_L)
        re_den_H = self.decoder_H(y_den_H)


        return y_den_L, y_den_H, re_den_L, re_den_H

    def low_high1(self, y_cat, x3):
        y_den_H = self.distangler_H(y_cat)
        y_den_L = self.distangler_L(x3)


        return y_den_L, y_den_H

    def forward_fe(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        x = self.dec3(x3)
        y3 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x2], dim=1)

        x = self.dec2(x)
        y2 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x1], dim=1)

        x = self.dec1(x)
        y1 = x

        y2 = upsample(y2, scale_factor=2)
        y3 = upsample(y3, scale_factor=4)

        y_cat = torch.cat([y1, y2, y3], dim=1)
        x3 = self.dec_cls(x3)
        return y_cat, x3

    def forward(self, x, c_gt=None):

        y_cat, xc, = self.forward_fe(x)
        y_den = self.den_dec(y_cat)

        low, high = self.low_high1(y_den, xc)

        high_att = self.h_attention(high)
        low_att = self.l_attention(low)

        d1 = self.den_head(y_den * high_att)
        c = self.cls_head(xc * low_att)

        c_resized = self.transform_cls_map(c, c_gt)
        dc = upsample(d1 * c_resized, scale_factor=4)

        return dc, c


class DGModel_cls(DGModel_base):
    def __init__(self, pretrained=True, den_dropout=0.3, cls_dropout=0.3, cls_thrs=0.5, h_err=0.5, l_err=0.5):
        super().__init__(pretrained, den_dropout=0.3, cls_dropout=0.3, cls_thrs=0.5)

        self.h_err = h_err
        self.l_err = l_err
        self.den_dropout = den_dropout
        self.cls_dropout = cls_dropout

    def IN(self, x1, x2, err=0.5):
        y_in1 = F.instance_norm(x1, eps=1e-5)
        y_in2 = F.instance_norm(x2, eps=1e-5)

        e_y = torch.abs(y_in1 - y_in2)
        e_mask = (e_y < err).clone().detach()
        x_masked1 = x1 * e_mask
        x_masked2 = x2 * e_mask

        return x_masked1, x_masked2, e_mask



    def forward(self, x1, x2=None, c_gt=None):

        if c_gt is None:

            return super().forward(x1)

        y_cat1, x3_1 = self.forward_fe(x1)
        y_den1 = self.den_dec(y_cat1)

        y_cat2, x3_2 = self.forward_fe(x2)
        y_den2 = self.den_dec(y_cat2)
        
        y_den1, y_den2, _ = self.IN(y_den1, y_den2, self.h_err)
        
        low1, high1, re_low1, re_high1 = self.low_high(y_den1, x3_1)
        low2, high2, re_low2, re_high2 = self.low_high(y_den2, x3_2)


        low1, low2, _ = self.IN(low1, low2, self.l_err)
        

        low_att1 = self.l_attention(low1)
        low_att2 = self.l_attention(low2)

        high_att1 = self.h_attention(high1)
        high_att2 = self.h_attention(high2)


        low_loss = self.high_loss(low_att1, low_att2)
        high_loss = self.high_loss(high_att1, high_att2)
        loss = high_loss + low_loss

        y_den1_drop = y_den1 * high_att1
        y_den2_drop = y_den2 * high_att2

        c_den1_drop = x3_1 * low_att1
        c_den2_drop = x3_2 * low_att2


        d1 = self.den_head(y_den1_drop)
        d2 = self.den_head(y_den2_drop)

        c1 = self.cls_head(c_den1_drop)
        c2 = self.cls_head(c_den2_drop)



        dh1 = self.den_head(high1)
        dh2 = self.den_head(high2)

        cl1 = self.cls_head(low1)
        cl2 = self.cls_head(low2)



        c_resized1 = self.transform_cls_map_pred(c1)
        c_resized2 = self.transform_cls_map_pred(c2)
        c_err = torch.abs(c_resized1 - c_resized2)

        c_resized_gt = self.transform_cls_map_gt(c_gt)
        c_resized = torch.clamp(c_resized_gt + c_err, 0, 1)

        dc1 = upsample(d1 * c_resized, scale_factor=4)
        dc2 = upsample(d2 * c_resized, scale_factor=4)

        dh1 = upsample(dh1 * c_resized, scale_factor=4)
        dh2 = upsample(dh2 * c_resized, scale_factor=4)

        return dc1, dc2, (c1, c2), (re_low1, re_low2), (re_high1, re_high2), loss, (dh1,dh2),(cl1,cl2)
