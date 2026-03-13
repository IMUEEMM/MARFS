# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import numpy as np


class ComplexConv(nn.Module):  # 复卷积神经网络，分离实部和虚部的信号，分别使用卷积层处理、再组合成新的复数信号
    # dilation定义卷积核的扩展系数，用于控制间隔采样；控制卷积运算的分组数量，groups=1 表示普通卷积。bias偏置项，默认True
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ComplexConv, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.padding = padding

        # Model components,conv_re代表实部，conv_im代表虚部
        self.conv_re = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)
        self.conv_im = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):  # shape of x : [batch,channel,axis1]
        # 输入X的通道分为2部分，前一半通道实部，后一半通道虚部
        x_real = x[:, 0:x.shape[1] // 2, :]
        x_img = x[:, x.shape[1] // 2: x.shape[1], :]
        real = self.conv_re(x_real) - self.conv_im(x_img)  # 实部-虚部，相减模拟实部卷积
        imaginary = self.conv_re(x_img) + self.conv_im(x_real)   # 虚部+实部，相加模拟虚部卷积
        output = torch.cat((real, imaginary), dim=1)  # 实部和虚部沿通道维度拼接在一起，形成输出的复数信号(实部+虚部)
        return output


class ComplexConv_trans(nn.Module):  # 用于处理复数反卷积操作。
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True):
        super(ComplexConv_trans, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.padding = padding

        ## Model components
        self.conv_re = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)
        self.conv_im = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                 dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):  # shpae of x : [batch,channel,axis1]
        x_real = x[:, 0:x.shape[1]//2, :]
        x_img = x[:, x.shape[1] // 2: x.shape[1], :]
        real = self.conv_re(x_real) - self.conv_im(x_img)
        imaginary = self.conv_re(x_img) + self.conv_im(x_real)
        output = torch.cat((real, imaginary), dim=1)
        return output