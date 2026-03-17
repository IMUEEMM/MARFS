# GCNET+自注意力256
import torch
from torch import nn
import torch.nn.functional as F
from complexcnn import ComplexConv, ComplexConv_trans
# from torchsummary import summary
import math


class GCNetAttention1D(nn.Module):  # 适配1D数据 (B, C, L)。通过聚合全局时域上下文计算通道权重。
    def __init__(self, in_channels, reduction_ratio=16):
        super(GCNetAttention1D, self).__init__()
        self.spatial_context_conv = nn.Conv1d(in_channels, 1, kernel_size=1)
        self.spatial_softmax = nn.Softmax(dim=2)
        # 通道上下文聚合：使用空间映射聚合原始特征
        self.channel_weight_transform = nn.Sequential(
            nn.Conv1d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),  # 1x1 Conv1d
            nn.BatchNorm1d(in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False),  # 1x1 Conv1d
            nn.Sigmoid()
        )

    def forward(self, x):  # x shape: (B, C, L)
        b, c, l = x.size()
        spatial_attention_map = self.spatial_context_conv(x)  # 应用1x1 Conv1d on channels -> (B, 1, L)
        spatial_attention_map = self.spatial_softmax(spatial_attention_map)  # (B, 1, L)
        spatial_attention_map_matmul = spatial_attention_map.permute(0, 2, 1)  # 调整维度 -> (B, L, 1)

        global_context = torch.bmm(x, spatial_attention_map_matmul)
        channel_weight = self.channel_weight_transform(global_context)  # Input (B, C, 1), output (B, C, 1)
        # channel_weight (B, C, 1) to (B, C, L)
        output = x * channel_weight
        return output


class Encoder(nn.Module):  # 编码器
    def __init__(self):
        super(Encoder, self).__init__()
        self.conv1 = ComplexConv(in_channels=1, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm1 = nn.BatchNorm1d(num_features=128)
        self.conv2 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm2 = nn.BatchNorm1d(num_features=128)
        self.conv3 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm3 = nn.BatchNorm1d(num_features=128)
        self.conv4 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm4 = nn.BatchNorm1d(num_features=128)
        self.conv5 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm5 = nn.BatchNorm1d(num_features=128)
        self.conv6 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm6 = nn.BatchNorm1d(num_features=128)
        self.conv7 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm7 = nn.BatchNorm1d(num_features=128)
        self.conv8 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm8 = nn.BatchNorm1d(num_features=128)
        self.conv9 = ComplexConv(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm9 = nn.BatchNorm1d(num_features=128)

        encoder_embedding_dim = 128
        nhead = 2  # 关注头的数量（必须是 encoder_embedding_dim 的除数）
        dim_feedforward = 256  # 前馈网络模型的维度
        num_encoder_layers = 1  # Or 2, start with a small number
        dropout_transformer = 0.1

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=encoder_embedding_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout_transformer,
            activation='relu',  # or 'gelu'
            batch_first=True  # IMPORTANT: Input will be (B, L, C)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=transformer_encoder_layer,
            num_layers=num_encoder_layers
        )

        self.flatten = nn.Flatten()
        self.linear1 = nn.LazyLinear(1024)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.batchnorm1(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.batchnorm2(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.batchnorm3(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.batchnorm4(x)

        x = self.conv5(x)
        x = F.relu(x)
        x = self.batchnorm5(x)

        x = self.conv6(x)
        x = F.relu(x)
        x = self.batchnorm6(x)

        x = self.conv7(x)
        x = F.relu(x)
        x = self.batchnorm7(x)

        x = self.conv8(x)
        x = F.relu(x)
        x = self.batchnorm8(x)

        x = self.conv9(x)
        x = F.relu(x)
        x = self.batchnorm9(x)

        x = x.permute(0, 2, 1)  # New shape: (B, 7, 128)
        x = self.transformer_encoder(x)  # 引入自注意力

        x = self.flatten(x)
        x = self.linear1(x)
        embedding = F.relu(x)
        # print(f"Embedding shape: {embedding.shape}")
        return embedding


# encoder = Encoder()
# summary(encoder,(2,6000))


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.linear1 = nn.LazyLinear(896)  # 把1024维映射为896维度
        self.batchnorm1 = nn.BatchNorm1d(num_features=128)

        self.gcnet_1d = GCNetAttention1D(in_channels=128, reduction_ratio=24)

        self.conv1 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm2 = nn.BatchNorm1d(num_features=128)

        self.conv2 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=5, stride=2)
        self.batchnorm3 = nn.BatchNorm1d(num_features=128)

        self.conv3 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=5, stride=2)
        self.batchnorm4 = nn.BatchNorm1d(num_features=128)

        self.conv4 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm5 = nn.BatchNorm1d(num_features=128)

        self.conv5 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm6 = nn.BatchNorm1d(num_features=128)

        self.conv6 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm7 = nn.BatchNorm1d(num_features=128)

        self.conv7 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=4, stride=2)
        self.batchnorm8 = nn.BatchNorm1d(num_features=128)

        self.conv8 = ComplexConv_trans(in_channels=64, out_channels=64, kernel_size=5, stride=2)
        self.batchnorm9 = nn.BatchNorm1d(num_features=128)

        self.conv9 = ComplexConv_trans(in_channels=64, out_channels=1, kernel_size=4, stride=2)

    def forward(self, x):
        x = self.linear1(x)  # torch.Size([10, 896])
        x = x.view(-1, 128, 7)
        x = self.batchnorm1(x)

        x = self.gcnet_1d(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = self.batchnorm2(x)  # torch.Size([10, 128, 16])

        x = self.conv2(x)
        x = F.relu(x)
        x = self.batchnorm3(x)  # torch.Size([10, 128, 35])

        x = self.conv3(x)
        x = F.relu(x)
        x = self.batchnorm4(x)  # torch.Size([10, 128, 73])

        x = self.conv4(x)
        x = F.relu(x)
        x = self.batchnorm5(x)

        x = self.conv5(x)
        x = F.relu(x)
        x = self.batchnorm6(x)

        x = self.conv6(x)
        x = F.relu(x)
        x = self.batchnorm7(x)

        x = self.conv7(x)
        x = F.relu(x)
        x = self.batchnorm8(x)  # torch.Size([10, 128, 1198])

        x = self.conv8(x)
        x = F.relu(x)
        x = self.batchnorm9(x)  # torch.Size([10, 128, 2399])

        x = self.conv9(x)
        x = torch.sigmoid(x)  # torch.Size([10, 128, 4800])
        # print(f"Output shape: {x.shape}")
        return x


# decoder = Decoder()
# summary(decoder,(1024,))


class Classifier(nn.Module):
    def __init__(self):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(1024, 10)

    def forward(self, x):
        x = self.linear(x)
        return x


if __name__ == "__main__":
    coder = Encoder()
    decoder = Decoder()
    classifier = Classifier()

    input = torch.randn((10, 2, 4800))  # 将输入的 1024 维向量映射到 10 维输出。

    features = coder(input)
    re_input = decoder(features)
    output = F.log_softmax(classifier(features), dim=1)

    print(features.shape)
    print(re_input.shape)
    print(output.shape)