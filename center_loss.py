import torch
import torch.nn as nn


# 定义了一个中心损失，目的是在学习特征的同时，最小化同类样本之间的特征距离。优化类别的分类准确性和特征的紧凑性。
class CenterLoss(nn.Module):
    """Center loss.

    Reference:
    Wen et al. A Discriminative Feature Learning Approach for Deep Face Recognition. ECCV 2016.

    Args:
        num_classes (int): number of classes.分类任务数
        feat_dim (int): feature dimension.特征维度
    """

    def __init__(self, num_classes, feat_dim, use_gpu=True):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.use_gpu = use_gpu

        '''
        torch.nn.Parameter可以将一个不可训练的类型Tensor转换成可以训练的类型parameter，并将这个parameter绑定到module里面

        '''

        if self.use_gpu:
            device = torch.device("cuda:0")
            self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim).to(device))
        else:
            self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))

    def forward(self, x, labels):  # 计算特征向量与中心向量之间的距离
        """
        Args:
            x: feature matrix with shape (batch_size, feat_dim).形状为(batch_size,特征维度)的矩阵
            labels: ground truth labels with shape (batch_size).形状为 （batch_size）的真实值标签
        """

        '''
        torch.pow(x,y)：实现张量和标量之间逐元素求指数操作
        .t()：转置
        distmat.addmm_(1, -2, x, self.centers.t())  --->  1*distmat+(-2) * x * centers.t()
        '''
        batch_size = x.size(0)
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                  torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat.addmm_(x, self.centers.t(), beta=1, alpha=-2)

        classes = torch.arange(self.num_classes).long()
        if self.use_gpu:
            device = torch.device("cuda:0")
            classes = classes.to(device)
        labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels.eq(classes.expand(batch_size, self.num_classes))

        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss