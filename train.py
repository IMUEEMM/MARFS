# 有注意力机制模型，没有验证损失,曲线,平移，缩放，噪声最优
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from AT import AT_X
from get_dataset_label import *
import argparse
# from model_complexcnn import *
# from model_complexcnn1 import *
from model_complexcnn_attention import *
from center_loss import CenterLoss
import os
import random
import numpy as np

sample_seed = 1
RANDOM_SEED = 1  # any random number


def add_gaussian_noise(tensor, std_dev=0.05, p=0.5):
    """
    以概率 p 为批次中的每个样本添加高斯噪声。
    参数:
        tensor (torch.Tensor): 输入张量，形状为 (batch, channels, length)。
        std_dev (float): 高斯噪声的标准差。
        p (float): 对样本应用噪声的概率。
    返回:
        torch.Tensor: 添加了噪声的张量。
    """
    if random.random() < p:
        noise = torch.randn_like(tensor) * std_dev
        return tensor + noise
    return tensor


def random_time_shift(tensor, max_shift_ratio=0.1, p=0.5):
    """
    以概率 p 沿着时间维度（长度）随机平移每个样本。
    参数:
        tensor (torch.Tensor): 输入张量，形状为 (batch, channels, length)。
        max_shift_ratio (float): 最大平移量，表示为总长度的比例。
        p (float): 对样本应用平移的概率。
    返回:
        torch.Tensor: 时间平移后的张量。
    """
    if random.random() < p:
        batch_size, channels, length = tensor.shape
        max_shift = int(length * max_shift_ratio)
        # 为批次中的每个样本生成一个随机平移量
        shifts = torch.randint(-max_shift, max_shift + 1, (batch_size,), device=tensor.device)

        augmented_tensor = torch.zeros_like(tensor)
        for i in range(batch_size):
            augmented_tensor[i] = torch.roll(tensor[i], shifts=int(shifts[i]), dims=1)

        return augmented_tensor
    return tensor


def random_amplitude_scale(tensor, scale_range=(0.9, 1.1), p=0.5):
    """
    以概率 p 对批次中的每个样本进行随机幅值缩放。
    参数:
        tensor (torch.Tensor): 输入张量，形状为 (batch, channels, length)。
        scale_range (tuple): 缩放因子的范围 (min_scale, max_scale)。
        p (float): 对样本应用缩放的概率。
    返回:
        torch.Tensor: 幅值缩放后的张量。
    """
    if random.random() < p:
        batch_size = tensor.shape[0]
        min_scale, max_scale = scale_range

        scale_factors = (max_scale - min_scale) * torch.rand(batch_size, device=tensor.device) + min_scale

        scale_factors = scale_factors.unsqueeze(-1).unsqueeze(-1)
        return tensor * scale_factors
    return tensor


# 定义 EMA 衰减系数
ALPHA_EMA = 0.05


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(RANDOM_SEED)

os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # GPU

parser = argparse.ArgumentParser(description='PyTorch Complex_test Training')
parser.add_argument('--lr_encoder', type=float, default=0.001, metavar='LR:0.1 SVHN:0.01',
                    help='learning rate')
parser.add_argument('--lr_decoder', type=float, default=0.001, metavar='LR:0.1 SVHN:0.01',
                    help='learning rate')
parser.add_argument('--lr_classifier', type=float, default=0.001, metavar='LR:0.1 SVHN:0.01',
                    help='learning rate')
args = parser.parse_args(args=[])


def train(encoder, decoder, classifier, loss_nll, loss_mse, loss_center, train_dataloader, optimizer_encoder,
          optimizer_decoder,
          optimizer_classifier, optimizer_center, epoch, device):
    encoder.train()
    decoder.train()
    classifier.train()
    global Mean_data
    # d = 0
    correct = 0
    nll_loss = 0
    mse_loss = 0
    center_loss = 0
    X_adv_gen = AT_X(encoder, classifier)
    lamda_center = 0.01  # 中心损失的权重系数

    # --- 数据增强参数
    noise_std_dev = 0.01
    noise_p = 0.5
    shift_max_ratio = 0.07
    shift_p = 0.3
    scale_range = (0.8, 1.2)
    scale_p = 0.5

    for data, target in train_dataloader:
        target = target.long()

        # --- 应用数据增强---
        data = random_time_shift(data, max_shift_ratio=shift_max_ratio, p=shift_p)
        data = random_amplitude_scale(data, scale_range=scale_range, p=scale_p)
        data = add_gaussian_noise(data, std_dev=noise_std_dev, p=noise_p)

        if torch.cuda.is_available():
            data = data.to(device)
            target = target.to(device)
            Mean_data = Mean_data.to(device)

        optimizer_encoder.zero_grad()
        optimizer_decoder.zero_grad()
        optimizer_classifier.zero_grad()
        optimizer_center.zero_grad()

        lamda_re = 0.85
        lamda_ce = 1.77

        data_adv = X_adv_gen(data, target)

        features = encoder(data)
        output = F.log_softmax(classifier(features), dim=1)
        features_adv = encoder(data_adv)
        output_adv = F.log_softmax(classifier(features_adv), dim=1)
        nll_loss_batch = lamda_ce * loss_nll(output, target) + lamda_ce * loss_nll(output_adv, target)

        re_input = decoder(features)
        # features_adv = encoder(data_adv) # 无需重新计算
        re_input_adv = decoder(features_adv)
        # 使用 Mean_data 作为重构目标
        mse_loss_batch = lamda_re * loss_mse(re_input, Mean_data[target, :, :]) + lamda_re * loss_mse(re_input_adv,
                                                                                                      Mean_data[target,
                                                                                                      :, :])

        sum_of_center_losses = loss_center(features, target) + loss_center(features_adv, target)
        center_loss_batch = lamda_center * sum_of_center_losses

        total_loss = nll_loss_batch + mse_loss_batch + center_loss_batch
        total_loss.backward()

        optimizer_encoder.step()
        optimizer_classifier.step()
        optimizer_decoder.step()
        optimizer_center.step()

        nll_loss += nll_loss_batch.item()
        mse_loss += mse_loss_batch.item()
        center_loss += center_loss_batch.item()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

        # --- Mean_data 更新 ---
        target_unique = torch.unique(target, dim=0)
        for c in target_unique:
            index_current_class_in_batch = (target == c).nonzero(as_tuple=True)[0]
            current_batch_data_mean = torch.mean(data[index_current_class_in_batch, :, :], dim=0).detach()
            Mean_data[c, :, :].mul_(1 - ALPHA_EMA).add_(current_batch_data_mean, alpha=ALPHA_EMA)
            # index_shot = [index for index, value in enumerate(target) if value == c]
            # index_target = random.sample(index_shot, 1)
            # if d == 1:
            #     # 使用 data_adv 更新
            #     # 使用 .detach() 可能在内存紧张时更安全
            #     Mean_data[c, :, :] = data_adv[index_shot[0], :, :].detach()
            #     d = 0
            # else:
            #     # 使用（可能增强过的）data 更新
            #     Mean_data[c, :, :] = data[index_shot[0], :,
            #                          :].detach()  # 或者使用 data_orig_for_mean_update[index_shot[0], :, :].detach()
            #     d = 1

    nll_loss /= len(train_dataloader.dataset)
    mse_loss /= len(train_dataloader.dataset)
    center_loss /= len(train_dataloader.dataset)

    print(
        'Train Epoch: {} \tClass_Loss: {:.6f}, Recon_loss: {:.6f}, Center_loss: {:.6f}, Accuracy: {}/{} ({:0f}%)\n'.format(
            epoch,
            nll_loss,
            mse_loss,
            center_loss,
            correct,
            len(train_dataloader.dataset),
            100.0 * correct / len(train_dataloader.dataset))
    )


def evaluate(encoder, classifier, loss_nll, val_dataloader, device):
    encoder.eval()
    classifier.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in val_dataloader:
            target = target.long()
            if torch.cuda.is_available():
                data = data.to(device)
                target = target.to(device)
            output = classifier(encoder(data))
            output = F.log_softmax(output, dim=1)
            test_loss += loss_nll(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(val_dataloader.dataset)
    fmt = '\nValidation set: Average loss: {:.4f}, Accuracy: {}/{} ({:0f}%)\n'
    print(
        fmt.format(
            test_loss,
            correct,
            len(val_dataloader.dataset),
            100.0 * correct / len(val_dataloader.dataset),
        )
    )

    return test_loss


def test(encoder, classifier, test_dataloader, device):
    encoder.eval()  # 启动验证，不允许更新模型参数
    classifier.eval()
    test_loss = 0
    correct = 0
    loss = nn.NLLLoss()
    with torch.no_grad():
        for data, target in test_dataloader:
            target = target.long()
            if torch.cuda.is_available():
                data = data.to(device)
                target = target.to(device)
                loss = loss.to(device)
            output = classifier(encoder(data))
            output = F.log_softmax(output, dim=1)
            test_loss += loss(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_dataloader.dataset)
    fmt = '\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:0f}%)\n'
    print(
        fmt.format(
            test_loss,
            correct,
            len(test_dataloader.dataset),
            100.0 * correct / len(test_dataloader.dataset),
        )
    )


def train_and_test(encoder, decoder, classifier, loss_nll, loss_mse, loss_center, train_dataloader, val_dataloader,
                   optim_encoder,
                   optim_decoder, optim_classifier, optim_center, epochs, save_path_encoder, save_path_classifier,
                   device):
    current_min_val_loss = 100000000

    for epoch in range(1, epochs + 1):
        train(encoder, decoder, classifier, loss_nll, loss_mse, loss_center, train_dataloader, optim_encoder,
              optim_decoder,
              optim_classifier, optim_center, epoch, device)
        val_loss = evaluate(encoder, classifier, loss_nll, val_dataloader, device)
        if val_loss < current_min_val_loss:
            print("The validation loss is improved from {} to {}, new model weight is saved.".format(
                current_min_val_loss, val_loss))
            current_min_val_loss = val_loss
            torch.save(encoder, save_path_encoder)
            torch.save(classifier, save_path_classifier)
        else:
            print("The validation loss is not improved.")
        print("------------------------------------------------")


def Data_prepared(n_classes, k, RANDOM_SEED):
    X_train, X_val, X_test, value_Y_train, value_Y_val, value_Y_test = TrainDatasetKShotRound(n_classes, k, RANDOM_SEED)

    min_value = X_train.min()
    min_in_val = X_val.min()
    if min_in_val < min_value:
        min_value = min_in_val

    max_value = X_train.max()
    max_in_val = X_val.max()
    if max_in_val > max_value:
        max_value = max_in_val

    return max_value, min_value


def TrainDataset_prepared(n_classes, k, RANDOM_SEED):  # 对数据集进行归一化处理，调整数据维度
    X_train, X_val, X_test, value_Y_train, value_Y_val, value_Y_test = TrainDatasetKShotRound(n_classes, k, RANDOM_SEED)
    max_value, min_value = Data_prepared(n_classes, k, RANDOM_SEED)

    X_train = (X_train - min_value) / (max_value - min_value)
    X_val = (X_val - min_value) / (max_value - min_value)
    X_test = (X_test - min_value) / (max_value - min_value)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[2], X_train.shape[1])
    X_val = X_val.reshape(X_val.shape[0], X_val.shape[2], X_val.shape[1])
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[2], X_test.shape[1])

    Mean_data = DataAverage(n_classes, X_train, value_Y_train)
    print(f"Mean_data shape: {Mean_data.shape}")
    return X_train, X_val, X_test, value_Y_train, value_Y_val, value_Y_test, Mean_data


def run(train_dataloader, val_dataloader, epochs, save_path_encoder, save_path_classifier, device):
    encoder = Encoder()
    decoder = Decoder()
    classifier = Classifier()

    if torch.cuda.is_available():
        encoder = encoder.to(device)
        decoder = decoder.to(device)
        classifier = classifier.to(device)

    loss_nll = nn.NLLLoss()
    loss_mse = nn.MSELoss()
    # 初始化中心损失
    num_classes = conf.n_classes
    feat_dim = 1024  # 假设编码器输出的特征维度为1024
    loss_center = CenterLoss(num_classes, feat_dim, use_gpu=torch.cuda.is_available())
    if torch.cuda.is_available():
        loss_nll = loss_nll.to(device)
        loss_mse = loss_mse.to(device)
        loss_center = loss_center.to(device)

    optim_encoder = torch.optim.Adam(encoder.parameters(), lr=args.lr_encoder, weight_decay=0.0001)
    optim_decoder = torch.optim.Adam(decoder.parameters(), lr=args.lr_decoder, weight_decay=0.0001)
    optim_classifier = torch.optim.Adam(classifier.parameters(), lr=args.lr_classifier, weight_decay=0.0001)
    # 定义中心损失的优化器
    optim_center = torch.optim.Adam(loss_center.parameters(), lr=0.001)

    train_and_test(encoder, decoder, classifier, loss_nll, loss_mse, loss_center, train_dataloader=train_dataloader,
                   val_dataloader=val_dataloader,
                   optim_encoder=optim_encoder, optim_decoder=optim_decoder, optim_classifier=optim_classifier,
                   optim_center=optim_center,
                   epochs=epochs, save_path_encoder=save_path_encoder, save_path_classifier=save_path_classifier,
                   device=device)


class Config:
    def __init__(
            self,
            batch_size: int = 10,
            val_batch_size: int = 16,
            test_batch_size: int = 16,
            epochs: int = 300,
            log_interval: int = 10,
            n_classes: int = 10,
            k_shot: int = 10,
            save_path_encoder: str = 'model_weight/Encoder_1_3_n_classes_10.pth',  # train seed, sample seed
            save_path_classifier: str = 'model_weight/Classifier_1_3_n_classes_10.pth',
    ):
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.epochs = epochs
        self.log_interval = log_interval
        self.n_classes = n_classes
        self.k_shot = k_shot
        self.save_path_encoder = save_path_encoder
        self.save_path_classifier = save_path_classifier


conf = Config()
X_train, X_val, X_test, value_Y_train, value_Y_val, Y_test, Mean_data = TrainDataset_prepared(conf.n_classes,
                                                                                              conf.k_shot, sample_seed)
Mean_data = torch.Tensor(Mean_data).float()


def main():
    device = torch.device("cuda:0")

    train_dataset = TensorDataset(torch.Tensor(X_train), torch.Tensor(value_Y_train))
    train_dataloader = DataLoader(train_dataset, batch_size=conf.batch_size, shuffle=True)

    val_dataset = TensorDataset(torch.Tensor(X_val), torch.Tensor(value_Y_val))
    val_dataloader = DataLoader(val_dataset, batch_size=conf.val_batch_size, shuffle=True)

    test_dataset = TensorDataset(torch.Tensor(X_test), torch.Tensor(Y_test))
    test_dataloader = DataLoader(test_dataset, batch_size=conf.test_batch_size, shuffle=True)

    # train
    run(train_dataloader, val_dataloader, epochs=conf.epochs, save_path_encoder=conf.save_path_encoder,
        save_path_classifier=conf.save_path_classifier, device=device)

    print("Test_result:")
    encoder = torch.load(conf.save_path_encoder)
    classifier = torch.load(conf.save_path_classifier)
    encoder = encoder.to(device)
    classifier = classifier.to(device)
    test(encoder, classifier, test_dataloader, device)


if __name__ == '__main__':
    main()