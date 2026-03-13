import torch
import numpy as np
from sklearn.model_selection import train_test_split
import random


def TrainDataset(num):
    x = np.load(f"D:/Dataset/X_train_{num}Class.npy")
    y = np.load(f"D:/Dataset/Y_train_{num}Class.npy")
    # x = np.load(f"../Dataset/X_train_{num}Class.npy")
    # y = np.load(f"../Dataset/Y_train_{num}Class.npy")

    y = y.astype(np.uint8)
    # 将数据集x和标签y按 9:1 的比例划分为训练集和验证集。
    X_train, X_val, Y_train, Y_val = train_test_split(x, y, test_size=0.1, random_state=30)
    return X_train, X_val, Y_train, Y_val


def TrainDatasetKShotRound(num, k, RANDOM_SEED):
    X_train, X_val, Y_train, Y_val = TrainDataset(num)
    random_index_shot = []
    for i in range(num):
        index_shot = [index for index, value in enumerate(Y_train) if value == i]
        random.seed(RANDOM_SEED)
        random_index_shot += random.sample(index_shot, k)
    random.shuffle(random_index_shot)
    X_train_K_Shot = X_train[random_index_shot, :, :]
    Y_train_K_Shot = Y_train[random_index_shot]
    X_test, Y_test = TestDataset(num)
    return X_train_K_Shot, X_val, X_test, Y_train_K_Shot, Y_val, Y_test


def DataAverage(num, x, y):
    x_mean = np.zeros([num, x.shape[1], x.shape[2]])
    for i in range(num):
        index_shot = [index for index, value in enumerate(y) if value == i]
        x_mean[i, :] = np.mean(x[index_shot, :, :], axis=0)
    return x_mean


def TestDataset(num):
    x = np.load(f"D:/Dataset/X_test_{num}Class.npy")
    y = np.load(f"D:/Dataset/Y_test_{num}Class.npy")
#     x = np.load(f"../Dataset/X_test_{num}Class.npy")
#     y = np.load(f"../Dataset/Y_test_{num}Class.npy")

    y = y.astype(np.uint8)
    return x, y