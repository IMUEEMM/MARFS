from torch.utils.data import TensorDataset, DataLoader
# from model_complexcnn1 import *
# from model_complexcnn import *
from model_complexcnn_attention import *
import os
from get_dataset_label import *
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import foolbox as fb
from foolbox.criteria import TargetedMisclassification

encoder = torch.load('model_weight/Encoder_1_5_n_classes_15.pth')  # 特征提取模型
classifier = torch.load('model_weight/Classifier_1_5_n_classes_15.pth')  # 分类模型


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


def TestDataset_prepared(n_classes, k, RANDOM_SEED):
    X_train, X_val, X_test, value_Y_train, value_Y_val, value_Y_test = TrainDatasetKShotRound(n_classes, k, RANDOM_SEED)
    # X_test, value_Y_test = TestDataset(n_classes)

    max_value, min_value = Data_prepared(n_classes, k, RANDOM_SEED)

    X_test = (X_test - min_value) / (max_value - min_value)

    X_test = X_test.reshape(X_test.shape[0], X_test.shape[2], X_test.shape[1])

    return X_test, value_Y_test


x, y = TestDataset_prepared(10, 10, 1)
test_dataset = TensorDataset(torch.Tensor(x), torch.Tensor(y))
test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=True)


class CVCNN(nn.Module):
    def __init__(self, encoder, classifier):
        super(CVCNN, self).__init__()
        self.encoder = encoder  # 特征提取器
        self.classifier = classifier  # 特征分类器

    def forward(self, data):
        features = self.encoder(data)
        output = F.log_softmax(self.classifier(features), dim=1)  # 输出对数概率
        return output


model = CVCNN(encoder, classifier).cuda()

correct = 0
all_preds = []
all_targets = []
for data, target in test_dataloader:
    data = data.cuda()
    target = target.cuda()
    target = target.long()
    output = model(data)
    pred = output.argmax(dim=1, keepdim=True)  # 取预测类别
    # print(target[0:2], pred)
    correct += pred.eq(target.view_as(pred)).sum().item()

    all_preds.extend(pred.cpu().numpy().flatten())  # 保存预测
    all_targets.extend(target.cpu().numpy().flatten())  # 保存标签

print(f"Test Accuracy: {correct / len(test_dataloader.dataset):.4f}")  # 打印模型的原始准确率


cm = confusion_matrix(all_targets, all_preds)


plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig(f'Visualization/TCRCN-AT_10way_20shot_cm.png')

model.eval()
correct = [0] * 10

# 创建 foolbox 模型和攻击方法
fmodel = fb.PyTorchModel(model, bounds=(-2, 2))
attack = fb.attacks.LinfFastGradientAttack()  # L∞范数的FGSM攻击

epsilons = [0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009]
k = 0
for data, target in test_dataloader:
    data = data.cuda()
    target = target.cuda()
    target = target.long()
    # print(data[0:2,:,:].shape)
    # print(target)
    raw, clipped, is_adv = attack(fmodel, data, target, epsilons=epsilons)
    # print(raw.shape,clipped.shape)
    for i in range(10):
        output = model(clipped[i])
        pred = output.argmax(dim=1, keepdim=True)
        correct[i] += pred.eq(target.view_as(pred)).sum().item()
    # print(fb.utils.accuracy(fmodel, data, target))
    # print(fb.utils.accuracy(fmodel, raw, target))

print(correct)  # 打印不同扰动强度下的正确分类样本数量
# print([i/len(test_dataloader.dataset) for i in correct])   # 打印不同扰动强度下的模型准确率
accuracies = [i / len(test_dataloader.dataset) for i in correct]
print('Robust Accuracies:', accuracies)