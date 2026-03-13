# MARFS: A Multi-Task Adversarial Reconstruction Framework for Few-Shot Specific Emitter Identification
This code is provided for the review of the submitted manuscript. Link：https://github.com/IMUEEMM/MARFS

# Abstract
Specific Emitter Identification (SEI) plays a critical role in physical-layer security authentication and wireless network forensics by exploiting hardware-induced radio frequency fingerprints. Existing deep learning-based SEI methods typically require abundant labeled samples for training, which is impractical in real-world scenarios where collecting sufficient data from diverse emitters is costly or infeasible. To address the challenge of data scarcity while enhancing robustness against adversarial perturbations, we propose MARFS, a few-shot SEI framework that integrates multi-task learning, signal reconstruction, and virtual adversarial training. Our approach employs a complex-valued convolutional encoder with multi-head self-attention to capture global dependencies in I/Q signals, a GCNet-based decoder for class-prototype-guided signal reconstruction, and a center loss mechanism to enforce compact intra-class feature distributions. Furthermore, we incorporate virtual adversarial training to enhance model robustness under adversarial attacks and noisy conditions. Extensive experiments on ADS-B and Wi-Fi datasets demonstrate that MARFS achieves state-of-the-art performance in few-shot scenarios, attaining 88.6\% accuracy on ADS-B (10 classes, 20-shot) and 95.30\% on Wi-Fi (16 classes, 20-shot), significantly outperforming existing baselines. Ablation studies validate the effectiveness of each component, confirming the synergy between reconstruction-based regularization and adversarial robustness in few-shot SEI tasks.

# Requirement
pytorch 1.10.2
python 3.6.13

# Dataset
We use the dataset proposed in paper [36] and [4] to evaluate our proposed MARFS method. The former is a large-scale real-world radio signal dataset based on a special aeronautical monitoring system, ADS-B, and the latter is WiFi dataset collected from USRP X310 radios that emit IEEE 802.11a standards compliant frames. The number of categories of ADS-B dataset and WiFi dataset is 10 and 16, respectively. The length of each sample of ADS-B dataset and WiFi dataset is 4,800 and 6,000, respectively. The number of testing samples of ADS-B dataset and WiFi dataset is 1,000 and 16,004, respectively. We construct five few-shot scenarios with the number of training samples set to {3, 5, 10, 15, 20}, to evaluate the identification performance of the proposed MARFS method. 

[36] Y. Tu, Y. Lin, et al., “Large-scale real-world radio signal recognition with deep learning,” Chin. J. Aeronaut., vol. 35, no. 9, pp. 35–48, Sept.2022.

[4] K. Sankhe, M. Belgiovine, F. Zhou, S. Riyaz, S. Ioannidis, and K. Chowdhury, “ORACLE: Optimized radio classification through convolutional neural networks,” in IEEE Conf. Comput. Commun., Apr.2019, pp. 370-378.

The dataset can be downloaded from the Link: https://pan.baidu.com/s/1sbMtpW7ed5QvgztALKgBcw 提取码: rngw
