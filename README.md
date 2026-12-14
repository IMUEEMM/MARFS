# MARFS

## MARFS: Prototype-Guided multi-Objective learning for limited-Label RF signal identification

**Qi Guo · Rong Xi · Zhiguo Wu · Zhihui Wang**

*Digital Signal Processing* 185 (2026), 106565

**MARFS** learns to identify a known transmitter from a short recording of its in-phase and quadrature (I/Q) signal. Each transmitter contributes only *K* labeled training recordings. Training and testing use the same set of transmitter identities.

[Pipeline](#pipeline) · [Paper results](#paper-results) · [Running the released code](#running-the-released-code)

## Pipeline

[![MARFS training pipeline showing the shared I/Q encoder, class prediction, prototype reconstruction and center loss](docs/marfs-pipeline.png)](docs/marfs-pipeline.png)

*Figure 2 from the paper. The encoder processes the original and perturbed recordings with shared weights. The orange paths show how the three training objectives contribute to the total loss.*

A single waveform can contain incidental noise or channel effects. MARFS asks a decoder to recover a representative waveform for the class, giving the encoder a reason to retain features shared by recordings from the same device.

| Objective | Training signal | Role |
| --- | --- | --- |
| Classification | Negative log-likelihood of the correct class | Distinguish the known transmitters |
| Reconstruction | Mean squared error against a class prototype in signal space | Recover a representative I/Q waveform |
| Compactness | Distance to a learned class center in feature space | Keep embeddings of the same transmitter close together |

The [complex-valued encoder](model_complexcnn_attention.py) combines convolution and self-attention. The decoder uses global context attention. **At inference, only the encoder and classifier are needed.**

## Paper results

The paper evaluates 3, 5, 10, 15 and 20 labeled examples per class. The table shows **20-shot test accuracy, mean ± standard deviation over 20 seeds**.

| Dataset | Known classes | I/Q shape per example | Accuracy |
| --- | ---: | ---: | ---: |
| ADS-B | 10 aircraft | 2 × 4,800 | 76.67 ± 19.37% |
| Wi-Fi | 16 devices | 2 × 6,000 | 88.17 ± 15.32% |

The spread across seeds is substantial. MARFS has the highest matched mean for four of the five ADS-B budgets and all five Wi-Fi budgets. Another method leads at 20 shots on ADS-B.

## Running the released code

The checked-in configuration targets **10-class ADS-B**. The original development environment used Python 3.6.13, PyTorch 1.10.2 and CUDA 11.1. The training script also imports NumPy and scikit-learn.

1. Obtain the [dataset archive](https://pan.baidu.com/s/1sbMtpW7ed5QvgztALKgBcw) with extraction code `rngw`. Point both `TrainDataset` and `TestDataset` in [get_dataset_label.py](get_dataset_label.py) to your data directory. The default is `D:/Dataset/`.
2. Check the filenames and labels below. The loader reserves 10% of the training pool for validation, then samples *K* examples per class from the remaining pool.
3. Review `Config` in [train.py](train.py). Defaults are 10 shots, 300 epochs, training batch size 10 and GPU 0. Edit the configuration in the file because the current argument parser receives an empty list.

```text
Dataset/
├── X_train_10Class.npy
├── Y_train_10Class.npy
├── X_test_10Class.npy
└── Y_test_10Class.npy
```

Use integer class labels from 0 to 9. Run from the repository root with a CUDA-enabled PyTorch installation.

```bash
python -m pip install numpy scikit-learn
python -c "from pathlib import Path; Path('model_weight').mkdir(exist_ok=True)"
python train.py
```

The script saves the encoder and classifier under `model_weight/` when validation loss improves. It reloads the selected pair for the final test. Change the save paths before running another experiment if you want to keep both sets of checkpoints.

### Reproduction notes

- **Prototypes.** [DataAverage](get_dataset_label.py) computes class means once from the sampled training set. The paper describes an exponential moving average update during training. The [feature centers](center_loss.py) are separate learnable parameters.
- **Wi-Fi.** The [released classifier and decoder](model_complexcnn_attention.py) use ten output classes and a temporal seed length of seven. The Wi-Fi experiment requires 16 classes and reconstruction of 6,000 samples per channel. Changing the data filename alone leaves the model dimensions unchanged.
- **Reporting.** A default run uses one sampling seed and one initialization seed. Reproducing the table requires the paper's data-specific configurations, label budget and multi-seed protocol.
