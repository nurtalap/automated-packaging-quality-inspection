# Automated Packaging Quality Inspection Using Deep Learning

A computer vision project for automated packaging quality inspection
using convolutional neural networks, transfer learning, attention
mechanisms and explainable AI.

## 1. Project Overview

Packaging defects can affect product safety, logistics efficiency
and customer satisfaction. Traditional manual inspection can be
time-consuming and inconsistent.

This project investigates the application of deep learning to
automatically classify packaging conditions and support industrial
quality control.

### Classification Categories

- Crushed Box
- Intact Box
- Punctured Box
- Torn Box

### Key Objectives

- Compare different deep learning architectures.
- Investigate industrial data augmentation.
- Evaluate transfer learning and fine-tuning.
- Explore cost-sensitive learning and attention mechanisms.
- Evaluate adaptive learning rate scheduling.
- Test generalization on independently collected photographs.
- Explain model predictions using Grad-CAM.
- Develop a confidence-based industrial decision mechanism.

## 2. Technologies

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, TorchVision |
| Data Analysis | NumPy, Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Image Processing | Pillow |
| Development Environment | Google Colab |
| Hardware | NVIDIA Tesla T4 GPU |
| Version Control | Git, GitHub |

## 3. Project Methodology

```mermaid
flowchart TD
    A[Data Collection] --> B[Exploratory Data Analysis]
    B --> C[Data Cleaning and Preprocessing]

    C --> D[Training Dataset]
    C --> E[Validation Dataset]

    D --> F[Model Development]
    E --> F

    F --> G1[Custom CNN]
    F --> G2[ResNet18]
    F --> G3[ResNet18 + CBAM]

    G1 --> H[Experimental Comparison]
    G2 --> H
    G3 --> H

    H --> I[Adaptive Learning Rate Scheduling]
    I --> J[Final Model Selection]

    K[Independent Test Dataset] --> L[Final Evaluation]
    J --> L

    L --> M[Classification and Error Analysis]
    L --> N[Industrial Robustness Testing]
    L --> O[Grad-CAM Explainability]

    M --> P[Industrial Decision-Making]
    N --> P
    O --> P
```

The independent test dataset is excluded from model training,
checkpoint selection and hyperparameter optimization.

## 4. Dataset

The training dataset is obtained from the New Box Dataset
in COCO format and converted into an image classification dataset.

An independently collected dataset is used for final evaluation.

| Dataset | Images | Purpose |
|---|---:|---|
| Training | 961 | Model training |
| Validation | 260 | Model selection |
| Independent Test | 166 | Final evaluation |
| **Total** | **1,387** | |

### Independent Test Dataset

| Class | Images |
|---|---:|
| Crushed Box | 41 |
| Intact Box | 40 |
| Punctured Box | 41 |
| Torn Box | 44 |

The independent test photographs were collected separately
to investigate model generalization.

## 5. Model Architectures

| Architecture | Parameters | Description |
|---|---:|---|
| Custom CNN | 356,484 | Lightweight CNN trained from scratch |
| ResNet18 | 11,178,564 | Pretrained residual neural network |
| ResNet18 + CBAM | 11,211,430 | Residual network with channel and spatial attention |

### Attention Mechanism

CBAM combines channel attention and spatial attention to
investigate whether emphasizing relevant visual features
improves packaging defect recognition.

```mermaid
flowchart LR
    A[Input Image] --> B[ResNet18 Backbone]
    B --> C[Channel Attention]
    C --> D[Spatial Attention]
    D --> E[Classification Head]
    E --> F[Four Packaging Classes]
```

## 6. Experimental Design

Seven experimental configurations were investigated using
three random seeds: 42, 777 and 7777.

- 3 model architectures
- 7 experiments
- 21 independent training runs
- 210 total training epochs

| Experiment | Configuration |
|---|---|
| E1 | Custom CNN from scratch |
| E2 | ResNet18 with frozen backbone |
| E3 | Industrial data augmentation |
| E4 | Partial fine-tuning |
| E6 | Cost-sensitive learning |
| E7 | ResNet18 with CBAM attention |
| E8 | Adaptive learning rate scheduling applied to E6 |

E5 was excluded to reduce computational requirements.

### Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Classification Head Learning Rate | 0.001 |
| Backbone Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Loss Function | Cross-Entropy / Weighted Cross-Entropy |
| Scheduler | ReduceLROnPlateau (E8 only) |
| Selection Metric | Validation Macro F1-score |

## 7. Experimental Results

### Mean Validation Performance

| Experiment | Accuracy | Macro F1 | F1 SD |
|---|---:|---:|---:|
| E1 — Custom CNN | 59.23% | 39.92% | 0.65 pp |
| E2 — ResNet18 | 68.59% | 49.65% | 2.48 pp |
| E3 — Augmentation | 68.85% | 48.46% | 1.94 pp |
| E4 — Fine-Tuning | 69.10% | 57.09% | 0.67 pp |
| E6 — Weighted Loss | 69.36% | 57.80% | 2.46 pp |
| E7 — CBAM | 69.23% | 54.62% | 1.85 pp |
| **E8 — Adaptive LR** | **70.13%** | **58.37%** | **1.48 pp** |

E8 achieved the highest mean validation macro F1-score and
reduced final validation loss by 12.56% compared with E6.

The improvement was modest and is not statistically conclusive.

### Selected Model

- Experiment: E8 — Adaptive Learning Rate
- Architecture: ResNet18
- Selected random seed: 777
- Best epoch: 6

## 8. Independent Test Evaluation

The selected model was evaluated on 166 independently
collected packaging photographs.

| Metric | Result |
|---|---:|
| Accuracy | 64.46% |
| Macro Precision | 69.52% |
| Macro Recall | 64.53% |
| Macro F1-score | 65.89% |
| Correct Predictions | 107 |
| Incorrect Predictions | 59 |

### Performance by Class

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Crushed Box | 96.55% | 68.29% | 80.00% |
| Intact Box | 75.00% | 60.00% | 66.67% |
| Punctured Box | 61.70% | 70.73% | 65.91% |
| Torn Box | 44.83% | 59.09% | 50.98% |

The model demonstrated stronger performance in detecting
the presence of damage than identifying its exact type.

### Binary Defect Detection

When the four classes are grouped into intact and defective:

- Binary accuracy: 85.54%
- Defect detection recall: 93.65%
- False acceptance rate: 6.35%
- False rejection rate: 40.00%

## 9. Industrial Robustness

The selected model was evaluated under simulated industrial
image conditions.

| Condition | Macro F1 | Change |
|---|---:|---:|
| Original | 65.89% | — |
| Camera Rotation | 61.46% | -4.43 pp |
| Gaussian Noise | 59.66% | -6.23 pp |
| Poor Lighting | 59.64% | -6.25 pp |
| Motion Blur | 54.86% | -11.03 pp |
| Partial Occlusion | 45.62% | -20.27 pp |

Partial occlusion and motion blur had the greatest negative
impact on classification performance.

## 10. Explainable AI

Grad-CAM is used to visualize image regions contributing
to model predictions.

The analysis includes:

- Correctly classified packaging photographs.
- Incorrectly classified packaging photographs.
- Predicted labels and confidence scores.
- Heatmaps highlighting influential image regions.

Grad-CAM provides approximate visual explanations rather
than precise defect segmentation or causal explanations.

## 11. Computational Efficiency

Benchmarks were conducted using an NVIDIA Tesla T4 GPU.

| Metric | Result |
|---|---:|
| Model Parameters | 11.18 million |
| Checkpoint Size | 42.72 MiB |
| Mean Inference Latency | 5.13 ms |
| P95 Latency | 6.78 ms |
| GPU Batch Throughput | 1,232.39 images/sec |
| End-to-End Throughput | 5.04 images/sec |

The results demonstrate relatively fast model inference,
while image loading and preprocessing remain potential bottlenecks.

## 12. Proposed Industrial Application

```mermaid
flowchart TD
    A[Industrial Camera] --> B[Image Acquisition]
    B --> C[Image Preprocessing]
    C --> D[Trained Deep Learning Model]
    D --> E{Confidence >= Threshold?}

    E -->|No| F[Manual Inspection]
    E -->|Yes| G{Predicted Class}

    G -->|Intact| H[Accept Package]
    G -->|Defective| I[Reject Package]
```

A confidence threshold of 95% was selected using validation data.

### Test Decision Results

| Decision | Packages |
|---|---:|
| Accept | 1 |
| Reject | 58 |
| Manual Inspection | 107 |

The confidence-based mechanism achieved an observed false
acceptance rate of 0% and a false rejection rate of 7.5%
on the independent test dataset.

However, 64.46% of packages required manual inspection.

The proposed solution is therefore intended as a human-assisted
industrial inspection system rather than a fully autonomous
quality control system.

## 13. Repository Structure

```text
Packaging-DL-Project/
│
├── README.md
│
├── 01_EDA.ipynb
├── 02_Data_Preparation.ipynb
├── 03_Model_Training.ipynb
├── 04_Model_Evaluation_XAI.ipynb
│
├── figures/
├── reports/
└── requirements.txt
```

## 14. Quick Start

### Option A — Google Colab (Recommended)

1. Clone or download this repository.
2. Open the required notebook in Google Colab.
3. Select Runtime → Change runtime type → T4 GPU.
4. Mount Google Drive.
5. Prepare the datasets using the folder structure below.
6. Execute the notebook cells sequentially.

### Google Drive Folder Structure

```text
MyDrive/
└── DL test Photo/
    ├── data/
    │   ├── Crushed Box/
    │   ├── Intact Box/
    │   ├── Punctured Box/
    │   └── Torn Box/
    │
    ├── train data/
    │   └── New Box Dataset.v1i.coco/
    │       ├── train/
    │       ├── valid/
    │       └── test/
    │
    ├── stage2/
    ├── stage3/
    └── stage4/
```

The stage2, stage3 and stage4 output directories are generated
during the corresponding notebook execution.

### Notebook Execution Order

| Notebook | Purpose |
|---|---|
| 01_EDA | Exploratory data analysis |
| 02_Data_Preparation | Dataset cleaning and preprocessing |
| 03_Model_Training | Model development and experiments |
| 04_Model_Evaluation_XAI | Independent evaluation and explainability |

### Fast Model Evaluation

If the trained model checkpoints and Stage 3 result files
are already available in Google Drive, the training stage
can be skipped.

Open `04_Model_Evaluation_XAI.ipynb` and load the selected
checkpoint:

```text
stage3/checkpoints/E8_Adaptive_LR_seed_777.pth
```

Ensure that `final_model_selection.csv` and
`final_experiment_results.csv` are also available in the
stage3 directory.

### Option B — Local Environment

Install the required Python libraries:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

When running locally, replace Google Drive mounting and
Colab-specific file paths with local dataset directories.

## 15. Limitations

- Limited training dataset size.
- Difficulty distinguishing similar packaging defects.
- Overfitting during partial fine-tuning.
- Sensitivity to motion blur and occlusion.
- Uncalibrated prediction confidence.
- No evaluation on an operational industrial conveyor.

## 16. Future Improvements

- Expand the industrial image dataset.
- Investigate stronger regularization.
- Explore object detection and segmentation models.
- Apply confidence calibration techniques.
- Optimize inference using hardware-specific acceleration.
- Validate the model using real industrial cameras.

## 17. Conclusion

This project investigates the potential of deep learning
for automated packaging quality inspection through systematic
experimentation, independent evaluation, attention mechanisms,
explainable AI and industrial decision analysis.

The results demonstrate potential for human-assisted
quality monitoring, while highlighting limitations that
must be addressed before autonomous industrial deployment.

## 18. AI Assistance

AI assistance was used for methodology discussions,
code examples, debugging, result interpretation and
documentation support.

Model training, notebook execution and experimental evaluation
were performed by the project author.
