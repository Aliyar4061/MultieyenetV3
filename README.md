# 👁️ MultiEyeNet: Backbone-Diverse Deep Learning Ensembles for Ocular Disease Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1+-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Research_Baseline-orange.svg)

> A parallel, two-modality benchmarking and auditing framework for anterior-segment and retinal fundus imaging, built around fair cross-family optimization, probabilistic calibration, deconfounded ablation, external generalization, and corruption robustness.

---

## 📝 Abstract

**Background:** Trustworthy automated ophthalmic screening demands far more than single-split internal accuracy. This work introduces a parallel two-modality benchmarking framework, evaluated independently on a five-class anterior-segment cohort ($N=2{,}297$) and a four-class retinal fundus cohort ($N=4{,}215$), with no joint multimodal fusion at any stage.

**Methods:** After a three-stage deduplication pipeline (exact MD5, perceptual hashing, and frozen ResNet-50 embedding clustering) and cluster-disjoint partitioning, eleven convolutional and Vision Transformer configurations spanning five backbone families (DenseNet-121, EfficientNet-B2, ResNet-50, ViT-Base/16, Swin-Tiny) were optimized with family-specific learning rates. Validation-ranked Top-3 ensembles were then subjected to deterministic five-view test-time augmentation (5× TTA), six probability-fusion paradigms, post-hoc Temperature Scaling (TS), five-seed and five-fold evaluations, a 140-run deconfounded SE/GCN factorial ablation, 11-shift pixel-space corruption retraining, Grad-CAM/t-SNE auditing, FP32 GPU/CPU latency profiling, and zero-shot external validation on three independent cohorts.

### 🔑 Key Findings

- **Internal Benchmarks:** With per-family learning rates, ViT-Base/16 was on par with the strongest CNNs (97.03% anterior; 94.04% fundus). Top-3 SLSQP ensembles reached 97.03% accuracy (Macro-AUC 0.9960; 5-fold pooled 96.91%) on anterior and 94.67% (Macro-AUC 0.9934; 5-fold pooled 94.38%) on fundus images, with no statistically significant accuracy edge over Uniform pooling or single models.
- **Ablation & Calibration:** Across 160 five-seed paired tests, SE and GCN modules produced zero FDR-significant global gains (all FDR $p=1.0000$). Post-hoc Temperature Scaling delivered the dominant reliability improvement, reducing SLSQP ECE from 0.0891 to 0.0187 (anterior) and 0.0843 to 0.0258 (fundus; both FDR $p=0.0270$).
- **Corruption Retraining:** Pixel-space $[0,1]$ corruption retraining recovered severe 56 px downsampling accuracy from 83.09% to 95.85% (anterior) and 62.38% to 93.57% (fundus; both FDR $p<0.0001$), with no meaningful clean-data degradation.
- **Clinical Barriers:** Residual false-negative rates remained for Conjunctivitis (10.91%), Uveitis (5.88%), and Glaucoma (9.46%, lowered to 7.43% through monotonic cost-sensitive overriding). Zero-shot external audits revealed pronounced source confounding (ODIR-5K) and absent-class spillover (75.3% on RFMiD), visually mirrored by peripheral field-of-view Grad-CAM activations on internal Diabetic Retinopathy images.

---

## 🚀 Key Features

- ✅ **Parallel Two-Modality Benchmarking:** Independent single-modality pipelines for 5-class anterior-segment and 4-class retinal fundus screening, with no joint multimodal fusion anywhere.
- ✅ **Three-Stage Leakage Mitigation:** Non-SMOTE provenance filtering, exact MD5, global 64-bit pHash ($\le 2$), and frozen ResNet-50 cosine clustering ($\ge 0.97$) coupled with cluster-disjoint `StratifiedGroupKFold`.
- ✅ **Six-Paradigm Fusion + Calibration:** Benchmarks Hard Majority Voting, Uniform Linear, Log-Linear (PoE), Entropy-Weighted, L2 Meta-Stacking, and SLSQP Linear, all with validation-fitted Temperature Scaling.
- ✅ **Deconfounded 5-Seed Factorial Ablation:** 140 runs isolating Plain Linear, MLP-Only, SE, and Fixed vs. Learnable GCN across two CNN backbones per modality (SE = N/A for Transformers).
- ✅ **Constructive 11-Shift Robustness:** Float32 $[0,1]$ pixel-space noise, blur, brightness, and resolution stress tests, evaluated before and after corruption retraining.
- ✅ **Triple-Cohort Zero-Shot External Validation:** Audited on external anterior ($N=185$), bilaterally patient-isolated ODIR-5K ($N=3{,}069$), and independent 3-camera RFMiD ($N=1{,}068$) under both Full-Class and Masked 2-Class protocols.
- ✅ **Paired Statistical Rigor & Latency Profiling:** McNemar's test with $(b,c)$ and OR, 2,000-permutation Macro-OvR AUC, paired $\Delta\text{ECE}$ bootstrap, BH-FDR correction, monotonic cost-sensitive overrides, and FP32 GPU vs. CPU latency benchmarks.

---

## 📂 Repository Contents

### Executable Notebooks (Colab & Jupyter Ready)

| Modality | Notebook | Scope & Experiments Covered | Quick Launch |
| :--- | :--- | :--- | :---: |
| **Anterior** | `Anterior Phase 1.ipynb` | 3-stage dedup, 11 models, 6-fusion + TS, external ($N=185$), 11-shift retraining, 5-seed, Grad-CAM/t-SNE & latency | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Anterior%20Phase%201.ipynb) |
| **Anterior** | `Anterior Phase 2.ipynb` | 5-seed deconfounded 7-cell SE/GCN factorial ablation (DenseNet-121 & EfficientNet-B2; 70 runs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Anterior%20Phase%202.ipynb) |
| **Anterior** | `Anterior Phase 3.ipynb` | Cluster-disjoint 5-fold cross-validation across 2,067 clusters ($N=2{,}297$) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Anterior%20Phase%203.ipynb) |
| **Fundus** | `Fundus Phase 1.ipynb` | 3-stage dedup, 11 models, 6-fusion + TS, ODIR-5K + RFMiD, 11-shift retraining, 5-seed, Grad-CAM/t-SNE & latency | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Fundus%20Phase%201.ipynb) |
| **Fundus** | `Fundus Phase 2.ipynb` | 5-seed deconfounded 7-cell SE/GCN factorial ablation (DenseNet-121 & ResNet-50; 70 runs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Fundus%20Phase%202.ipynb) |
| **Fundus** | `Fundus Phase 3.ipynb` | Cluster-disjoint 5-fold cross-validation across 3,889 clusters ($N=4{,}215$) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/MultieyenetV3/blob/main/Fundus%20Phase%203.ipynb) |

### Archived JSON Metadata & Split/Ablation Outputs

| Archive File | Contents |
| :--- | :--- |
| `Json Files- Anterior Phase 2.zip` | Archived configuration, split indices, and 5-seed factorial ablation JSON results for Anterior Phase 2 |
| `Json-Files- Fundus Phase 1.zip` | Archived primary benchmark configuration, split indices, deduplication/audit metadata, and Phase 1 JSON outputs for Fundus |
| `Json-Files- Fundus Phase 2.zip` | Archived configuration and 5-seed factorial ablation JSON results for Fundus Phase 2 |
| `Json-Files- Fundus Phase 3.rar` | Archived cluster-disjoint 5-fold cross-validation split indices and JSON metrics for Fundus Phase 3 |

> **Reproducibility Note:** Large binary model checkpoints (`.pth`/`.pt`) are intentionally excluded to respect GitHub file-size limits. Every notebook is fully self-contained and deterministic (fixed seeds `[42, 123, 456, 789, 2024]`), auto-downloading public datasets through `kagglehub`, and rebuilding the exact cluster-disjoint splits and deduplication logs whenever they are not already cached.

---

## 📊 Dataset Summary

All five public internal and external cohorts are strictly single-label filtered and openly accessible:

| Role | Modality | Samples (Clusters) | Classes & Source |
| :--- | :--- | :--- | :--- |
| **Internal** | Anterior-Segment | 2,297 (2,067) | 5 classes: Cataract, Conjunctivitis, Eyelid, Normal, Uveitis *(Kaggle / Mendeley V2, CC BY 4.0)* |
| **Internal** | Retinal Fundus | 4,215 (3,889) | 4 classes: Cataract, Diabetic Retinopathy, Glaucoma, Normal *(Kaggle, ODbL-1.0)* |
| **External** | Anterior-Segment | 185 | 2 overlapping classes: Cataract, Uveitis *(Kaggle)* |
| **External 1** | Fundus (ODIR-5K) | 3,069 | Bilateral patient-isolated DR & Normal *(Kaggle, Non-commercial)* |
| **External 2** | Fundus (RFMiD) | 1,068 | Independent 3-camera pure DR & Normal *(Kaggle, CC BY 4.0)* |

> **Note:** Internal cohorts were split 70/15/15 through cluster-disjoint `StratifiedGroupKFold` (Anterior: 1,600 / 360 / 337; Fundus: 2,949 / 628 / 638). Neither internal archive provides patient IDs or standardized grading scales (LOCS III, ICDR/ETDRS, IOP/OCT).

---

## 📈 Performance Highlights (Deterministic 5× TTA)

### Internal Performance, Calibration & Safety

| Metric | Anterior-Segment Ensemble | Retinal Fundus Ensemble |
| :--- | :--- | :--- |
| **Top-3 SLSQP Accuracy (95% CI)** | 97.03% (94.96–98.81) | 94.67% (92.95–96.55) |
| **Top-3 SLSQP Macro-AUC (95% CI)** | 0.9960 (0.9905–0.9995) | 0.9934 (0.9902–0.9963) |
| **ECE: Raw vs. +TempScale ($T=0.57$)** | 0.0891 → 0.0187 *(FDR $p=0.0270$)* | 0.0843 → 0.0258 *(FDR $p=0.0270$)* |
| **5-Seed Acc: SLSQP+TS / Uniform+TS** | $96.68 \pm 0.64\%$ / $97.21 \pm 0.34\%$ | $94.51 \pm 0.37\%$ / $94.70 \pm 0.43\%$ |
| **5-Fold Pooled OOF Acc (ECE +TS)** | 96.91% (0.0091) | 94.38% (0.0150) |
| **High-Risk FNR (Default / OR-Override)** | Uveitis: 5.88% / 5.88% *(Conj.: 10.91%)* | Glaucoma: 9.46% / 7.43% *(DR: 0.00%)* |
| **5-Seed SE/GCN Ablation (160 Tests)** | 0 / 80 FDR-significant *(all $p=1.0000$)* | 0 / 80 FDR-significant *(all $p=1.0000$)* |

### Zero-Shot External Validation & Pixel-Space Robustness

| Audit Benchmark | Full-Class / Pre-Retrain | Masked 2-Class / Post-Retrain | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **Ext. Anterior ($N=185$)** | 65.41% (AUC 0.9294) | 92.43% (AUC 0.9692) | 55/185 spillover to 3 absent classes |
| **Ext. ODIR-5K ($N=3{,}069$)** | 47.44% (AUC 0.5366) | 50.83% (AUC 0.5349) | Source confounding (100% internal Normal overlap) |
| **Ext. RFMiD ($N=1{,}068$)** | 19.19% (AUC 0.5842) | 75.19% (AUC 0.7629) | 75.3% spillover; genuine masked DR signal |
| **Anterior 56 px Shift (1×)** | 83.09% (Noise ECE 0.2463) | 95.85% (Noise ECE 0.1179) | +12.76 pp recovery *(FDR $p<0.0001$)*; clean 96.74% |
| **Fundus 56 px Shift (1×)** | 62.38% ($\sigma=0.10$: 71.00%) | 93.57% ($\sigma=0.10$: 92.32%) | +31.19 pp recovery *(FDR $p<0.0001$)*; clean 94.36% |

<details>
<summary><b>🔍 Click to expand: Top-3 SLSQP Members, Weights & FP32 GPU/CPU Latency</b></summary>
<br>

**Validation-Ranked Top-3 Members & SLSQP Weights (Val 5× TTA)**

| Modality | Rank 1 (Weight) | Rank 2 (Weight) | Rank 3 (Weight) |
| :--- | :--- | :--- | :--- |
| **Anterior** | `densenet121_no_se` (0.2214) | `efficientnet_b2` (0.0000) | `vit_base_patch16_224` (0.7786) |
| **Fundus** | `resnet50_no_se` (0.0162) | `densenet121_no_gcn` (0.5153) | `vit_base_patch16_224` (0.4685) |

<br>

**Hardware-Explicit FP32 Latency (Tesla T4 GPU vs. Single-Threaded Intel Xeon CPU)**

| Configuration | Params (M) | FLOPs (G) | GPU (ms) | CPU 1-Thread (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Anterior Top-3 (1×, BS=1)** | 102.35 | 40.68 | 51.23 | 612.16 |
| **Anterior Top-3 (5× TTA, BS=5)** | 102.35 | 203.41 | 90.10 | 2,467.67 |
| **Fundus Top-3 (1×, BS=1)** | 118.37 | 47.63 | 50.17 | 818.54 |
| **Fundus Top-3 (5× TTA, BS=5)** | 118.37 | 238.15 | 116.10 | 4,110.71 |
| **Standalone CNNs (BS=1)** | 7.48–24.56 | 1.32–8.27 | 8.87–23.33 | 58.57–173.34 |

</details>

---

## 🛠 Implementation Details

Every experiment in this benchmark shares a single recipe (internally designated *Protocol v4*), implemented in PyTorch with `timm` pretrained backbones and `albumentations` augmentation chains. The table below consolidates the complete training, calibration, auditing, and runtime configuration for both modalities.

### Unified Training & Evaluation Configuration

| Category | Configuration (Anterior-Segment) | Configuration (Retinal Fundus) |
| :--- | :--- | :--- |
| **Label Space** | 5 classes: Cataract, Conjunctivitis, Eyelid, Normal, Uveitis | 4 classes: Cataract, Diabetic Retinopathy, Glaucoma, Normal |
| **Image Input** | 224 × 224 px, RGB, ImageNet mean/std normalization (shared) | 224 × 224 px, RGB, ImageNet mean/std normalization (shared) |
| **Ensemble Strategy** | Top-3 backbone-diverse members (one best variant per architecture, chosen on validation split) blended via SLSQP-fitted weights (shared) | Top-3 backbone-diverse members (one best variant per architecture, chosen on validation split) blended via SLSQP-fitted weights (shared) |
| **Objective** | Class-balanced cross-entropy + label smoothing (ε = 0.1) + exact soft-target MixUp loss (shared) | Class-balanced cross-entropy + label smoothing (ε = 0.1) + exact soft-target MixUp loss (shared) |
| **Head Architecture** | Shared trunk → Linear(512) → BatchNorm1d → ReLU → Dropout(0.6) → Linear(num_classes) (shared) | Shared trunk → Linear(512) → BatchNorm1d → ReLU → Dropout(0.6) → Linear(num_classes) (shared) |
| **Optimization** | AdamW; per-family LR (CNN 5e-4, Swin 1e-4, ViT 5e-5); weight decay 0.01; gradient clipping 1.0 (shared) | AdamW; per-family LR (CNN 5e-4, Swin 1e-4, ViT 5e-5); weight decay 0.01; gradient clipping 1.0 (shared) |
| **LR Schedule** | 3-epoch linear warm-up (start factor 0.01) followed by cosine decay to η_min = 1e-6 (shared) | 3-epoch linear warm-up (start factor 0.01) followed by cosine decay to η_min = 1e-6 (shared) |
| **Training Budget** | 20 epochs max; early stop after 4 stagnant epochs (min Δ = 0.001); mini-batch 64 (shared) | 20 epochs max; early stop after 4 stagnant epochs (min Δ = 0.001); mini-batch 64 (shared) |
| **MixUp Setting** | α = 0.2, applied with p = 0.5; loss computed as λ·L(y_a) + (1−λ)·L(y_b) (shared) | α = 0.2, applied with p = 0.5; loss computed as λ·L(y_a) + (1−λ)·L(y_b) (shared) |
| **Geometric Augs** | Horizontal flip (p = 0.5); rotation ±20° (p = 0.7, constant black fill) (shared) | Horizontal flip (p = 0.5); rotation ±20° (p = 0.7, constant black fill) (shared) |
| **Photometric / Spatial Augs** | ColorJitter (brightness/contrast/saturation ±0.2, hue ±0.1; p = 0.6); CLAHE (p = 0.3); Elastic (α = 1, σ = 50; p = 0.1) (shared) | ColorJitter (brightness/contrast/saturation ±0.2, hue ±0.1; p = 0.6); CLAHE (p = 0.3); Elastic (α = 1, σ = 50; p = 0.1) (shared) |
| **Occlusion Aug** | CoarseDropout with 1–8 holes of 8–24 px (p = 0.5) (shared) | CoarseDropout with 1–8 holes of 8–24 px (p = 0.5) (shared) |
| **GCN Residual Path** | Adjacency A_ii = 1.0, A_ij = 0.05 (i ≠ j, row-normalized); learnable scalar gate γ initialized at 0.1 (shared) | Adjacency A_ii = 1.0, A_ij = 0.05 (i ≠ j, row-normalized); learnable scalar gate γ initialized at 0.1 (shared) |
| **Test-Time Augmentation** | 5 deterministic views: original, HFlip, Rotate(+10°), Rotate(−10°), HFlip+Rotate(+10°), all with black border (shared) | 5 deterministic views: original, HFlip, Rotate(+10°), Rotate(−10°), HFlip+Rotate(+10°), all with black border (shared) |
| **Leakage Screening** | MD5 exact match; pHash Hamming ≤ 2; frozen ResNet-50 cosine ≥ 0.97 (upper-tail cut) | MD5 exact match; pHash Hamming ≤ 2; frozen ResNet-50 cosine ≥ 0.97 (bimodal-valley cut) |
| **External Audits** | Independent 2-class cohort (Cataract, Uveitis; N = 185) | ODIR-5K with bilateral patient isolation and support ≥ 10; independent 3-camera RFMiD |
| **Statistics** | 1,000-sample bootstrap CIs; 2,000 paired permutations; 15-bin ECE; sample SD (ddof = 1); Benjamini-Hochberg FDR control | 1,000-sample bootstrap CIs; 2,000 paired permutations; 15-bin ECE; sample SD (ddof = 1); Benjamini-Hochberg FDR control |
| **Seeds** | Primary run = 42; multi-seed suite = [42, 123, 456, 789, 2024] (shared) | Primary run = 42; multi-seed suite = [42, 123, 456, 789, 2024] (shared) |
| **Runtime** | Tesla T4 (16 GB) GPU; Intel Xeon @ 2.00 GHz CPU with OMP_NUM_THREADS = 1 and torch threads = 1; PyTorch 2.14.1+cu130; timm 1.0.31; Albumentations 2.0.8 (shared) | Tesla T4 (16 GB) GPU; Intel Xeon @ 2.00 GHz CPU with OMP_NUM_THREADS = 1 and torch threads = 1; PyTorch 2.14.1+cu130; timm 1.0.31; Albumentations 2.0.8 (shared) |

---

## 💻 Environment & Hardware

- **GPU:** NVIDIA Tesla T4 (16 GB VRAM)
- **CPU:** Intel(R) Xeon(R) CPU @ 2.00GHz (`OMP_NUM_THREADS=1`, 1 PyTorch thread for CPU timing)
- **OS & Python:** Linux (Google Colab / Ubuntu 20.04+), Python 3.10+
- **Core Stack:** `torch==2.14.1+cu130`, `timm==1.0.31`, `albumentations==2.0.8`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `opencv-python-headless`, `pillow`, `imagehash`, `thop`, `kagglehub`, `tqdm`

---

## 🔧 Installation & Usage

### Option 1: Run Directly in Google Colab (Recommended)

1. Click any **Open in Colab** badge in the *Repository Contents* table above (ensure a T4 GPU runtime is selected).
2. Run the dependency installation and setup cell at the top of the notebook:

   ```python
   !pip install -q timm albumentations thop opencv-python-headless kagglehub imagehash
   !git clone https://github.com/Aliyar4061/MultieyenetV3.git
   %cd MultieyenetV3
   ```

3. Execute the main pipeline cell. Google Drive is mounted automatically for epoch-level auto-resume, and all public Kaggle datasets are fetched automatically via `kagglehub`.

### Option 2: Run Locally with Jupyter

```bash
git clone https://github.com/Aliyar4061/MultieyenetV3.git
cd MultieyenetV3
pip install torch torchvision timm albumentations thop opencv-python-headless kagglehub imagehash scikit-learn scipy numpy pandas matplotlib seaborn tqdm pillow jupyter
jupyter notebook
```

Open and run the notebooks in sequence for each modality (Phase 1 → Phase 2 → Phase 3).

---

## 📚 Citation & License

If you find this benchmark useful in your research, please cite:

```bibtex
@article{multieyenet2026,
  title   = {Backbone-Diverse Deep Learning Ensembles for Ocular Disease Classification: Parallel Two-Modality Benchmarking, Calibration, and Robustness Auditing},
  author  = {A. Z. Abdian, Z. Rahmati},
  journal = {Scientific Reports},
  year    = {2026},
  url     = {https://github.com/Aliyar4061/MultieyenetV3}
}
```

This repository is released under the [MIT License](LICENSE). Public datasets remain subject to their respective original licenses.
