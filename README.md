MultiEyeNet: Backbone-Diverse Deep Learning Ensembles for Ocular Disease Classification

Parallel Two-Modality Benchmarking, Probabilistic Calibration, Deconfounded Factorial Ablation, Zero-Shot External Auditing, and Pixel-Space Robustness Analysis across Anterior-Segment and Retinal Fundus Imaging.

      

📑 Table of Contents

Overview & Structured Abstract

Key Contributions & Main Scientific Findings

End-to-End Experimental Pipeline

Datasets, Provenance, Licensing & Leakage Audit

Model Zoo & Single-Source Experimental Configuration

Comprehensive Benchmark Results

6.1 Primary Split, Calibration (+TS), 5-Seed & 5-Fold CV

6.2 Top-3 Ensemble Weights & 6-Paradigm Fusion Comparison

6.3 Deconfounded 5-Seed Factorial Ablation (SE, GCN & Head)

6.4 Per-Class Safety & Cost-Sensitive Monotonic OR-Override

6.5 Zero-Shot External Validation (Anterior, ODIR-5K & RFMiD)

6.6 Pixel-Space [0,1] Corruption Robustness & Retraining

6.7 Hardware-Explicit FP32 Complexity & GPU/CPU Latency

Repository Structure

Environment, Hardware & Installation

Step-by-Step Reproducibility Guide

Clinical Safety Disclaimer & Limitations

Citation & License

1. Overview & Structured Abstract

Background: Automated ophthalmic screening requires rigorous auditing far beyond single-split internal accuracy. MultiEyeNet is a parallel two-modality benchmarking and auditing framework evaluated independently across separate five-class anterior-segment ($N=2,297$) and four-class retinal fundus ($N=4,215$) cohorts—strictly in independent single-modality passes without joint multimodal fusion.

Methods: Following an automated leaf-folder provenance filter and three-stage deduplication (exact MD5 hashing, global 64-bit perceptual hashing with Hamming distance $\le 2$, and frozen ImageNet ResNet-50 embedding cosine similarity $\ge 0.97$ merged via Union-Find) with cluster-disjoint StratifiedGroupKFold splitting, eleven CNN and Vision Transformer configurations derived from five backbone families (DenseNet-121, EfficientNet-B2, ResNet-50, ViT-Base/16, and Swin-Tiny) were trained with architecture-specific AdamW learning rates, class-weighted label-smoothed cross-entropy ($\epsilon=0.1$), and exact soft-target MixUp ($\alpha=0.2$). Validation-ranked backbone-diverse Top-3 ensembles underwent deterministic five-view test-time augmentation (5x TTA), six-paradigm probability pooling, post-hoc Temperature Scaling (TS), five-seed and cluster-disjoint five-fold cross-validation, a 140-run five-seed deconfounded SE/GCN factorial ablation (160 paired $t$-tests), 11-shift pixel-space $[0,1]$ corruption retraining, unified Grad-CAM/t-SNE interpretability auditing, monotonic cost-sensitive safety overriding, hardware-explicit FP32 GPU/CPU latency profiling, and leakage-audited zero-shot external validation across three independent cohorts.

Core Findings:

Fair Cross-Family Optimization: Under per-family learning rates, ViT-Base/16 matched leading convolutional baselines (97.03% anterior; 94.04% fundus) and qualified for both validation-ranked Top-3 ensembles.

Primary & Cross-Validated Benchmarks: Top-3 SLSQP ensembles achieved 97.03% accuracy (Macro-AUC 0.9960; 5-fold pooled 96.91%) on anterior-segment photographs and 94.67% accuracy (Macro-AUC 0.9934; 5-fold pooled 94.38%) on fundus photographs, with no FDR-significant accuracy advantage over Uniform pooling or single models.

Deconfounded Factorial Ablation (160 Paired Tests): Across 140 five-seed runs, SE and GCN modules yielded zero Benjamini–Hochberg FDR-significant global gains (all FDR $p=1.0000$) in mutually exclusive single-label ocular tasks.

Calibration Dominance: Post-hoc Temperature Scaling was the sole primary-split and five-seed intervention yielding FDR-significant reliability gains, reducing SLSQP 15-bin ECE from 0.0891 → 0.0187 (anterior) and 0.0843 → 0.0258 (fundus; both FDR $p=0.0270$), and compressing pooled 5-fold ECE by 89.7% (anterior) and 79.1% (fundus).

Constructive Corruption Retraining: Pixel-space $[0,1]$ corruption-augmented retraining restored severe $56\text{ px}$ ($\times 0.25$) downsampling accuracy from 83.09% → 95.85% (anterior) and 62.38% → 93.57% (fundus; both FDR $p<0.0001$), and lifted fundus $\sigma=0.10$ Gaussian noise accuracy from 71.00% → 92.32%, without statistically significant clean-data degradation.

Barriers to Clinical Translation: Residual false-negative rates persisted for Conjunctivitis (10.91%), sight-threatening Uveitis (5.88%), and Glaucoma (9.46%, reduced to 7.43% via monotonic cost-sensitive overriding). Zero-shot external validation exposed severe absent-class spillover and dataset-source confounding (Anterior: 65.41% Full / 92.43% Masked; ODIR-5K: 47.44% Full / 50.83% Masked due to 100% internal Normal source overlap; RFMiD: 19.19% Full with 75.3% spillover / 75.19% Masked), visually corroborated by peripheral field-of-view Grad-CAM activations on internal Diabetic Retinopathy images. While Top-3 ensembles ran interactively on a Tesla T4 GPU (50.2–116.1 ms), single-threaded CPU latency (2.47–4.11 s under 5x TTA) confines unquantized deployment to GPU-assisted workstations or telemedicine servers.

2. Key Contributions & Main Scientific Findings

🔬 Parallel Two-Modality Benchmarking (Zero Joint Fusion): Completely decoupled curation, training, and single-modality inference passes for five-class anterior-segment and four-class retinal fundus classification.

🛡️ Three-Stage Leakage Mitigation Beyond MD5: Combines automated SMOTE/pre-augmented subfolder exclusion, exact MD5 hashing, global 64-bit pHash ($\le 2$), and frozen ResNet-50 embedding clustering ($\cos \ge 0.97$) with cluster-disjoint StratifiedGroupKFold—plus strict bilateral patient-level exclusion on ODIR-5K.

🧪 140-Run Deconfounded 5-Seed Factorial Ablation: Evaluates all 7 cells (Plain Linear, MLP-Only, +SE, +GCN-Fixed, +GCN-Learn, +SE+GCN-Fixed, +SE+GCN-Learn) across two CNN backbones per modality (SE = N/A explicitly enforced for Transformers) with 160 two-sided paired $t$-tests and global BH-FDR control.

⚖️ Six-Paradigm Fusion & Post-Hoc Calibration Suite: Head-to-head benchmarking of Hard Majority Voting, Uniform Linear, Log-Linear/Geometric (PoE), Entropy-Weighted Dynamic Fusion, L2 Meta-Stacking, and SLSQP Linear under both Combine-Then-Calibrate (+TS) and Calibrate-Then-Combine (Indiv-TS+SLSQP).

📊 Rigorous Paired Statistics (Zero CI-Overlap Heuristics): Exact/continuity-corrected McNemar's test with exact discordant counts $(b,c)$ and Haldane–Anscombe OR, 2,000-permutation paired Macro-OvR AUC test, 1,000-resample paired bootstrap for $\Delta\text{ECE}$, signed Cohen's $d$, 5-seed paired $t$-tests, 5-fold Wilcoxon signed-rank tests, and repeated-measures Friedman tests with BH-FDR adjustment.

🌪️ Constructive 11-Shift Pixel-Space Robustness: All perturbations applied strictly in float32 $[0,1]$ pixel space with explicit clipping prior to ImageNet normalization, evaluated pre- and post-corruption retraining on identical perturbation realizations.

🏥 Actionable Safety & Hardware-Explicit Profiling: Per-class 15-bin ECE, monotonic OR-override operating points for Uveitis, Glaucoma, and Diabetic Retinopathy, unified CNN/ViT Grad-CAM + t-SNE auditing, and reproducible FP32 Tesla T4 GPU vs. single-threaded Intel Xeon CPU latency profiling.

3. End-to-End Experimental Pipeline

flowchart TD
    A["Separate Internal Archives<br/>Anterior (5 cls, N=2,297) | Fundus (4 cls, N=4,215)"] --> B["Provenance Filter & 3-Stage Deduplication<br/>Non-SMOTE + MD5 + pHash (<=2) + ResNet-50 (cos>=0.97)"]
    B --> C["Cluster-Disjoint StratifiedGroupKFold (Seed=42)<br/>70/15/15 Primary Split & 5-Fold CV (Inner 70/10)"]
    C --> D["Fair Per-Family Training (AdamW, 20 ep, Exact MixUp)<br/>CNN: 5e-4 | Swin-T: 1e-4 | ViT-B/16: 5e-5"]
    D --> E1["11 Primary Configurations<br/>(5 Backbone Families)"]
    D --> E2["5-Seed 7-Cell CNN Ablation<br/>(140 Runs, 160 Paired Tests)"]
    E1 --> F["Validation-Ranked Top-3 Selection<br/>6 Fusion Paradigms + L-BFGS TempScale (T)"]
    F --> G1["Internal Test & 5-Fold OOF<br/>Deterministic 5x TTA & 1x"]
    F --> G2["11-Shift Pixel-Space [0,1] Robustness<br/>Pre vs. Post Corruption Retraining"]
    F --> G3["Zero-Shot External Validation<br/>Anterior (185) | ODIR-5K (3,069) | RFMiD (1,068)<br/>Full Argmax vs. Masked 2-Class"]
    F --> G4["Safety, Interpretability & Cost<br/>OR-Override | Grad-CAM/t-SNE | FP32 GPU/CPU"]

4. Datasets, Provenance, Licensing & Leakage Audit

All five public internal and external cohorts are automatically fetched via kagglehub (or downloadable directly from the verified links below). Strict single-label filtering is applied across all archives.

Role

Modality

Archive / Source

License / Citation

Raw

MD5

pHash

Bilateral / Other

Clean / Evaluated

Internal Clusters (Max)

Internal

Anterior (5 cls)

Kaggle Mirror / Mendeley Data V2 (10.17632/n9zp473wfw.2)

CC BY 4.0 (Bitto & Ahmed, 2024)

2,298

1

—

Non-SMOTE leaf filter

2,297 (1,600 / 360 / 337)

2,067 / 2,297 (max=8)

Internal

Fundus (4 cls)

Kaggle Compilation

ODbL-1.0

4,217

2

—

0 corrupted

4,215 (2,949 / 628 / 638)

3,889 / 4,215 (max=7)

External

Anterior (2 cls: Cat, Uve)

Kaggle Archive

No peer-reviewed paper / explicit tag

236

16

9

Balanced cap ($\le 100$/cls)

185 (100 Cat / 85 Uve)

Cross-cohort audited

External 1

Fundus (ODIR-5K)

Kaggle Mirror

Non-commercial (Li et al., 2021)

5,058

1,652

60

273 bilateral (1,046 pts); $<10$ excl.

3,069 (1,510 DR / 1,559 Norm)

Strict bilateral isolation

External 2

Fundus (RFMiD, 3-Cam)

Kaggle Mirror (10.3390/data6020014)

CC BY 4.0 (Pachade et al., 2021)

1,070

0

2

Pure single-label DR / Norm

1,068 (400 DR / 668 Norm)

0 MD5 overlap

Key Provenance Discovery (ODIR-5K Source Confounding): Exact cross-cohort MD5 matching revealed that 290/293 (99.0%) ODIR-5K Cataract, 277/284 (97.5%) ODIR-5K Glaucoma, and 1,074/1,074 (100.0%) of all internal Normal fundus images originated directly from ODIR-5K, whereas only 11/1,608 (0.68%) of ODIR-5K Diabetic Retinopathy images appeared internally. Neither internal archive supplies patient IDs or standardized clinical grading scales (LOCS III, ICDR/ETDRS, IOP/OCT); thus internal cluster-disjoint grouping mitigates near-duplicate/contralateral leakage without claiming absolute internal patient-level independence.

5. Model Zoo & Single-Source Experimental Configuration

5.1 Eleven Primary Candidate Configurations

ID

Backbone Family

Implementation Identifier

SE ($r=16$)

Residual GCN

Adjacency $A$

Peak LR (AdamW)

1

DenseNet-121

densenet121

Yes

Yes

Fixed

$5 \times 10^{-4}$

2

DenseNet-121 (no SE)

densenet121_no_se

No

Yes

Fixed

$5 \times 10^{-4}$

3

DenseNet-121 (no GCN)

densenet121_no_gcn

Yes

No

N/A

$5 \times 10^{-4}$

4

EfficientNet-B2

efficientnet_b2

Yes

Yes

Learnable

$5 \times 10^{-4}$

5

EfficientNet-B2 (no SE)

efficientnet_b2_no_se

No

Yes

Learnable

$5 \times 10^{-4}$

6

EfficientNet-B2 (no GCN)

efficientnet_b2_no_gcn

Yes

No

N/A

$5 \times 10^{-4}$

7

ResNet-50

resnet50

Yes

Yes

Learnable

$5 \times 10^{-4}$

8

ResNet-50 (no SE)

resnet50_no_se

No

Yes

Learnable

$5 \times 10^{-4}$

9

ResNet-50 (no GCN)

resnet50_no_gcn

Yes

No

N/A

$5 \times 10^{-4}$

10

ViT-Base/16

vit_base_patch16_224

N/A

Yes

Fixed

$5 \times 10^{-5}$

11

Swin-Tiny

swin_tiny_patch4_window7_224

N/A

Yes

Fixed

$1 \times 10^{-4}$

5.2 Unified Training, Augmentation & Evaluation Protocol (config.json)

Parameter

Exact Setting (Single Source of Truth)

Input Resolution

$224 \times 224$ RGB, ImageNet normalized ($\mu=[0.485,0.456,0.406]$, $\sigma=[0.229,0.224,0.225]$)

Classification Head

Shared 512-unit MLP (Linear(d,512) -> BN1d -> ReLU -> Dropout(0.6) -> Linear(512,C)) vs. Plain Linear in Ablation

Residual-Gated GCN

$A_{ii}=1.0$, $A_{ij}=0.05$ ($i \neq j$), row-normalized; $\mathbf{z}' = \mathbf{z} + \gamma\,\mathrm{ReLU}(\mathbf{A}_{\text{final}}\mathbf{z})$, learnable $\gamma_{\text{init}}=0.1$

Loss Function

Class-weighted Cross-Entropy (balanced train weights) with Label Smoothing ($\epsilon=0.1$) + Exact Soft-Target MixUp

Optimizer & Schedule

AdamW (weight_decay=0.01, grad_clip=1.0, AMP); 3-epoch linear warm-up ($0.01\eta$) + Cosine Annealing ($\eta_{\min}=10^{-6}$)

Epochs / Early Stopping / Batch

Max 20 epochs / patience 4 ($\Delta_{\min}=0.001$ on Val Loss) / batch_size=64

Training Augmentations

HorizontalFlip ($p=0.5$; no vertical flip), Rotate ($\pm 20^\circ$, $p=0.7$, black border), ColorJitter ($\pm 0.2$, hue $\pm 0.1$, $p=0.6$), CLAHE ($p=0.3$), ElasticTransform ($\alpha=1,\sigma=50,p=0.1$), CoarseDropout (1–8 holes, 8–24 px, $p=0.5$), MixUp ($\alpha=0.2, p=0.5$)

Deterministic 5x TTA

5 fixed views post-resize: Original, HFlip, Rotate($+10^\circ$), Rotate($-10^\circ$), HFlip+Rotate($+10^\circ$) (constant black border)

Post-Hoc Calibration

L-BFGS scalar Temperature Scaling $T \in [0.05, 20.0]$ fitted strictly on Val 5x TTA NLL

Random Seeds

Primary: 42 | 5-Seed Suite: [42, 123, 456, 789, 2024]

6. Comprehensive Benchmark Results

6.1 Primary Split, Calibration (+TS), 5-Seed & 5-Fold CV

Evaluation Regime (Deterministic 5x TTA)

Anterior-Segment ($N=2,297$)

Retinal Fundus ($N=4,215$)

Primary Split — Top-3 SLSQP Accuracy (95% CI)

97.03% (94.96–98.81)

94.67% (92.95–96.55)

Primary Split — Top-3 SLSQP Macro-AUC (95% CI)

0.9960 (0.9905–0.9995)

0.9934 (0.9902–0.9963)

Primary Split — Top-3 Uniform+TS Accuracy

96.74% (ECE: 0.0169)

95.45% (ECE: 0.0281)

Primary Split — Best Individual Model Acc

densenet121: 97.33% | vit_b16: 97.03%

densenet121_no_se: 94.51% | vit_b16: 94.04%

Calibration Gain — SLSQP ECE (Raw → +TS)

0.0891 → 0.0187 ($T=0.57$, FDR $p=0.0270$)

0.0843 → 0.0258 ($T=0.57$, FDR $p=0.0270$)

5-Seed Mean ± SD — SLSQP+TS

96.68 ± 0.64% | AUC 0.9930 | ECE 0.0201 (FDR $p=0.0049$)

94.51 ± 0.37% | AUC 0.9937 | ECE 0.0219 (FDR $p=0.0071$)

5-Seed Mean ± SD — Uniform+TS

97.21 ± 0.34% | AUC 0.9960 | ECE 0.0170

94.70 ± 0.43% | AUC 0.9938 | ECE 0.0244

5-Fold Cluster-Disjoint CV — Pooled OOF (SLSQP)

96.91% (Mean 96.92 ± 0.63%) | ECE 0.0884 → 0.0091 (-89.7%)

94.38% (Mean 94.37 ± 0.59%) | ECE 0.0718 → 0.0150 (-79.1%)

5-Fold Cluster-Disjoint CV — Pooled OOF (Uniform)

96.87% (AUC 0.9972) | ECE 0.0091

94.59% (Mean 94.59 ± 0.28%) | ECE 0.0134

6.2 Top-3 Ensemble Weights & 6-Paradigm Fusion Comparison

Modality

Validation-Ranked Top-3 Members (Val Acc / Val Loss)

Fitted SLSQP Weights (Val 5x TTA)

Best Calibrated Fusion Method (Primary / 5-Seed ECE)

Anterior

1. densenet121_no_se (98.61% / 0.4851)<br/>2. efficientnet_b2 (97.50% / 0.5186)<br/>3. vit_base_patch16_224 (97.22% / 0.5190)

0.2214<br/>0.0000<br/>0.7786

Primary: Log-Linear+TS (0.0139)<br/>5-Seed: Entropy-W+TS (0.0158) / Uniform+TS (0.0170)

Fundus

1. resnet50_no_se (94.90% / 0.4728)<br/>2. densenet121_no_gcn (94.59% / 0.4645)<br/>3. vit_base_patch16_224 (94.43% / 0.4549)

0.0162<br/>0.5153<br/>0.4685

Primary: Meta-Stacking (0.0169) / Indiv-TS+SLSQP (0.0199)<br/>5-Seed: Indiv-TS+SLSQP (0.0189) / Meta-Stacking (0.0196)

Paired statistical takeaway: Neither SLSQP vs. Val-Top Single (Anterior McNemar $p=0.5000$, Fundus $p=0.3323$) nor SLSQP+TS vs. Uniform+TS reached BH-FDR significance in accuracy. Because unconstrained SLSQP on finite validation splits can drive one member's weight to zero or near-zero, Uniform Linear + Temperature Scaling provides a simpler, lower-variance, and statistically equivalent alternative.

6.3 Deconfounded 5-Seed Factorial Ablation (SE, GCN & Head)

Across 140 five-seed runs (7 variants × 5 seeds × 2 CNN backbones × 2 modalities) and 160 two-sided paired $t$-tests, zero contrasts survived global BH-FDR adjustment (all FDR $p = 1.0000$):

Modality

Backbone

Plain Linear Acc (%)

Best Variant Acc (%)

Raw ECE Range

Calibrated (+TS) ECE Range

FDR-Significant Contrasts

Anterior

DenseNet-121

96.62 ± 0.65

+SE+GCN (Learn $A$): 96.91 ± 0.40

0.1115–0.1215

0.0165–0.0199

0 / 40 (all FDR $p=1.0000$)

Anterior

EfficientNet-B2

95.07 ± 1.86

+GCN-Fixed Only: 96.56 ± 0.65

0.0982–0.1155

0.0208–0.0238

0 / 40 (all FDR $p=1.0000$)

Fundus

DenseNet-121

93.45 ± 1.08

+GCN-Fixed Only: 93.92 ± 0.52

0.0703–0.0801

0.0213–0.0276

0 / 40 (all FDR $p=1.0000$)

Fundus

ResNet-50

94.42 ± 0.24

Plain Linear: 94.42 ± 0.24

0.0707–0.0787

0.0204–0.0249

0 / 40 (all FDR $p=1.0000$)

6.4 Per-Class Safety & Cost-Sensitive Monotonic OR-Override

Modality

High-Risk / Notable Class

Support

Default Argmax Sens / FNR / Spec

Monotonic OR-Override ($\tau$, Val $\ge 95\%$)

Per-Class ECE

Anterior

Normal

97

100.00% / 0.00% / 100.00% (0 missed pathology→Normal)

—

0.0371

Anterior

Conjunctivitis

55

89.09% / 10.91% / 99.29%

—

0.0417

Anterior

Uveitis

34

94.12% / 5.88% / 98.68%

$\tau=0.2338$: Sens 94.12% / FNR 5.88% / Spec 98.02%

0.0498

Fundus

Diabetic Retinopathy

167

100.00% / 0.00% / 100.00%

Retained Argmax (Val Sens $\ge 95\%$ met)

0.0467

Fundus

Glaucoma

148

90.54% / 9.46% / 96.53% (70.6% of fundus errors on Glauc–Norm)

$\tau=0.3823$: Sens 92.57% / FNR 7.43% / Spec 96.12%

0.0436

6.5 Zero-Shot External Validation (Anterior, ODIR-5K & RFMiD)

External Cohort ($N$)

Protocol (5x TTA)

Exact Correct

Accuracy (95% CI)

BalAcc (%)

Specificity (%)

AUC

ECE

Key Diagnostic Finding

Anterior External (185)

Full 5-Class Argmax

121 / 185

65.41% (58.92–72.43)

64.12

94.88

0.9294

0.1013

55/185 (29.7%) absent-class spillover

Anterior External (185)

Masked 2-Class

171 / 185

92.43% (88.11–95.68)

92.29

94.00

0.9692

0.0720

Strong Cat vs. Uve relative discrimination

ODIR-5K Isolated (3,069)

Full 4-Class Argmax

1,456 / 3,069

47.44% (45.71–49.37)

46.70

52.55

0.5366

0.3616

2,888 Normal preds; 180 absent-class preds

ODIR-5K Isolated (3,069)

Masked 2-Class

1,560 / 3,069

50.83% (49.17–52.69)

50.03

100.00

0.5349

0.4620

Source confounding (1,509/1,510 DR → Norm)

RFMiD 3-Camera (1,068)

Full 4-Class Argmax

205 / 1,068

19.19% (16.67–21.72)

15.34

92.62

0.5842

0.5189

75.3% spillover (682 Glauc, 122 Cat, 0 DR)

RFMiD 3-Camera (1,068)

Masked 2-Class

803 / 1,068

75.19% (72.57–77.72)

73.19

81.14

0.7629

0.1551

Genuine cross-camera DR signal (65.25% DR Sens)

6.6 Pixel-Space [0,1] Corruption Robustness & Retraining

All 11 perturbations were injected strictly in float32 $[0,1]$ pixel space with explicit clipping prior to ImageNet normalization (1x single-pass; clean Baseline Pre matches Top-3 SLSQP 1x exactly):

Perturbation (Single-Pass 1x)

Anterior Pre → Post Acc

Anterior Pre → Post ECE

Anterior FDR $p$

Fundus Pre → Post Acc

Fundus Pre → Post ECE

Fundus FDR $p$

Baseline (Clean)

96.74% → 96.74%

0.0955 → 0.1086

1.0000

94.67% → 94.36%

0.0764 → 0.0625

0.8318

Gaussian Noise ($\sigma=0.01$)

96.74% → 96.74%

0.0902 → 0.1039

1.0000

94.98% → 94.67%

0.0808 → 0.0681

0.8318

Gaussian Noise ($\sigma=0.05$)

96.14% → 96.44%

0.2463 → 0.1179

1.0000

88.40% → 94.04%

0.0984 → 0.0728

<0.0001

Gaussian Noise ($\sigma=0.10$)

94.07% → 94.36%

0.2433 → 0.1273

1.0000

71.00% → 92.32%

0.0870 → 0.0886

<0.0001

Gaussian Blur ($k=5$)

95.55% → 96.44%

0.1038 → 0.1110

1.0000

81.35% → 94.83%

0.0437 → 0.0708

<0.0001

Resolution ($\times 0.5$, 112 px)

96.44% → 96.74%

0.0935 → 0.1098

1.0000

87.15% → 94.51%

0.0699 → 0.0628

<0.0001

Resolution ($\times 0.25$, 56 px)

83.09% → 95.85% (+12.76 pp)

0.0948 → 0.1174

<0.0001

62.38% → 93.57% (+31.19 pp)

0.1564 → 0.0745

<0.0001

6.7 Hardware-Explicit FP32 Complexity & GPU/CPU Latency

Measured in FP32 on NVIDIA Tesla T4 (16 GB VRAM) and Intel(R) Xeon(R) CPU @ 2.00GHz (OMP_NUM_THREADS=1, 1 PyTorch thread; median of 100 GPU / 20 CPU passes after warm-up; FLOPs via thop):

Modality

Configuration

Params (M)

FLOPs (G)

Tesla T4 GPU (ms)

Xeon CPU 1-Thread (ms)

Anterior

densenet121_no_se (BS=1)

7.48

5.67

18.24

115.40

Anterior

efficientnet_b2 (BS=1)

8.67

1.32

18.16

58.57

Anterior

vit_base_patch16_224 (BS=1)

86.20

33.70

14.83

438.19

Anterior

Top-3 (1x, BS=1) | Top-3 (5x TTA, Batched BS=5)

102.35

40.68 | 203.41

51.23 | 90.10

612.16 | 2,467.67

Fundus

resnet50_no_se (BS=1)

24.56

8.27

8.87

173.34

Fundus

densenet121_no_gcn (BS=1)

7.61

5.67

23.33

156.59

Fundus

vit_base_patch16_224 (BS=1)

86.20

33.70

17.97

488.62

Fundus

Top-3 (1x, BS=1) | Top-3 (5x TTA, Batched BS=5)

118.37

47.63 | 238.15

50.17 | 116.10

818.54 | 4,110.71

7. Repository Structure

MultieyenetV3/
├── README.md                                   # Complete documentation & benchmark summary
├── requirements.txt                            # Pinned core Python dependencies
├── scripts/
│   ├── anterior_phase1_pass1.py                # Pass 1 (Anterior): Dedup, 11 models, 6-fusion+TS, Ext, 11-shift, 5-seed, XAI, Latency
│   ├── anterior_phase2_pass2.py                # Pass 2 (Anterior): 5-seed 7-cell deconfounded SE/GCN factorial ablation
│   ├── anterior_phase3_pass3.py                # Pass 3 (Anterior): Cluster-disjoint 5-fold CV (inner 70/10 split)
│   ├── fundus_phase1_pass1.py                  # Pass 1 (Fundus): Dedup, 11 models, 6-fusion+TS, ODIR-5K+RFMiD, 11-shift, 5-seed, XAI
│   ├── fundus_phase2_pass2.py                  # Pass 2 (Fundus): 5-seed 7-cell deconfounded SE/GCN factorial ablation
│   ├── fundus_phase3_pass3.py                  # Pass 3 (Fundus): Cluster-disjoint 5-fold CV (inner 70/10 split)
│   └── generate_updated_distribution_figures.py# Publication-grade 300-DPI class distribution figures
├── artifacts/                                  # Reproducibility logs, split indices & LaTeX outputs (where archived)
│   ├── anterior/                               # config.json, split_indices.json, dedup logs, latex_tables/
│   └── fundus/                                 # config.json, split_indices.json, dedup logs, latex_tables/
└── supplementary/                              # LaTeX source / assets for Supplementary Information (Figs. S1–S23)

Note on Binary Checkpoints: Large FP32 binary checkpoints (.pth / .pt, >100 MB per ViT-Base/16 file and tens of gigabytes across >200 multi-seed, ablation, and cross-validation runs) are omitted due to GitHub file-size limits. Full deterministic reproducibility is supported via the archived source scripts, fixed random seeds (42, 123, 456, 789, 2024), single-source configuration, and cluster-disjoint split indices.

8. Environment, Hardware & Installation

Tested Benchmark Environment

GPU: NVIDIA Tesla T4 (16 GB VRAM, CUDA 13.0 / PyTorch 2.14.1+cu130)

CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (OMP_NUM_THREADS=1, 1 PyTorch thread for deterministic CPU timing)

Core Libraries: torch, torchvision, timm==1.0.31, albumentations==2.0.8, scikit-learn, scipy, numpy, pandas, matplotlib, seaborn, opencv-python-headless, pillow, imagehash, thop, kagglehub, tqdm

Local Installation

git clone https://github.com/Aliyar4061/MultieyenetV3.git
cd MultieyenetV3
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install torch torchvision timm albumentations thop opencv-python-headless kagglehub imagehash scikit-learn scipy numpy pandas matplotlib seaborn tqdm pillow

Google Colab Setup (Recommended — Built-In Auto-Resume)

All Pass 1, Pass 2, and Pass 3 scripts include automatic Google Drive mounting, epoch-level auto-resume, atomic Drive-staged I/O, and anti-deadlock DataLoader guards. Run in a GPU-enabled Colab cell:

!pip install -q timm albumentations thop opencv-python-headless kagglehub imagehash

Kaggle Dataset Access

Datasets are downloaded automatically via kagglehub. Ensure your Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY) are configured if prompted.

9. Step-by-Step Reproducibility Guide

Each modality executes through three modular, auto-resuming phases sharing the exact same cluster-disjoint split (protocol_version = "q1_exact_mixup_v4_dedup097"):

Anterior-Segment Pipeline (5 Classes)

# Phase 1: 3-stage dedup, 11 primary models, Top-3 SLSQP + 6-paradigm fusion + TS,
#          external validation (N=185), 11-shift corruption retraining, 5-seed suite, Grad-CAM/t-SNE & latency
python scripts/anterior_phase1_pass1.py

# Phase 2: 5-seed deconfounded 7-cell factorial ablation (DenseNet-121 & EfficientNet-B2; 70 runs)
python scripts/anterior_phase2_pass2.py

# Phase 3: Cluster-disjoint 5-fold cross-validation (2,067 clusters; inner 70/10 Train/Val split)
python scripts/anterior_phase3_pass3.py

Retinal Fundus Pipeline (4 Classes)

# Phase 1: 3-stage dedup, 11 primary models, Top-3 SLSQP + 6-paradigm fusion + TS,
#          bilateral ODIR-5K (N=3,069) + 3-camera RFMiD (N=1,068), 11-shift retraining, 5-seed, XAI & latency
python scripts/fundus_phase1_pass1.py

# Phase 2: 5-seed deconfounded 7-cell factorial ablation (DenseNet-121 & ResNet-50; 70 runs)
python scripts/fundus_phase2_pass2.py

# Phase 3: Cluster-disjoint 5-fold cross-validation (3,889 clusters; inner 70/10 Train/Val split)
python scripts/fundus_phase3_pass3.py

Regenerating Audited Class Distribution Figures

python scripts/generate_updated_distribution_figures.py

Automatic Cache Reuse: When Phase 2 runs inside the Phase 1 output directory, bit-identical Stage 1 (seed=42) and 5-seed (seeds 123, 456, 789, 2024) probability caches are automatically verified and reused without redundant retraining. If a Google Colab session disconnects, simply re-run the same script to resume seamlessly from the last saved checkpoint.

10. Clinical Safety Disclaimer & Limitations

⚠️ RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS: The models, operating thresholds, and evaluation pipelines in this repository are transparent, calibrated research baselines and are not clinically deployable diagnostic tools.

Key limitations documented in our manuscript:

No Joint Multimodal Fusion: Anterior and fundus datasets originate from distinct cohorts with disjoint taxonomies and are evaluated strictly in separate single-modality passes.

Retrospective Public Archive Constraints: Internal repositories lack patient identifiers, demographics, camera metadata, inter-rater agreement metrics, and standardized grading scales (LOCS III, ICDR/ETDRS, IOP/OCT/visual fields). Single-label filtering excludes real-world comorbidities.

Shortcut Learning & Spillover: Zero-shot external audits proved severe ODIR-5K source confounding and up to 75.3% absent-class spillover on RFMiD; internal Grad-CAM overlays on Diabetic Retinopathy further revealed peripheral field-of-view border activations.

Deployment Hardware Boundary: Unquantized ViT-Base/16 ensembles under 5x TTA require 2.47–4.11 s on single-threaded CPU; CPU-only edge screening requires standalone CNNs (58.6–173.3 ms), INT8 quantization, or knowledge distillation.

Prospective clinical translation requires source-balanced multi-center cohorts with verified patient-level splits, multi-label comorbidity modeling, open-set out-of-distribution rejection with explicit domain adaptation, and prospective ophthalmologist-in-the-loop trials under decision-curve net-benefit analysis.

11. Citation & License

If you use this benchmarking protocol, code, or findings in your research, please cite:

@article{multieyenet2026,
  title   = {Backbone-Diverse Deep Learning Ensembles for Ocular Disease Classification: Parallel Two-Modality Benchmarking, Calibration, and Robustness Auditing},
  author  = {Authors},
  journal = {Scientific Reports (Under Review)},
  year    = {2026},
  url     = {https://github.com/Aliyar4061/MultieyenetV3}
}

License

This project's source code is released under the MIT License (see LICENSE). All public ophthalmic datasets remain governed by their respective original licenses (CC BY 4.0, ODbL-1.0, and ODIR-5K non-commercial research terms).
