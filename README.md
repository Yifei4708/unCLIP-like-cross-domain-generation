# unCLIP-like Cross-Domain Generation

ECE 685D final project: learn a shared representation of handwritten digits
(MNIST) and photographed house numbers (SVHN), then generate images across domains
while preserving digit identity.

## Project Status

| Stage | Status | Work completed or remaining |
| --- | --- | --- |
| 1. Data preparation | Complete | Fixed seed 2026, saved train/validation/test splits and same-digit pairs, and verified checksums for the saved artifacts. |
| 2. Contrastive encoders | Training complete | Trained the 64-dimensional MNIST and SVHN encoders for 30,000 optimizer updates and exported frozen weights. Standalone embedding evaluation remains. |
| 3. Domain decoders | Complete | Trained D1 and D2 for both domains, evaluated them with fixed test images, and reviewed the reconstruction, variation, swap, training-curve, and KL figures. |
| 4. Cross-domain priors and evaluation | Complete | Trained P1 and P2 priors (seeds 2026 & 2027) in both directions, compared P0, P1, P2, and Oracle across D1/D2, generated fixed grids and failure cases, and ran the multi-positive encoder ablation. |
| 5. Final report | Pending | Integrate the encoder, decoder, and cross-domain results, including fixed examples and failure cases. |

## 1. Data Preparation

### Datasets and Splits

Datasets are downloaded using `torchvision`.

- **MNIST:** grayscale handwritten digits, 28 × 28 pixels.
- **SVHN:** RGB house-number images, 32 × 32 pixels.
- SVHN's **extra set is excluded**.
- A uniformly random 10% of each official training set is held out for
  validation, using a fixed seed.
- Validation size is rounded up with `ceil(0.1 * N)`.
- Splits are **not stratified**.
- Official test sets remain separate.

| Dataset | Original Training | Project Training | Validation | Test |
|---|---:|---:|---:|---:|
| MNIST | 60,000 | 54,000 | 6,000 | 10,000 |
| SVHN | 73,257 | 65,931 | 7,326 | 26,032 |

Training data is used to fit models. Validation data is used for permitted
hyperparameter selection. Test data is reserved for final evaluation.

The baseline contrastive encoders follow the fixed 30,000-update recipe,
rather than validation-based early stopping.

### Image Preprocessing

| Setting | MNIST | SVHN |
|---|---|---|
| Input shape | `1 × 28 × 28` | `3 × 32 × 32` |
| Pixel range | `[0, 1]` | `[0, 1]` |
| Color | Grayscale | RGB |
| Resizing | None | None |

Torchvision converts SVHN's original label `10` into digit label `0`.

### Same-Digit Pair Construction

MNIST and SVHN do not contain naturally corresponding images.

Within each split:

1. Pair every MNIST image with **20 distinct random SVHN images of the same digit**.
2. Pair every SVHN image with **20 distinct random MNIST images of the same digit**.
3. Concatenate both lists, keeping duplicate pairs between directions.

| Split | MNIST Images | SVHN Images | Pair Rows |
|---|---:|---:|---:|
| Training | 54,000 | 65,931 | 2,398,620 |
| Validation | 6,000 | 7,326 | 266,520 |
| Test | 10,000 | 26,032 | 720,640 |

Each pair row has the format:

```python
[mnist_index, svhn_index]
```

Indices refer to the **original torchvision datasets**, not positions within a
`Subset`.

- Training and validation indices address the official training datasets.
- Test indices address the official test datasets.
- No pairs cross split boundaries.

### Saved Files

Prepared files are stored in:

```text
data/indices/seed_2026/
```

| File | Contents |
|---|---|
| `mnist_splits.npz` | MNIST indices under `train`, `val`, and `test` |
| `svhn_splits.npz` | SVHN indices under `train`, `val`, and `test` |
| `{domain}_labels.npz` | Original labels under `train` and `test` |
| `pairs_train.npy` | Training pairs |
| `pairs_val.npy` | Validation pairs |
| `pairs_test.npy` | Test pairs |
| `{domain}_prompts.npy` | Shape `(10, 10)`: 10 training prompts per digit |
| `{domain}_evaluation.npy` | 1,000 fixed test-image indices per domain |
| `{domain}_figures.npy` | Shape `(10, 10)`: 10 fixed test images per digit |
| `dataset_preview.png` | Fixed examples from both domains |
| `manifest.json` | Seeds, counts, package versions, policies, and SHA-256 checksums |

For prompt and figure arrays, the row number corresponds to the digit.

Figure examples are selected before training to avoid choosing only attractive
generated results.

### Reproducibility and Checks

The master seed is **2026**. Separate derived random streams are saved for:

- MNIST and SVHN splits.
- Training, validation, and test pairing.
- Prompt selection.
- Evaluation selection.
- Figure selection.

Preparation checks include:

- Complete coverage and no overlap between training and validation.
- Correct split membership for pairs.
- Matching digit labels in every pair.
- Exactly 20 distinct partners per source image in each pairing direction.

The completed local preparation contains `manifest.json`, and all **14 saved
artifact checksums passed verification**.

Reuse these saved index files across teammates and machines. Matching seeds
alone do not guarantee identical results across different package versions.

### Label Restrictions

Digit labels may be used only to:

- Construct same-digit pairs.
- Train evaluation judges.
- Fit evaluation probes.

Do not train encoders, decoders, or priors with digit-classification losses or
gradients from judges or probes.

### Running Data Preparation

Example setup using Conda:

```bash
conda create -n unclip python=3.12 -y
conda activate unclip

python -m pip install -r requirements.txt
python prepare_data.py --seed 2026
python -m pip freeze > requirements-lock.txt
```

Raw datasets are downloaded into `data/raw/`.

The script refuses to overwrite an existing index folder. If preparation is
interrupted, preserve the incomplete folder under another name before retrying.

If preparation has already completed, reuse the saved indices instead of
generating another split.

To package the indices for Colab:

```bash
zip -r seed_2026.zip data/indices/seed_2026
```

This ZIP contains indices and metadata, not the actual MNIST/SVHN images.

## 2. Contrastive Encoder Training

### Goal

Train two encoders to map MNIST and SVHN images into a shared embedding space.

A handwritten digit and a house-number image of the same digit should receive
similar embeddings, despite differences in appearance.

### Required Architectures

#### MNIST Encoder

```text
Input: 1 × 28 × 28
Flatten: 784
Linear: 784 → 512
ReLU
Linear: 512 → 256
ReLU
Linear: 256 → 64
L2 normalization
```

#### SVHN Encoder

Four convolutional blocks, each using:

```text
Conv2d → BatchNorm → ReLU
```

| Block | Channels | Spatial Size |
|---|---|---|
| 1 | 3 → 32 | 32 → 16 |
| 2 | 32 → 64 | 16 → 8 |
| 3 | 64 → 128 | 8 → 4 |
| 4 | 128 → 256 | 4 → 2 |

Every convolution uses:

- Kernel size: `4 × 4`
- Stride: `2`
- Padding: `1`

The final feature map is flattened and projected:

```text
256 × 2 × 2 → 1024 → Linear → 64 → L2 normalization
```

### Required Training Parameters

| Parameter | Required Value |
|---|---|
| Optimizer | Adam |
| Learning rate | `0.001` |
| Batch size | `256` pairs |
| Embedding dimension | `64` |
| Output normalization | L2 normalization |
| Loss | Symmetric InfoNCE |
| Initial temperature | `0.07`, learnable |
| Positive examples | Matching pairs on the batch diagonal only |
| Training length | `30,000` successful optimizer updates |
| After training | Freeze both encoders |

**30,000 updates means 30,000 batch-level optimizer steps, not 30,000 epochs.**

Other images of the same digit within a batch remain negatives for this required
baseline. Using all same-digit examples as positives is a later ablation.

### Implementation Defaults

These are implementation choices rather than additional course requirements.

| Setting | Default |
|---|---|
| Data seed | `2026` |
| Encoder training seed | `2026` |
| Precision | Float32; mixed precision disabled |
| Checkpoint interval | Every `500` updates and at the final update |
| Console logging | Every `100` updates and the first update |
| Batch order | Shuffled epochs |
| Incomplete final batch | Dropped |
| Learning-rate scheduler | None |
| Adam weight decay | `0` |
| Adam betas | `(0.9, 0.999)` |
| Adam epsilon | `1e-8` |

### Contrastive Loss

For a batch of paired embeddings:

```python
logits = (e_mnist @ e_svhn.T) / temperature
targets = torch.arange(batch_size, device=device)

loss = (
    cross_entropy(logits, targets)
    + cross_entropy(logits.T, targets)
) / 2
```

The similarity matrix has shape `256 × 256`.

- Rows classify the matching SVHN image for each MNIST image.
- Columns classify the matching MNIST image for each SVHN image.
- Targets represent pair positions, not digit labels.

The loss need not approach zero because several images within a batch may share
the same digit.

Only training pairs are used for encoder optimization.

### Colab Workflow

1. Open [the Step 2 Colab notebook](unclip_colab_training_step2_encoder.ipynb).
2. Select a GPU runtime and confirm CUDA availability.
3. Mount Google Drive.
4. Upload and extract `unclip-colab-code.zip`.
5. Upload or restore the completed `seed_2026` index files.
6. Verify manifest checksums.
7. Download raw images to Colab's local storage.
8. Run the separate 10-update smoke test.
9. Run the full 30,000-update training.

The code bundle contains:

```text
prepare_data.py
train_embedding.py
requirements.txt
```

Keep Colab's provided CUDA-enabled PyTorch installation. Record its environment
separately in `requirements-gpu-lock.txt`; do not install the Mac environment
lock file on Colab.

### Training Commands

After extracting the code bundle, run from its working folder.

Smoke test:

```bash
python train_embedding.py \
  --output smoke_run \
  --steps 10 \
  --save-every 10 \
  --resume
```

Full baseline:

```bash
python -u train_embedding.py \
  --data-root data \
  --data-seed 2026 \
  --seed 2026 \
  --output /content/drive/MyDrive/unclip_project/runs/embedding_seed_2026 \
  --steps 30000 \
  --save-every 500 \
  --resume
```

The smoke test uses a separate output folder and does not count toward the
reported baseline training.

### Checkpoints and Outputs

| File | Purpose |
|---|---|
| `latest.pt` | Model, optimizer, completed update, batch state, RNG states, and loss history |
| `frozen_encoders.pt` | Final encoder weights and configuration, written at 30,000 updates |
| `config.json` | Seeds, training settings, data fingerprint, and runtime information |
| `loss.json` | Per-update loss and temperature |
| `training_loss.png` | Training-loss curve |
| `requirements-gpu-lock.txt` | Packages installed in the Colab environment |

Checkpoints preserve:

- Model and optimizer states.
- Completed optimizer-update count.
- Batch permutation and current position.
- Python and NumPy random states.
- PyTorch CPU and CUDA random states.

After a disconnect, restore the code and data indices, then rerun the full
training command with `--resume`.

Keep the same code, data, and environment when resuming. Different hardware or
package versions can still affect numerical reproducibility.

Store checkpoints in Google Drive because Colab's local runtime storage is
temporary. Load only trusted project checkpoints.

### Recorded Training Status

The saved notebook reports:

```text
Completed updates: 30000
Final encoder artifact: True
```

This confirms completion reported by the notebook. Embedding quality still
needs to be measured using the required evaluation metrics.

## 3. Decoder Training and Evaluation

Both domain decoders use the frozen Step 2 encoders. D1 is deterministic and
was trained once per domain (seed 2026). D2 is a conditional VAE with a
16-dimensional latent and was trained twice per domain (seeds 2026 and 2027).
Decoder evaluation used 1,000 fixed test images per domain and eight
standard-normal samples per image for the diversity and digit-retention tests.

| Metric | MNIST D1 | MNIST D2 | SVHN D1 | SVHN D2 |
| --- | ---: | ---: | ---: | ---: |
| Reconstruction loss (D2 uses the posterior mean) | 142.30 | 80.27 ± 2.66 | 130.20 | 21.29 ± 1.34 |
| Judge-measured digit retention | 95.50% | 96.92% ± 0.19 pp | 72.90% | 81.33% ± 0.17 pp |
| Pixel standard deviation across prior samples | 0 | 0.1055 ± 0.0008 | 0 | 0.1486 ± 0.0068 |

D2 values are means ± sample standard deviations across two training seeds.
Reconstruction loss uses pixel-summed binary cross-entropy for MNIST and
pixel-summed squared error for SVHN, so compare losses within each domain.
D2 posterior reconstructions use a latent inferred from the target image, and
D2 has more trainable parameters than D1.

The judges reached **99.32%** on real MNIST test images and **89.70%** on real
SVHN test images. Their accuracy provides context for the retention scores,
which were measured in **same-domain** generation. Fixed grids show sharper
MNIST strokes and changes in SVHN brightness and color, alongside SVHN blur
and occasional digit errors. The latent carries some digit information as well
as appearance, especially on MNIST.

- [Decoder training and evaluation script](step3.py)
- [Evaluation notebook with figures, tables, and limitations](unclip_step3_decoders_evaluation.ipynb)
- [Saved decoder outputs](step3_decoders_v1) and [results archive](step3_results.tar.gz)

## 4. Cross-Domain Priors and Evaluation

Cross-domain priors `P1` (deterministic MLP) and `P2` (conditional VAE with 16-D latent) were trained in both directions (`MNIST → SVHN` and `SVHN → MNIST`) across seeds `2026` and `2027` using `pairs_train.npy` with validation early stopping on `pairs_val.npy`. All methods (`P0`, `P1`, `P2`, and paired-target `Oracle`) were evaluated on the 1,000 fixed test images (`{domain}_evaluation.npy`, 8 samples/image), including `D2 (z=0)` runs to separate variation from the prior from variation from the decoder latent `z`.

| Direction | Decoder | Prior | Digit Retention | Sample Diversity (std) |
| --- | --- | --- | --- | --- |
| MNIST → SVHN | D1 | P0 | 7.90% | 0.0000 |
| MNIST → SVHN | D1 | P1 | 94.15% ± 5.30 pp | 0.0000 |
| MNIST → SVHN | D1 | P2 | 96.19% ± 2.42 pp | 0.0018 ± 0.0002 |
| MNIST → SVHN | D1 | Oracle | 69.40% | 0.0000 |
| MNIST → SVHN | D2 | P0 | 59.84% | 0.1484 |
| MNIST → SVHN | D2 | P1 | 90.84% ± 0.08 pp | 0.1521 ± 0.0000 |
| MNIST → SVHN | D2 | P2 | 90.43% ± 0.04 pp | 0.1528 ± 0.0000 |
| MNIST → SVHN | D2 | Oracle | 79.03% | 0.1517 |
| MNIST → SVHN | D2 (z=0) | P1 | 87.70% ± 0.14 pp | 0.0000 ± 0.0000 |
| MNIST → SVHN | D2 (z=0) | P2 | 87.48% ± 0.12 pp | 0.0001 ± 0.0000 |
| SVHN → MNIST | D1 | P0 | 17.90% | 0.0000 |
| SVHN → MNIST | D1 | P1 | 90.10% ± 0.00 pp | 0.0000 |
| SVHN → MNIST | D1 | P2 | 90.03% ± 0.04 pp | 0.0086 ± 0.0019 |
| SVHN → MNIST | D1 | Oracle | 96.80% | 0.0000 |
| SVHN → MNIST | D2 | P0 | 87.96% | 0.0988 |
| SVHN → MNIST | D2 | P1 | 89.20% ± 0.09 pp | 0.1009 ± 0.0003 |
| SVHN → MNIST | D2 | P2 | 89.22% ± 0.15 pp | 0.1016 ± 0.0000 |
| SVHN → MNIST | D2 | Oracle | 97.28% | 0.1012 |
| SVHN → MNIST | D2 (z=0) | P1 | 90.25% ± 0.35 pp | 0.0000 ± 0.0000 |
| SVHN → MNIST | D2 (z=0) | P2 | 90.26% ± 0.04 pp | 0.0041 ± 0.0000 |

### Multi-Positive Encoder Ablation (30,000 Updates)

In the required baseline, only the matching pair on the batch diagonal is treated as positive, while other pairs in the 256-example batch that share the same digit label act as false negatives. Retraining the 64-dimensional encoders for 30,000 updates with a symmetric multi-positive InfoNCE objective—treating all same-digit pairs within each batch as positives—improves cross-domain retrieval `precision@10` and linear digit probe accuracy across both domains:

| Metric | Diagonal Baseline | Multi-Positive Ablation |
| --- | --- | --- |
| Cross-domain `precision@10` (MNIST → SVHN) | 0.8542 | 0.9023 |
| Cross-domain `precision@10` (SVHN → MNIST) | 0.8413 | 0.8502 |
| MNIST digit linear probe accuracy (test) | 98.14% (C=0.01) | 98.24% (C=1.0) |
| SVHN digit linear probe accuracy (test) | 89.77% (C=0.1) | 91.18% (C=10.0) |
| MNIST style leakage mean $R^2$ (ink, slant, width) | 0.3265 (α=1.0) | 0.3358 (α=0.1) |
| SVHN style leakage mean $R^2$ (brightness, contrast, R, G, B) | 0.0968 (α=0.1) | 0.0485 (α=1.0) |

- **Effect on alignment & digit probes:** Removing within-batch same-digit false negatives increases `precision@10` by **+4.81 pp** on `MNIST → SVHN` (`0.8542 → 0.9023`) and **+0.89 pp** on `SVHN → MNIST` (`0.8413 → 0.8502`), while boosting test digit linear probe accuracy on SVHN by **+1.41 pp** (`89.77% → 91.18%`) and on MNIST (`98.14% → 98.24%`).
- **Effect on style leakage:** On SVHN, pulling diverse house-number crops of the same digit together cuts style leakage mean $R^2$ in half (`0.0968 → 0.0485`, driven by drops in brightness and RGB channel $R^2$), whereas MNIST style leakage stays roughly unchanged (`0.3265 → 0.3358`, with lower slant $R^2$ `0.1896 → 0.0975` offset by higher stroke width $R^2$ `0.4840 → 0.5415` due to digit-shape correlations with width).

### Exact Section 5.5 Cross-Domain Generation Metrics (4 Samples / Image, 1,000 Fixed Test Images)

Using the exact Section 5.3 priors (`P1`: deterministic 2×256 MLP, **98,880** trainable params; `P2`: stochastic 2×256 Gaussian-NLL MLP, **115,328** trainable params; trained for up to 5,000 steps, batch 256, seeds `2026` & `2027`) with `D2` (`seed 2026`):

- **Embedding Geometry (Test Set):** Mean $\cos(e_M, e_S)$ on test pairs = **0.7575**; random pairs = **0.1357**; $\|\bar{e}_M - \bar{e}_S\|_2$ = **0.1701**.
- **Real Target Style Spread Baseline (4 random same-digit test images):** MNIST = **0.6499**; SVHN = **0.9242**.

| Direction | Decoder | Prior | Coherence | Style Spread | Real Target Spread | Style Leak (Raw) | Style Leak (Within-Digit) | Mean $\cos(\hat{e}, e_{\text{tgt}})$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST → SVHN | D2 (z~N) | P0 | 59.78% | 0.6978 | 0.9242 | 0.0143 | 0.0221 | 0.7556 |
| MNIST → SVHN | D2 (z~N) | P1 | 90.41% | 0.7091 | 0.9242 | 0.0087 | 0.0196 | 0.8772 |
| MNIST → SVHN | D2 (z~N) | P2 | 88.75% | 0.7165 | 0.9242 | 0.0210 | 0.0199 | 0.8542 |
| MNIST → SVHN | D2 (z~N) | Oracle | 78.95% | 0.7078 | 0.9242 | 0.0111 | 0.0215 | 1.0000 |
| MNIST → SVHN | D2 (z=0) | P1 | 87.40% | 0.0000 | 0.9242 | 0.2553 | 0.0246 | 0.8772 |
| MNIST → SVHN | D2 (z=0) | P2 | 69.78% | 0.0131 | 0.9242 | 0.2476 | 0.0172 | 0.8544 |
| SVHN → MNIST | D2 (z~N) | P0 | 87.90% | 0.6352 | 0.6499 | 0.0135 | 0.0229 | 0.7603 |
| SVHN → MNIST | D2 (z~N) | P1 | 89.25% | 0.6148 | 0.6499 | 0.0103 | 0.0165 | 0.9083 |
| SVHN → MNIST | D2 (z~N) | P2 | 88.79% | 0.6325 | 0.6499 | 0.0167 | 0.0292 | 0.8796 |
| SVHN → MNIST | D2 (z~N) | Oracle | 97.20% | 0.6150 | 0.6499 | 0.0101 | 0.0188 | 1.0000 |
| SVHN → MNIST | D2 (z=0) | P1 | 90.55% | 0.0000 | 0.6499 | 0.0090 | 0.0185 | 0.9083 |
| SVHN → MNIST | D2 (z=0) | P2 | 90.34% | 0.0433 | 0.6499 | 0.0103 | 0.0228 | 0.8800 |

## Reproducing Every Table and Figure

### Fixed Seeds & Saved Index Files
- **Master data seed:** `2026` — all splits, pairs, prompts, 1,000-image evaluation sets, and fixed figure indices are saved and SHA-256 verified in [`data/indices/seed_2026/`](data/indices/seed_2026/) (`manifest.json`). Do not regenerate splits.
- **Model training seeds:**
  - Contrastive encoders (`train_embedding.py`) & Multi-positive ablation: seed `2026` (30,000 updates, 1,306,401 params).
  - Judges (`judge_seed_2026`) & Deterministic decoders (`D1_seed_2026`): seed `2026` (D1 params: 297,569 MNIST / 298,595 SVHN).
  - Conditional VAE decoders (`D2`): seeds `2026` and `2027` (D2 params: 884,161 MNIST / 1,092,195 SVHN).
  - Cross-domain priors (`P1`, `P2`): seeds `2026` and `2027` (P1: 98,880 params; P2 Gaussian-NLL: 115,328 params).

### Step-by-Step Reproduction Map
| Stage / Deliverable | Command / Notebook Cell | Saved Output Artifacts |
| --- | --- | --- |
| **Step 1:** Data splits, pairs, prompts, fixed figure indices | Pre-generated via `python prepare_data.py --seed 2026` (verified via `manifest.json`) | `data/indices/seed_2026/*` |
| **Step 2:** Contrastive encoders & standalone embedding evaluation | `python train_embedding.py --data-root data --data-seed 2026 --seed 2026 --steps 30000 --output <dir>` + `unclip_colab_training_step2_encoder.ipynb` | `training_loss.png`, `embedding_metrics.csv` |
| **Step 3:** Decoders (`D1`, `D2`), Judges, reconstructions, variations, 10×10 swap grids, KL & `z`-probes | `python step3.py --indices data/indices/seed_2026 --raw data/raw --encoder-run <dir> --cache /content/step3_cache --output step3_decoders_v1 all` | `step3_decoders_v1/*` |
| **Step 4:** Cross-domain priors (`P0`, `P1`, `P2`, `Oracle`), `D2 (z=0)`, embedding geometry, style leakage | `unclip_colab_step4_priors_evaluation.ipynb` (Cells 5–7 & Cell `[7]`) | `step4_results/exact_section55_generation_metrics.csv`, `cross_domain_metrics.csv`, `d2_z0_metrics.csv`, `grid_gen_*.png`, `failures_*.png` |
| **Step 5:** 11-point SLERP + judge probability curves (5 fixed pairs), 5×5 style transfer, multi-positive ablation probes | `unclip_colab_step4_priors_evaluation.ipynb` (Cells 8 & `[2]`) | `step4_results/slerp_11pt_probs_*.png`, `style_transfer_5x5_*.png`, `ablation_probe_comparison.csv` |

- [Step 4 Colab notebook](unclip_colab_step4_priors_evaluation.ipynb)
  
## 5. Progress & Remaining Work

### Evaluate the frozen embeddings

- [X] Measure full-test cross-domain precision@10 in both directions.
- [X] Report prompt-based digit classification accuracy.
- [X] Fit digit logistic-regression probes and style ridge-regression probes
  on frozen embeddings, select settings on validation data, and report
  held-out test scores.

### Train and evaluate cross-domain priors

- [X] Run the P0 baseline by feeding source embeddings directly to target
  decoders. Use paired target embeddings for the oracle comparison.
- [X] Train P1 (deterministic) and P2 (stochastic) in both directions,
  MNIST → SVHN and SVHN → MNIST, using seeds 2026 and 2027.
- [X] Compare P0, P1, P2, and the oracle on the fixed test examples. Report
  judge-measured digit retention and sample diversity by direction, with
  per-seed scores and summaries for repeated runs.
- [X] Produce bidirectional generation, interpolation, and style-transfer
  grids. Run the same-digit multi-positive encoder ablation against the
  diagonal-positive baseline and report the comparison separately.

### Finish the report

- [ ] Combine the embedding, decoder, and prior results. Include the
  real-test judge accuracies, fixed figures, representative failures,
  and the limitations of the comparisons.
- [ ] Record the configurations, seeds, and commands needed to reproduce the
  new results.
- [] Add the D2 (z = 0) rows for P1 and P2 to the table in Section 4 of README.md so all generation metrics are documented.

## 6. GitHub Storage

Commit:

- Source code and notebooks.
- Dependency descriptions.
- Saved split, pair, prompt, evaluation, and figure indices.
- Manifests and relevant result summaries.

Do not commit:

- Raw MNIST/SVHN datasets.
- Virtual environments.
- Model checkpoints.

The `seed_2026.zip` file is optional because it duplicates the index folder.

Suggested `.gitignore`:

```gitignore
.venv/
.venv*/
__pycache__/
.DS_Store
data/raw/
*.pt
*.pth
seed_2026.zip
```
