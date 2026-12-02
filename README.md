# DCDSM

> **DCDSM: An effective method for deleterious synonymous mutations prediction with a dual-channel fusion network**

DCDSM is a deep learning model designed for **deleterious synonymous mutation prediction**.  
In this study, candidate deleterious synonymous mutations are identified based on the overlap between germline pathogenic mutations and somatic mutations in cancer, as well as their potentially shared molecular mechanisms.

To enhance the representation ability of DNA sequences, DCDSM integrates features from three large-scale DNA sequence pre-trained language models:

- **DNABERT**
- **HyenaDNA**
- **ChemicalBERT**

In addition, the model incorporates eight types of handcrafted features and processes them using a **dual-channel fusion network**. Based on this design, DCDSM employs **FT-Transformer with learnable periodic embeddings** to enhance nonlinear numerical feature representations and capture intra-channel feature dependencies, and then employs **bidirectional cross-attention and adaptive gating** to integrate complementary information from the two channels, thereby improving the prediction performance of deleterious synonymous mutations.

---

## 📁 Project Structure


```text
DCDSM/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
├── outputs/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── fusion.py
│   ├── losses.py
│   ├── model.py
│   ├── data_utils.py
│   ├── train.py
│   ├── evaluate.py
│   └── compat.py
└── scripts/
    ├── run_train.py
    └── run_evaluate.py
```

---

## 📊 Data

The `data/` directory is intended to contain the precomputed feature files required for model training and evaluation. Create this directory if it is missing.

The model uses four feature files:

- Handcrafted features for the training set: `train_lightGBM_threshold-1.csv`;
- Language-model features for the training set: `train_bert_lightGBM.csv`;
- Handcrafted features for test set I: `test_lightGBM_threshold.csv`;
- Language-model features for test set I: `test_bert_lightGBM_processed.csv`.

Each feature file must contain unique `sequence_id` values and finite numerical feature columns. The two channels must contain the same variant IDs. The handcrafted training and test files must contain `LABEL` (1 = deleterious, 0 = benign synonymous mutations); if the language-model file includes `LABEL`, the labels must agree. The test features must include the same feature columns as the training data. Use the filenames above or specify explicit paths. Feature extraction, imputation, LightGBM selection and gene-level dataset partitioning are performed separately. For external prediction, labels are optional.

---

## 🧠 Model

The `src/` and `scripts/` directories contain the core implementation of DCDSM:

| File | Description |
|---|---|
| `src/config.py` | Model configuration, paths, random seed, and training hyperparameters |
| `src/fusion.py` | Bidirectional cross-attention and adaptive gating module |
| `src/losses.py` | BCE + Tversky hybrid loss |
| `src/model.py` | Periodic embeddings, FT-Transformer encoders, fusion module, and classification head |
| `src/data_utils.py` | Data loading, sequence ID alignment, and normalization |
| `src/train.py` | Model training and 10-fold cross-validation |
| `src/evaluate.py` | Evaluation on the test set or an external dataset |
| `src/compat.py` | Checkpoint validation and legacy h5py compatibility utilities |
| `scripts/run_train.py` | Entry point for model training |
| `scripts/run_evaluate.py` | Entry point for model evaluation |

---

## ⚙️ Environment Setup

Create and activate a conda environment:

```bash
conda create -n dcdsm python=3.9
conda activate dcdsm
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

> The model uses `tf.keras.layers.MultiHeadAttention`. The pinned dependencies are a proposed environment (TensorFlow 2.15.1); use the original training versions for exact reproduction.

---

## 🚀 Usage

### Model Training

Run:

```bash
python scripts/run_train.py
```

The training script performs 10-fold stratified cross-validation, saves fold-specific model weights and prediction results, and evaluates the selected model on the test set.

The default output files are saved in the `outputs/` directory, including the selected model weights and matching scaler bundle. Use `--train-manual`, `--train-bert`, `--test-manual`, and `--test-bert` to override data paths.

### Evaluation on an External Test Set

Run:

```bash
python scripts/run_evaluate.py \
    --test-manual data/new_test_manual_features.csv \
    --test-bert data/new_test_language_model_features.csv \
    --weights outputs/best_model_ft_periodic_k16_s0.01_PLR_cross_attn_exp2.5.weights.h5 \
    --scalers outputs/best_model_ft_periodic_k16_s0.01_PLR_cross_attn_exp2.5_scalers.joblib \
    --output outputs/external_predictions.csv
```

If no arguments are provided, the script uses the default test files and matching default periodic FT-Transformer checkpoint and scaler bundle. For test set II, provide its own paired feature files and a distinct `--output` path to avoid overwriting previous predictions. If labels are absent, the script outputs predictions only.

---

## 📝 Notes

- The random seed is fixed at `42` for reproducibility.
- The classification threshold is fixed at `0.5` (scores greater than 0.5 are classified as deleterious).
- The normalization parameters are fitted on each training fold and should not be refitted on the validation or test set.
- Cross-validation is stratified by sample, not grouped by gene. Verify gene-disjoint training and independent test sets separately.
- The saved `.weights.h5` files contain model weights only; the model architecture must be reconstructed before loading the weights. Use the matching scaler bundle and only load trusted joblib files. Legacy model weights are incompatible.
- It is recommended to use the same TensorFlow and h5py versions as those used during model training.

---

## Citation

If you use DCDSM in your research, please cite the corresponding paper or repository: https://github.com/chengnlab-ahmu/DCDSM.
