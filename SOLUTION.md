# SMILES-2026 Hallucination Detection Solution

## Reproducibility

### Environment

The repository is self-contained and uses the official `solution.py` entrypoint.
No changes to the fixed infrastructure files are required.

Tested development environment:

- Python 3.11
- `torch 2.10.0`
- `transformers 5.8.0`
- `scikit-learn 1.8.0`
- `numpy 2.4.3`
- `pandas 2.3.3`

The model used by the official pipeline is `Qwen/Qwen2.5-0.5B` from Hugging Face.
The first run downloads model files to the local Hugging Face cache.

### Exact commands

```bash
git clone https://github.com/ahdr3w/SMILES-2026-Hallucination-Detection.git
cd SMILES-2026-Hallucination-Detection

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python solution.py
```

This command produces:

- `results.json`
- `predictions.csv`

### Important implementation details

- The fixed `solution.py` script is used unchanged.
- Only the allowed student files were modified:
  - `aggregation.py`
  - `probe.py`
  - `splitting.py`
- The current implementation keeps `USE_GEOMETRIC = False` in `solution.py`, so the final run uses the learned aggregation features without the optional extra handcrafted block.
- Evaluation is performed with stratified 5-fold splitting and an internal validation split inside each fold for threshold tuning.

## Final Solution Description

### Modified components

#### 1. `aggregation.py`

I replaced the baseline “last token of the final layer” representation with a multi-layer, multi-pooling representation.

Final aggregation strategy:

- Select several informative layers from the upper half of the model, including the final layer, near-final layers, and one middle layer.
- For each selected layer, extract multiple pooled summaries:
  - last valid token
  - mean over the last response tail window
  - max over the same tail window
  - mean over the entire valid sequence
- Add a few scalar statistics:
  - mean token norm
  - token norm standard deviation
  - inter-layer representation drift measured by cosine change between adjacent selected layers
  - valid sequence length and tail-window size

Why this helped:

- Hallucination cues are often not localized in a single token.
- The response tail can contain confidence-like signals, hedging patterns, or unstable activations.
- Combining several upper layers is more robust than trusting only the final hidden state.

#### 2. `probe.py`

Instead of a small neural MLP, I used a more stable classical probe:

- `StandardScaler`
- `PCA` dimensionality reduction
- `LogisticRegression` with `class_weight="balanced"`
- validation-based threshold tuning for F1

Why I chose this:

- The dataset is small: 689 labeled examples.
- The aggregated feature vector is high-dimensional.
- On small datasets, a linear probabilistic classifier over normalized and compressed features is usually more stable than a lightly tuned MLP.
- Logistic regression also gives calibrated probabilities for AUROC and threshold tuning.

#### 3. `splitting.py`

I changed the default single split to stratified 5-fold cross-validation with a separate validation subset inside each fold.

Why this helped:

- The dataset is class-imbalanced.
- A single split can produce noisy estimates.
- Cross-validation provides a more stable estimate of probe quality and gives a clean validation set for threshold selection.

### Main design choices

The strongest design choice was to keep the solution simple and robust:

- richer aggregation instead of more complex modeling
- linear probe instead of deep probe
- stronger evaluation protocol instead of a single lucky split

This is a good fit for a small labeled dataset and frozen hidden-state features.

## Experiments And Failed Attempts

### 1. Single last-token representation

This is the repository baseline and the simplest possible probe input.
I discarded it because it is too brittle: it assumes the hallucination signal is concentrated in the final token representation.

### 2. Small MLP probe

A shallow MLP is easy to implement, but on a dataset of this size it is easy to overfit high-dimensional hidden-state features.
I replaced it with PCA + logistic regression because that configuration is typically more stable and easier to tune.

### 3. Heavy geometric feature engineering as the default path

I implemented optional geometric/statistical features but did not make them part of the default final pipeline because:

- the official script currently runs with `USE_GEOMETRIC = False`
- the main aggregation block already captures much of the useful structure
- keeping the final path simpler improves reproducibility and reduces the chance of introducing brittle handcrafted behavior

### 4. Single train/val/test split

I discarded the single-split setup because the dataset is small and imbalanced, so the reported score depends too much on one partition.
Using stratified 5-fold evaluation is more defensible.

## Notes

If the full run is executed on CPU, feature extraction can take substantial time because `solution.py` computes hidden states for the full labeled set and the full competition test set with `Qwen/Qwen2.5-0.5B`.
A GPU is preferable but not required by the repository itself.
