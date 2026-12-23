# Hypernetwork-based Neural Decision Trees

Hypernetwork-based Neural Decision Trees (HNDT) generate an input-specific decision tree for each prediction. The active path through that tree provides a rule explaining the predicted class. This repository contains the classifiers, datasets, and scripts used in the classification benchmark.

## Installation

The code was tested with Python 3.11.14. From the repository root, create and activate the Conda environment.

```bash
conda env create -f env.yml
conda activate hndt
```

## Quickstart

### Train and predict

Run these cells from the repository root with the `hndt` environment active.
For the piecewise-linear embedding variant, use `HNDTNumEmbeddingMLPClassifier`.

```python
import sys
import data_utils

sys.path.append('./models/')
from hndt import HNDTClassifier, hndt_get_explanations

data_dict = data_utils.get_tabular_dataset('breast', random_state=42)
X_train, y_train = data_dict['X_train'], data_dict['y_train']
X_val, y_val = data_dict['X_val'], data_dict['y_val']
X_test, y_test = data_dict['X_test'], data_dict['y_test']
```

```python
from sklearn.metrics import classification_report

clf = HNDTClassifier(mlp_layers=2, learning_rate=0.01, batch_size=64)
clf.fit(X_train, y_train, X_val, y_val)
print(classification_report(y_test, clf.predict(X_test)))
```

### Explain a prediction

To print the rule for the first test sample, run the cell below.  `hndt_get_explanations` uses the training data to remove conditions whose split outcomes are constant for the generated tree. The example converts the retained thresholds back to the original feature units.

```python
x = X_test[:1].astype("float32")
prediction, _, cuts_by_row = hndt_get_explanations(clf, X_train, x)

scaler = data["scaler"]
numeric_positions = {idx: pos for pos, idx in enumerate(data["numeric_idx"])}
conditions = []

for feature_idx, cuts in cuts_by_row[0].items():
    name = data["feature_names"][feature_idx]
    cut = cuts[0]
    goes_right = x[0, feature_idx] > cut

    if feature_idx in numeric_positions:
        pos = numeric_positions[feature_idx]
        threshold = cut * scaler.scale_[pos] + scaler.mean_[pos]
        operator = ">" if goes_right else "<="
        conditions.append(f"{name} {operator} {threshold:.4g}")
    elif 0 <= cut < 1:
        feature, category = name.split("=", 1)
        operator = "=" if goes_right else "!="
        conditions.append(f"{feature} {operator} {category}")

print(f"Predicted class: {prediction[0]}")
print("Rule:", " AND ".join(conditions) or "(no conditions retained)")
```


## Running the experiments from scripts

The `scripts/` directory reproduces the classification benchmark and rule-similarity analysis non-interactively, one
script per method. They complement `main.ipynb` (which is for exploring data
loading, training, and explanation inference on a single model); the scripts
run the whole sweep over all 20 datasets.

The scripts come in two families, and the second depends on the first:

1. **`*_optuna_logloss.py`** — hyperparameter optimization and training. Each
   runs Optuna (up to 50 trials with a 9 h timeout), fits the best model, and writes a
   `{dataset}_nobb_-_-_{model}_metrics.0.p` file (plus a `_model.0.pt`
   checkpoint for the neural trees). **Run these first.**
2. **`*_decision_rules.py`** — rule extraction, stability, local precision,
   and local coverage evaluation. These **load** the metrics pickle produced in stage 1 and write a
   `{dataset}_nobb_-_-_{model}_rules.0.p` file. They will fail with
   `FileNotFoundError` if the corresponding stage-1 script hasn't run.

One cross-dependency is easy to miss: **`CDT_decision_rules` reads
`interpretable_metrics`**, so it depends on `INTERPRETABLE_optuna_logloss`, not
on a "CDT" training script. The other three rule scripts each consume their own
method's metrics:

| Rule script | Requires (stage 1) | Also needs |
| --- | --- | --- |
| `CDT_decision_rules` | `INTERPRETABLE_optuna_logloss` | — |
| `DNDT_decision_rules` | `DNDT_optuna_logloss` | — |
| `HNDT_decision_rules` | `HNDT_optuna_logloss` | — |
| `GRADTREE_decision_rules` | `GRADTREE_optuna_logloss` | `_model.0.pt` checkpoint |

### How to run

From the repository root, refresh any legacy caches as described below, then run:

```bash
python scripts/exp_classification_HNDT_optuna_logloss.py
```

Each script loops over the 20 datasets internally, so no dataset argument is
needed. Results are written to `results/` (created automatically) and cached
preprocessed data to `processed/` (already shipped with the repo).

### Output files

Written to `results/`, named `{dataset}_nobb_-_-_{model}_{kind}.0.p`:

- `_metrics` — Optuna study dataframe, best hyperparameters, and train/test
  predicted probabilities.
- `_rules` — extracted decision rules with stability, local precision, and
  local coverage scores.
- `_model.0.pt` — PyTorch state dictionaries for HNDT, DNDT, DTSemNet, IMN,
  GradTree, and GRANDE. Keep the matching metrics and processed dataset cache
  for hyperparameters, feature ordering, and the final scaler.
- `_model.0.pt.zip` — TabNet model archive written by `save_model`.
- The interpretable-methods metrics pickle also contains the fitted
  logistic regression, CART, and oblique-tree models.

To recompute a result, delete the corresponding file and re-run; stage-1
scripts skip datasets whose `_metrics` file already exists. Re-run affected
experiments after changing preprocessing or the tuning protocol; existing
results are not automatically invalidated. If rebuilding a processed cache,
also regenerate the matching metrics, checkpoints, and rule results.

### Baseline implementations

| Methods | Implementation |
| --- | --- |
| Logistic Regression, Cart Decision Tree, Random Forest | [scikit-learn](https://scikit-learn.org/) |
| obliQue Decision Tree | [treeple](https://docs.neurodata.io/treeple/dev/index.html) |
| XGBoost | [XGBoost](https://xgboost.readthedocs.io/) |
| CatBoost | [CatBoost](https://catboost.ai/) |
| Explainable Boosting Machine | [InterpretML](https://interpret.ml/docs/ebm.html) |
| Deep Neural Decision Tree | [DNDT](https://github.com/wOOL/DNDT) |
| GradTree and GRANDE | [GRANDE](https://github.com/s-marton/GRANDE/). GradTree uses one estimator, and GRANDE tunes between 50 and 500. |
| DOFEN | [DOFEN](https://github.com/Sinopac-Digital-Technology-Division/DOFEN) |
| DTSemNet | [DTSemNet](https://github.com/CPS-research-group/dtsemnet) |
| TabNet | [TabNet](https://github.com/dreamquark-ai/tabnet) |
| Interpretable Mesomorphic Networks | [IMN](https://github.com/ArlindKadra/IMN/) |
| TabPFN | [TabPFN](https://github.com/PriorLabs/tabpfn) |

## References

[1] Marton, S., et al. “GradTree: Learning Axis-Aligned Decision Trees with Gradient Descent.” AAAI, 2024.

[2] Hoffman, J., Roberts, D. A., and Yaida, S. “Robust Learning with Jacobian Regularization.” arXiv:1908.02729, 2019.

[3] Yang, Y., Garcia Morillo, I., and Hospedales, T. M. “Deep Neural Decision Trees.” arXiv:1806.06988, 2018.
