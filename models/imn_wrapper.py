
import argparse
from copy import deepcopy
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

from imn_model import Classifier
from imn_utils import augment_data


@dataclass
class EvaluationResult:
    metrics: Dict[str, float]
    feature_importance: Optional[np.ndarray] = None


class _NumEmbeddingInput(torch.nn.Module):
    """Embed numerical columns, append other columns, and project to the backbone."""

    def __init__(self, nr_features, hidden_size, indices, bins, d_embedding,
                 activation, version):
        super().__init__()
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings

        remaining = [i for i in range(nr_features) if i not in set(indices)]
        self.register_buffer('numeric_indices', torch.tensor(indices, dtype=torch.long))
        self.register_buffer('remaining_indices', torch.tensor(remaining, dtype=torch.long))
        self.embeddings = PiecewiseLinearEmbeddings(
            [b.clone() for b in bins], d_embedding,
            activation=activation, version=version,
        )
        self.linear = torch.nn.Linear(len(indices) * d_embedding + len(remaining), hidden_size)

    def forward(self, x):
        z = self.embeddings(x.index_select(1, self.numeric_indices)).flatten(1)
        if self.remaining_indices.numel():
            z = torch.cat((z, x.index_select(1, self.remaining_indices)), dim=1)
        return self.linear(z)


class IMNClassifier(BaseEstimator, ClassifierMixin):
    """
    Sklearn-like wrapper around the repository's `model.Classifier`.

    Assumes:
      - X is already preprocessed as a NumPy array (float32 recommended).
      - y is a NumPy array.

    Adds:
      - Early stopping with `patience` (optionally uses a provided validation set
        or an internal split from the training data).
      - Optional RTDL piecewise-linear numerical embeddings: set num_emb_dim=12
        to enable them for either backbone. None preserves the original model.
        Requires rtdl_num_embeddings only when embeddings are used.

    Numerical embedding options (same conventions as HNDT):
      - num_emb_n_bins: maximum bins per feature (default 48).
      - num_emb_binning: 'quantile', 'uniform', or supervised 'tree'.
      - num_emb_activation / num_emb_version: RTDL ReLU flag / 'A' or 'B'.
      - num_emb_tree_kwargs: tree options; random_state defaults to seed.
      - num_emb_indices: numerical columns; defaults to non-categorical columns.
      - num_emb_bins: optional fixed edges in num_emb_indices order, overriding
        automatic fitting. Supply edges fitted on training data only.

    Automatic bins use only the training partition, after any validation split.
    Constant numerical columns and categorical columns pass through unchanged.
    Bin edges are fixed; embeddings and the backbone are trained jointly.
    IMN's generated linear model and feature impacts retain the original inputs.
    """

    def __init__(
        self,
        # model choice
        interpretable: bool = True,   # True -> 'inn' (HyperNet), False -> 'tabresnet'
        # architecture
        nr_blocks: int = 2,
        hidden_size: int = 64,
        dropout_rate: float = 0.25,
        # optimization
        nr_epochs: int = 500,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        weight_decay: float = 0.01,
        weight_norm: float = 0.0,
        augmentation_probability: float = 0.0,
        scheduler_t_mult: int = 2,
        nr_restarts: int = 2,
        # early stopping
        patience: Optional[int] = 30,   # None disables early stopping
        min_delta: float = 0.0,
        val_split: float = 0.1,           # used only if X_val/y_val not provided
        # misc
        seed: int = 42,
        device: Optional[str] = None,     # 'cuda' / 'cpu' / None -> auto
        output_directory: str = "./output_imn",
        disable_wandb: bool = True,
        verbose: bool = False,
        mode: str = "classification",     # 'classification' or 'regression'
        # numerical embeddings (disabled by default)
        num_emb_dim: Optional[int] = None,
        num_emb_n_bins: int = 48,
        num_emb_binning: str = "quantile",
        num_emb_version: str = "B",
        num_emb_activation: bool = False,
        num_emb_tree_kwargs: Optional[Dict] = None,
        num_emb_bins=None,
        num_emb_indices=None,
    ):
        self.interpretable = interpretable
        self.nr_blocks = nr_blocks
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate

        self.nr_epochs = nr_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.weight_norm = weight_norm
        self.augmentation_probability = augmentation_probability
        self.scheduler_t_mult = scheduler_t_mult
        self.nr_restarts = nr_restarts

        self.patience = patience
        self.min_delta = min_delta
        self.val_split = val_split

        self.seed = seed
        self.device = device
        self.output_directory = output_directory
        self.disable_wandb = disable_wandb
        self.verbose = verbose
        self.mode = mode
        self.num_emb_dim = num_emb_dim
        self.num_emb_n_bins = num_emb_n_bins
        self.num_emb_binning = num_emb_binning
        self.num_emb_version = num_emb_version
        self.num_emb_activation = num_emb_activation
        self.num_emb_tree_kwargs = num_emb_tree_kwargs
        self.num_emb_bins = num_emb_bins
        self.num_emb_indices = num_emb_indices

        self.model_: Optional[Classifier] = None
        self.is_fitted_: bool = False
        self.nr_classes_: Optional[int] = None

    def _prepare_numerical_embeddings(self, X_train, y_train):
        if self.num_emb_dim is None:
            return
        for name, value, minimum in [('num_emb_dim', self.num_emb_dim, 1),
                                     ('num_emb_n_bins', self.num_emb_n_bins, 2)]:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if self.num_emb_binning not in ('quantile', 'uniform', 'tree'):
            raise ValueError("num_emb_binning must be 'quantile', 'uniform', or 'tree'")
        if self.num_emb_version not in ('A', 'B'):
            raise ValueError("num_emb_version must be 'A' or 'B'")
        if not isinstance(self.num_emb_activation, bool):
            raise ValueError('num_emb_activation must be a bool')
        if self.num_emb_tree_kwargs is not None and self.num_emb_binning != 'tree':
            raise ValueError("num_emb_tree_kwargs requires num_emb_binning='tree'")

        X = np.asarray(X_train, dtype=np.float32)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError('X_train must be a nonempty finite 2-D matrix')
        indices = list(self.model_.numerical_features if self.num_emb_indices is None
                       else self.num_emb_indices)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or
               i < 0 or i >= X.shape[1] for i in indices) or len(set(indices)) != len(indices):
            raise ValueError('num_emb_indices must be unique valid column indices')
        indices = [int(i) for i in indices]

        if self.num_emb_bins is not None:
            if len(self.num_emb_bins) != len(indices):
                raise ValueError('num_emb_bins must have one edge vector per numerical column')
            bins = [torch.as_tensor(b, dtype=torch.float32).detach().cpu().clone()
                    for b in self.num_emb_bins]
            for b in bins:
                if b.ndim != 1 or b.numel() < 2 or not torch.isfinite(b).all() or not (b.diff() > 0).all():
                    raise ValueError('Each edge vector must be finite, strictly increasing, and have >= 2 edges')
        else:
            indices = [i for i in indices if np.unique(X[:, i]).size > 1]
            bins = []
            if indices:
                from rtdl_num_embeddings import compute_bins

                values = torch.from_numpy(X[:, indices].copy())
                n_bins = min(int(self.num_emb_n_bins), max(2, len(X) - 1))
                if self.num_emb_binning == 'uniform':
                    bins = [torch.linspace(values[:, j].min(), values[:, j].max(),
                                           int(self.num_emb_n_bins) + 1).unique()
                            for j in range(len(indices))]
                elif len(X) == 2:
                    bins = [values[:, j].sort().values for j in range(len(indices))]
                elif self.num_emb_binning == 'tree':
                    tree_kwargs = dict(self.num_emb_tree_kwargs or {})
                    tree_kwargs.setdefault('random_state', self.seed)
                    bins = compute_bins(values, n_bins=n_bins, tree_kwargs=tree_kwargs,
                                        y=torch.as_tensor(np.asarray(y_train)),
                                        regression=self.mode == 'regression', verbose=bool(self.verbose))
                else:
                    bins = compute_bins(values, n_bins=n_bins)

        self.num_emb_indices_ = indices
        self.num_emb_bins_ = [b.detach().cpu().clone() for b in bins]
        if indices:
            # Both TabResNet and HyperNet call input_layer only on the backbone
            # branch. HyperNet keeps its raw input for the generated linear model.
            model = self.model_.model
            model.input_layer = _NumEmbeddingInput(
                model.nr_features, model.hidden_size, indices, bins,
                int(self.num_emb_dim), self.num_emb_activation, self.num_emb_version,
            ).to(device=model.input_layer.weight.device, dtype=model.input_layer.weight.dtype)

    def _make_args(self) -> argparse.Namespace:
        # These are the fields `model.Classifier` uses inside fit()
        return argparse.Namespace(
            nr_epochs=int(self.nr_epochs),
            batch_size=int(self.batch_size),
            learning_rate=float(self.learning_rate),
            augmentation_probability=float(self.augmentation_probability),
            weight_decay=float(self.weight_decay),
            scheduler_t_mult=int(self.scheduler_t_mult),
            nr_restarts=int(self.nr_restarts),
            weight_norm=float(self.weight_norm),
            dropout_rate=float(self.dropout_rate),
            nr_blocks=int(self.nr_blocks),
            hidden_size=int(self.hidden_size),
            interpretable=bool(self.interpretable),
            seed=int(self.seed),
            mode=str(self.mode),
            disable_wandb=bool(self.disable_wandb),
        )

    def _resolve_device(self) -> torch.device:
        if self.device is None:
            return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        return torch.device(self.device)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        categorical_indicator: Optional[Union[List[bool], np.ndarray]] = None,
        attribute_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ):
        """
        Fit the model with optional early stopping.

        Parameters
        ----------
        X, y : np.ndarray
            Preprocessed data.
        categorical_indicator : list[bool] or np.ndarray
            Boolean mask of categorical features (required by repo model).
        attribute_names : list[str]
            Feature names (used by interpretable model).
        X_val, y_val : np.ndarray, optional
            If provided, early stopping monitors validation loss on this set.
            If not provided and `patience` is set, an internal split is used.
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if categorical_indicator is None:
            # Default: assume all numeric
            categorical_indicator = np.zeros(X.shape[1], dtype=bool)
        categorical_indicator = np.asarray(categorical_indicator).tolist()

        if attribute_names is None:
            attribute_names = [f"f{i}" for i in range(X.shape[1])]

        # Determine classes (classification) or regression
        unique_vals = np.unique(y)
        if self.mode == "classification":
            nr_classes = int(len(unique_vals))
            # repo expects nr_classes==1 for binary, else multiclass count
            nr_classes_for_repo = nr_classes if nr_classes > 2 else 1
        else:
            nr_classes = 1
            nr_classes_for_repo = 1

        self.nr_classes_ = nr_classes

        dev = self._resolve_device()
        args = self._make_args()

        network_configuration = {
            "nr_features": int(X.shape[1]) if X.ndim > 1 else 1,
            "nr_classes": int(nr_classes_for_repo),
            "nr_blocks": int(self.nr_blocks),
            "hidden_size": int(self.hidden_size),
            "dropout_rate": float(self.dropout_rate),
        }

        model_name = "inn" if self.interpretable else "tabresnet"

        os.makedirs(self.output_directory, exist_ok=True)

        self.model_ = Classifier(
            network_configuration=network_configuration,
            args=args,
            categorical_indicator=categorical_indicator,
            attribute_names=attribute_names,
            model_name=model_name,
            device=dev,
            output_directory=self.output_directory,
            disable_wandb=self.disable_wandb,
        )

        # If early stopping enabled but no val set, split from training
        rng = np.random.default_rng(self.seed)
        if self.patience is not None and (X_val is None or y_val is None):
            if not (0.0 < float(self.val_split) < 1.0):
                raise ValueError("val_split must be in (0, 1) when using early stopping without X_val/y_val.")
            n = X.shape[0]
            idx = rng.permutation(n)
            n_val = max(1, int(round(n * float(self.val_split))))
            val_idx = idx[:n_val]
            tr_idx = idx[n_val:]
            if tr_idx.size == 0:
                tr_idx = idx
                val_idx = idx[:0]
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_val, y_val = (X[val_idx], y[val_idx]) if val_idx.size > 0 else (None, None)
        else:
            X_tr, y_tr = X, y

        self._fit_with_optional_early_stopping(X_tr, y_tr, X_val, y_val)

        self.is_fitted_ = True
        return self

    def _fit_with_optional_early_stopping(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
    ) -> None:
        assert self.model_ is not None

        # Fit on the final training partition and register all embedding
        # parameters before constructing the optimizer.
        self._prepare_numerical_embeddings(X_tr, y_tr)

        m = self.model_
        args = m.args

        # Prepare tensors
        X_train = torch.tensor(X_tr).float().to(m.dev)
        y_train = torch.tensor(y_tr).to(m.dev)
        if m.mode == "classification":
            y_train = y_train.float() if m.nr_classes == 2 else y_train.long()
        else:
            y_train = y_train.float()

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_train, y_train),
            batch_size=args.batch_size,
            shuffle=True,
        )

        # Validation tensors/loader (no augmentation)
        val_loader = None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            Xv = torch.tensor(X_val).float().to(m.dev)
            yv = torch.tensor(y_val).to(m.dev)
            if m.mode == "classification":
                yv = yv.float() if m.nr_classes == 2 else yv.long()
            else:
                yv = yv.float()
            val_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(Xv, yv),
                batch_size=args.batch_size,
                shuffle=False,
            )

        # Scheduler setup (same as repo)
        T_0: int = max(
            ((args.nr_epochs * len(train_loader)) * (args.scheduler_t_mult - 1)) //
            (args.scheduler_t_mult ** args.nr_restarts - 1),
            1,
        )

        optimizer = torch.optim.Adam(
            m.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        def warmup(current_step: int):
            return float(current_step / (5 * len(train_loader)))

        # scheduler1 = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup)
        # scheduler2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0, args.scheduler_t_mult)
        # scheduler = torch.optim.lr_scheduler.SequentialLR(
        #     optimizer,
        #     schedulers=[scheduler1, scheduler2],
        #     milestones=[5 * len(train_loader)],
        # )

        # Loss
        if m.mode == "classification":
            if m.nr_classes > 2:
                criterion = torch.nn.CrossEntropyLoss()
            else:
                criterion = torch.nn.BCEWithLogitsLoss()
        else:
            criterion = torch.nn.MSELoss()

        best_state = None
        best_val = float("inf")
        epochs_no_improve = 0

        for epoch in range(1, args.nr_epochs + 1):
            m.model.train()
            epoch_loss = 0.0

            for batch in train_loader:
                x, y = batch

                if x.shape[0]<=1:
                    continue

                # info = augment_data(
                #     x,
                #     y,
                #     m.numerical_features,
                #     m.model,
                #     criterion,
                #     augmentation_prob=args.augmentation_probability,
                # )

                optimizer.zero_grad()

                # if len(info) == 4:
                #     x_aug, y_1, y_2, lam = info
                #     if m.interpretable:
                #         output, weights = m.model(x_aug, return_weights=True)
                #     else:
                #         output = m.model(x_aug)

                #     if m.nr_classes == 2:
                #         output = output.squeeze(1)

                #     main_loss = lam * criterion(output, y_1) + (1 - lam) * criterion(output, y_2)
                # else:
                #     x_aug, adversarial_x, y_1, y_2, lam = info
                #     if m.interpretable:
                #         output, weights = m.model(x_aug, return_weights=True)
                #         output_adv = m.model(adversarial_x)
                #     else:
                #         output = m.model(x_aug)
                #         output_adv = m.model(adversarial_x)

                #     if m.nr_classes == 2:
                #         output = output.squeeze(1)
                #         output_adv = output_adv.squeeze(1)

                #     main_loss = lam * criterion(output, y_1) + (1 - lam) * criterion(output_adv, y_2)

          
                if m.interpretable:
                    output, weights = m.model(x, return_weights=True)
                else:
                    output = m.model(x)

                if m.nr_classes == 2:
                    output = output.squeeze(1)

                main_loss = criterion(output, y) 
            

                # L1 weight norm regularization for interpretable model (repo logic)
                if m.interpretable:
                    if m.nr_classes > 2:
                        weights = torch.squeeze(weights)
                    else:
                        weights = torch.squeeze(weights, dim=2)

                    weights_abs = torch.abs(weights)
                    l1_loss = torch.mean(torch.flatten(weights_abs))
                    loss = main_loss + (args.weight_norm * l1_loss)
                else:
                    loss = main_loss

                loss.backward()
                optimizer.step()
                # scheduler.step()

                epoch_loss += float(loss.detach().cpu().item())

            epoch_loss /= max(1, len(train_loader))

            # Validation (if available) to drive early stopping
            val_loss = None
            if val_loader is not None and self.patience is not None:
                m.model.eval()
                vloss = 0.0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        if m.interpretable:
                            out, _w = m.model(xb, return_weights=True)
                        else:
                            out = m.model(xb)
                        if m.nr_classes == 2:
                            out = out.squeeze(1)
                        vloss += float(criterion(out, yb).detach().cpu().item())
                val_loss = vloss / max(1, len(val_loader))

                improved = (best_val - val_loss) > float(self.min_delta)
                if improved:
                    best_val = val_loss
                    best_state = deepcopy(m.model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

            if self.verbose:
                if val_loss is None:
                    print(f"Epoch {epoch}/{args.nr_epochs} - train_loss: {epoch_loss:.6f}")
                else:
                    print(
                        f"Epoch {epoch}/{args.nr_epochs} - train_loss: {epoch_loss:.6f} "
                        f"- val_loss: {val_loss:.6f} - patience: {epochs_no_improve}/{self.patience}"
                    )

            if self.patience is not None and val_loader is not None and epochs_no_improve >= int(self.patience):
                if self.verbose:
                    print(f"Early stopping triggered at epoch {epoch}. Best val_loss={best_val:.6f}")
                break

        # Restore best weights if we tracked validation and got an improvement
        if best_state is not None:
            m.model.load_state_dict(best_state)

        # Save final model (repo behavior)
        # try:
        #     torch.save(m.model.state_dict(), os.path.join(m.output_directory, "model.pt"))
        # except Exception:
        #     pass

    def predict_proba(self, X: np.ndarray, return_weights: bool=False):
        if not self.is_fitted_ or self.model_ is None:
            raise RuntimeError("You must call fit() before predict_proba().")

        X = np.asarray(X)
        if return_weights:
            preds, weights = self.model_.predict(X, None, return_weights=return_weights)
            if isinstance(weights, torch.Tensor):
                weights = weights.detach().cpu().numpy()
        else:
            preds = self.model_.predict(X)

        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()

        if preds.ndim == 1:
            preds = np.vstack([1.0 - preds, preds]).T
        
        if return_weights:  
            return preds, weights
        else:
            return preds

    def predict(self, X: np.ndarray, return_weights: bool=False):
        if return_weights:
            proba, weights = self.predict_proba(X=X, return_weights=return_weights)
        else:
            proba = self.predict_proba(X=X, return_weights=return_weights)

        if self.mode == "classification":
            if return_weights:
                return np.argmax(proba, axis=1), weights
            else:
                return np.argmax(proba, axis=1)
            
        if return_weights:
            return proba.squeeze(), weights
        else:
            return proba.squeeze()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y = np.asarray(y)
        pred = self.predict(X)
        if self.mode == "classification":
            return float(accuracy_score(y, pred))
        return float(-mean_squared_error(y, pred))

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> EvaluationResult:
        y = np.asarray(y)
        proba = self.predict_proba(X)
        pred = self.predict(X)

        metrics: Dict[str, float] = {}
        if self.mode == "classification":
            metrics["accuracy"] = float(accuracy_score(y, pred))
            if proba.shape[1] == 2 and len(np.unique(y)) == 2:
                metrics["auroc"] = float(roc_auc_score(y, proba[:, 1]))
        else:
            metrics["mse"] = float(mean_squared_error(y, pred))

        feat_imp = None
        if self.interpretable and self.model_ is not None:
            try:
                if hasattr(self.model_, "feature_importance"):
                    feat_imp = self.model_.feature_importance(np.asarray(X))
            except Exception:
                feat_imp = None

        return EvaluationResult(metrics=metrics, feature_importance=feat_imp)
