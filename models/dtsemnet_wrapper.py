from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from dtsemnet import DTSemNet


def _as_float32(X: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    X = np.asarray(X)
    if X.dtype != np.float32:
        X = X.astype(np.float32, copy=False)
    return X


def _as_int64(y: Union[np.ndarray, "torch.Tensor"]) -> np.ndarray:
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    y = np.asarray(y)
    if y.dtype != np.int64:
        y = y.astype(np.int64, copy=False)
    return y


@dataclass
class FitHistory:
    train_loss: List[float]
    train_acc: List[float]
    val_loss: List[float]
    val_acc: List[float]
    best_epoch: int
    best_val_acc: float


class DTSemNetClassifier:
    """
    sklearn-style wrapper around the torch DTSemNet classifier.
    """

    def __init__(
        self,
        *,
        depth: int = 3,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 500,
        opt: str = "adam",  # {"adam","sgd","rmsprop"}
        momentum: float = 0.9,  # used by sgd/rmsprop
        weight_decay: float = 5e-4,  # used by sgd in net_train2.py
        use_gpu: bool = True,
        random_state: int = 42,
        # DTSemNet args:
        over_param: Optional[list] = None,
        wt_init: bool = True,
        # regularization / training extras:
        use_L1: bool = True,
        lambda_L1: float = 0.0,
        grad_clip: bool = False,
        grad_clip_max_norm: float = 0.01,
        lr_scheduler: bool = False,
        lr_scheduler_type: str = "cosine",  # {"linear","cosine"}
        lr_scheduler_gamma: float = 0.95,
        # early stopping:
        early_stopping: bool = True,
        patience: int = 30,
        min_delta: float = 0.0,
        # verbosity:
        verbose: bool = False,
    ):
        self.depth = int(depth)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.opt = str(opt).lower()
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.use_gpu = bool(use_gpu)
        self.random_state = int(random_state)

        self.over_param = [] if over_param is None else over_param
        self.wt_init = bool(wt_init)

        self.use_L1 = bool(use_L1)
        self.lambda_L1 = float(lambda_L1)
        self.grad_clip = bool(grad_clip)
        self.grad_clip_max_norm = float(grad_clip_max_norm)

        self.lr_scheduler = bool(lr_scheduler)
        self.lr_scheduler_type = str(lr_scheduler_type).lower()
        self.lr_scheduler_gamma = float(lr_scheduler_gamma)

        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.min_delta = float(min_delta)

        self.verbose = bool(verbose)

        # learned after fit:
        self.model_: Optional[nn.Module] = None
        self.n_features_in_: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None
        self.history_: Optional[FitHistory] = None
        self.device_: Optional[torch.device] = None

    # --- sklearn-ish helpers ---
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return self.__dict__.copy()

    def set_params(self, **params: Any) -> "DTSemNetClassifier":
        for k, v in params.items():
            setattr(self, k, v)
        return self

    # --- core functionality ---
    def _make_device(self) -> torch.device:
        if self.use_gpu and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def _accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
        preds = torch.argmax(logits, dim=1)
        return (preds == y).float().mean().item()

    def _evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        loss_fn: nn.Module,
        device: torch.device,
    ) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                bs = xb.size(0)
                total_loss += loss.item() * bs
                total_correct += (torch.argmax(logits, dim=1) == yb).sum().item()
                total_n += bs
        return total_loss / max(total_n, 1), total_correct / max(total_n, 1)

    def fit(
        self,
        X_train: Union[np.ndarray, torch.Tensor],
        y_train: Union[np.ndarray, torch.Tensor],
        X_val: Optional[Union[np.ndarray, torch.Tensor]] = None,
        y_val: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> "DTSemNetClassifier":
        X_train = _as_float32(X_train)
        y_train = _as_int64(y_train)
        if X_val is not None:
            X_val = _as_float32(X_val)
        if y_val is not None:
            y_val = _as_int64(y_val)

        if X_train.ndim != 2:
            raise ValueError(f"X_train must be 2D (n_samples, n_features). Got {X_train.shape}.")
        if y_train.ndim != 1:
            raise ValueError(f"y_train must be 1D (n_samples,). Got {y_train.shape}.")
        if X_val is not None and X_val.ndim != 2:
            raise ValueError(f"X_val must be 2D. Got {X_val.shape}.")
        if y_val is not None and y_val.ndim != 1:
            raise ValueError(f"y_val must be 1D. Got {y_val.shape}.")

        self.n_features_in_ = int(X_train.shape[1])
        if y_val is not None:
            classes = np.unique(list(y_train)+list(y_val))
        else:
            classes = np.unique(y_train)
        self.classes_ = classes

        n_classes = int(classes.size)
        if classes.min() != 0 or classes.max() != n_classes - 1:
            # Map to 0..K-1 for CrossEntropyLoss
            mapping = {c: i for i, c in enumerate(classes.tolist())}
            y_train = np.vectorize(mapping.get)(y_train).astype(np.int64)
            if y_val is not None:
                y_val = np.vectorize(mapping.get)(y_val).astype(np.int64)

        # seeds 
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.random_state)

        device = self._make_device()
        self.device_ = device

        # Build model (classification)
        model = DTSemNet(
            in_dim=self.n_features_in_,
            out_dim=n_classes,
            height=self.depth,
            is_regression=False,
            over_param=self.over_param,
            linear_control=False,
            wt_init=self.wt_init,
        ).to(device)

        loss_fn = nn.CrossEntropyLoss().to(device)

        # Optimizer
        if self.opt == "sgd":
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.learning_rate,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
                nesterov=True,
            )
        elif self.opt == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        elif self.opt == "rmsprop":
            optimizer = torch.optim.RMSprop(
                model.parameters(),
                lr=self.learning_rate,
                momentum=self.momentum,
                eps=1e-5,
            )
        else:
            raise ValueError(f"Unsupported optimizer opt='{self.opt}'")

        # Scheduler
        scheduler = None
        if self.lr_scheduler:
            if self.lr_scheduler_type == "linear":
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=1, gamma=self.lr_scheduler_gamma
                )
            elif self.lr_scheduler_type == "cosine":
                # CosineAnnealingLR(T_max=len(train_dataloader), eta_min=0.0001)
                # We'll set T_max = number of batches per epoch
                pass
            else:
                raise ValueError("lr_scheduler_type must be 'linear' or 'cosine'")

        # DataLoaders
        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        if self.lr_scheduler and self.lr_scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=len(train_loader), eta_min=1e-4
            )

        train_loss_hist, train_acc_hist = [], []
        val_loss_hist, val_acc_hist = [], []

        best_state = None
        best_val_acc = -np.inf
        best_val_loss = np.inf
        best_epoch = -1
        bad_epochs = 0

        # Training loop 
        for epoch in range(self.epochs):
            model.train()
            running_loss = 0.0
            running_n = 0

            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                optimizer.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)

                # L1 regularization 
                if self.use_L1 and self.lambda_L1 > 0:
                    l1 = torch.tensor(0.0, device=device)
                    for p in model.parameters():
                        if p.requires_grad:
                            l1 = l1 + torch.norm(p, p=1)
                    loss = loss + self.lambda_L1 * l1

                loss.backward()

                # grad clip 
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_max_norm)

                optimizer.step()

                bs = xb.size(0)
                running_loss += loss.item() * bs
                running_n += bs

            if scheduler is not None:
                scheduler.step()

            # Epoch metrics
            tr_loss, tr_acc = self._evaluate(model, train_loader, loss_fn, device)
            train_loss_hist.append(tr_loss)
            train_acc_hist.append(tr_acc)

            if val_loader is not None:
                va_loss, va_acc = self._evaluate(model, val_loader, loss_fn, device)
                val_loss_hist.append(va_loss)
                val_acc_hist.append(va_acc)

                if self.verbose:
                    print(
                        f"Epoch {epoch+1:03d}/{self.epochs} "
                        f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                        f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
                    )

                # Early stopping on val_acc (simple + effective)
                # if va_acc > best_val_acc + self.min_delta:
                #     best_val_acc = va_acc
                #     best_epoch = epoch
                #     best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                #     bad_epochs = 0
                # else:
                #     bad_epochs += 1
                #     if self.early_stopping and bad_epochs >= self.patience:
                #         if self.verbose:
                #             print(f"Early stopping at epoch {epoch+1}. Best epoch={best_epoch+1}, best_val_acc={best_val_acc:.4f}")
                #         break

                # Early stopping on val_loss
                if va_loss < best_val_loss - self.min_delta:
                    best_val_loss = va_loss
                    best_val_acc = va_acc
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if self.early_stopping and bad_epochs >= self.patience:
                        if self.verbose:
                            print(f"Early stopping at epoch {epoch+1}. Best epoch={best_epoch+1}, best_val_acc={best_val_acc:.4f}")
                        break
            else:
                if self.verbose:
                    print(
                        f"Epoch {epoch+1:03d}/{self.epochs} "
                        f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}"
                    )

        # restore best model if we had validation
        if best_state is not None:
            model.load_state_dict(best_state)

        self.model_ = model
        self.history_ = FitHistory(
            train_loss=train_loss_hist,
            train_acc=train_acc_hist,
            val_loss=val_loss_hist,
            val_acc=val_acc_hist,
            best_epoch=max(best_epoch, 0),
            best_val_acc=float(best_val_acc) if best_state is not None else float("nan"),
        )
        return self

    def _check_is_fitted(self) -> None:
        if self.model_ is None or self.n_features_in_ is None or self.classes_ is None:
            raise RuntimeError("This DTSemNetClassifier instance is not fitted yet. Call fit(...) first.")

    @torch.no_grad()
    def predict_proba(self, X: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        self._check_is_fitted()
        X = _as_float32(X)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features). Got {X.shape}.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features but model expects {self.n_features_in_}.")

        device = self.device_ or self._make_device()
        self.model_.eval()

        xb = torch.from_numpy(X).to(device)
        logits = self.model_(xb)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        return probs

    def predict(self, X: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        probs = self.predict_proba(X)
        pred_idx = probs.argmax(axis=1)
        # map back to original class labels if needed
        return self.classes_[pred_idx]

    def score(self, X: Union[np.ndarray, torch.Tensor], y: Union[np.ndarray, torch.Tensor]) -> float:
        y = _as_int64(y)
        y_pred = self.predict(X)
        return float((y_pred == y).mean())

