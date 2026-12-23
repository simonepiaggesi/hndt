import pandas as pd
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import MLP
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import time
import os
import tempfile

import pickle
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn import metrics
from functools import reduce

from jacobian import JacobianReg
import random
from scipy.stats import pearsonr, spearmanr, entropy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

flatten = lambda m: [item for row in m for item in row]

class _MLPHypernetworkMixin:
    def _make_hypernetwork(self, d_in, d_out):
        hidden_dims = np.logspace(
            np.log2(d_in), np.log2(d_out),
            num=self.mlp_layers + 1, base=2,
        ).astype(int)[1:-1]
        return MLP(d_in, list(hidden_dims) + [d_out],
                   bias=True, dropout=self.dropout)



class MLPClassifier(_MLPHypernetworkMixin, nn.Module):
    def __init__(self, idx_num_cat=None,
                       max_epochs=500, 
                       early_stopping=30,
                       learning_rate=0.01, 
                       batch_size=1024, 
                    #    hidden_size=64,
                       mlp_layers=2, 
                       dropout=0.0,
                       random_state=42,
                       verbose=0):
        super(MLPClassifier, self).__init__()

        self.idx_num_cat=idx_num_cat

        self.max_epochs=max_epochs
        self.early_stopping=early_stopping
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        # self.hidden_size = hidden_size

        self.mlp_layers = mlp_layers
        self.dropout = dropout
        
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X_train, y_train, X_val=None, y_val=None):

        if (X_val is None) != (y_val is None):
            raise ValueError("Provide X_val and y_val together.")

        y_train = np.asarray(y_train)
        if y_train.ndim != 1 or not np.issubdtype(y_train.dtype, np.integer):
            raise ValueError("y_train must be a 1-D array of integer labels.")

        y_train = y_train.astype(np.int64, copy=False)

        idx_num_cat = self.idx_num_cat
        if self.idx_num_cat==None:
            idx_num_cat = [[i] for i in range(X_train.shape[1])]

        idx_num = flatten([f for f in idx_num_cat if len(f)==1])
        idx_cat = flatten([f for f in idx_num_cat if len(f)>1])

        self.input_dim = X_train.shape[1]

        if self.random_state != None:
            np.random.seed(self.random_state)
            random.seed(self.random_state)
            torch.manual_seed(self.random_state)

        if X_val is not None:

            self._validate = True

            y_val = np.asarray(y_val)
            if y_val.ndim != 1 or not np.issubdtype(y_val.dtype, np.integer):
                raise ValueError("y_val must be a 1-D array of integer labels.")

            y_val = y_val.astype(np.int64, copy=False)

            classes = np.unique(list(y_train)+list(y_val))
            if classes.size < 2 or not np.array_equal(
                classes, np.arange(classes.size)
            ):
                raise ValueError(
                    "Combined training and validation labels must be "
                    "0, ..., K-1, with K >= 2."
                )

            self.nr_classes = classes.shape[0]
            X_val = torch.from_numpy(X_val[:4096].astype(np.float32)).to(device)
            y_val = torch.from_numpy(y_val[:4096]).to(device)
        else:
            self._validate = False

            classes = np.unique(y_train)
            if classes.size < 2 or not np.array_equal(
                classes, np.arange(classes.size)
            ):
                raise ValueError(
                    "y_train must contain labels 0, ..., K-1, with K >= 2."
                )
            self.nr_classes = classes.shape[0]

        if self.nr_classes > 2:
            self.num_class = self.nr_classes
        else:
            self.num_class = 1

        X_train = torch.from_numpy(X_train.astype(np.float32)).to(device)
        y_train = torch.from_numpy(y_train).to(device)

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True) 

        # test_dataset = TensorDataset(torch.tensor(self.X_val).float().to(device), torch.tensor(self.y_val).to(device))
        # test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False) 

        # hidden_dims = np.logspace(np.log2(self.input_dim), np.log2(self.num_class), num=self.mlp_layers+1, base=2).astype(int)[1:-1]
        # self.nn_score = MLP(self.input_dim, list(hidden_dims)+[self.num_class], bias=True, dropout=self.dropout).to(device)

        self.nn_score = self._make_hypernetwork(self.input_dim, self.num_class).to(device)
        
        if self.nr_classes > 2:
            loss_function = torch.nn.CrossEntropyLoss()
        else:
            loss_function = torch.nn.BCEWithLogitsLoss()

        model_params = self.nn_score.parameters()
        optimizer = torch.optim.Adam(model_params, lr=self.learning_rate)

        epoch_train_losses = []
        epoch_val_losses = []
        best = np.inf
        wait = 0

        with tempfile.TemporaryDirectory(dir = './') as dname:

            for i in range(self.max_epochs):

                batch_loss = []

                self.train()
                
                for X_batch, y_batch in train_loader:

                    optimizer.zero_grad()
                    X_batch.requires_grad_(True)
                    y_pred = self.nn_score.forward(X_batch)

                    if self.nr_classes == 2:
                        train_loss = loss_function(y_pred.squeeze(1), y_batch.float())
                    else:
                        train_loss = loss_function(y_pred, y_batch)
                    
                    train_loss.backward()
                    optimizer.step()

                    batch_loss.append(train_loss.item())

                epoch_train_losses.append(np.mean(batch_loss))

                if self._validate:

                    batch_loss = []

                    #with torch.no_grad():
                    self.eval()
                    self.zero_grad()

                    X_val.requires_grad_(True)
                    y_pred = self.nn_score.forward(X_val)
                    if self.nr_classes == 2:
                        val_loss = loss_function(y_pred.squeeze(1), y_val.float())
                    else:
                        val_loss = loss_function(y_pred, y_val)

                    batch_loss.append(val_loss.item())

                    epoch_val_losses.append(np.mean(batch_loss))

                    if self.verbose:
                        if i % self.verbose == 0:
                            print('epoch', i, 
                                ', train loss %.4f' % epoch_train_losses[-1],
                                ', val loss %.4f' % epoch_val_losses[-1], 
                                ', val f1-macro %.4f' % metrics.f1_score(y_val.detach().cpu().numpy(), 
                                                                        np.argmax(y_pred.detach().cpu().numpy(), axis=1) if self.nr_classes>2 
                                                                                            else (y_pred.detach().cpu().numpy()>0.0).astype(int), 
                                                                        average='macro'))
                    

                    if epoch_val_losses[-1] < best:
                        wait = 0
                        best = epoch_val_losses[-1]
                        torch.save(self.state_dict(), dname+'/MLPTemp.pt')
                    else:
                        wait += 1
                    if wait == self.early_stopping:
                        break   

            if self._validate:
                if os.path.isfile(dname+'/MLPTemp.pt'):
                    self.load_state_dict(torch.load(dname+'/MLPTemp.pt')) 

        self.losses = (epoch_train_losses, epoch_val_losses)

        return self

    def predict(self, X):
        
        y_pred = self.predict_proba(X)

        return np.argmax(y_pred, axis=1)

    def predict_proba(self, X):
        X = torch.from_numpy(X.astype(np.float32)).to(device)

        self.eval()
        with torch.no_grad():
        
            y_pred = self.nn_score.forward(X)
            
            if y_pred.shape[1]==1:
                y_pred = torch.nn.functional.sigmoid(y_pred)
                y_pred = torch.cat([1.-y_pred, y_pred], dim=-1)
            else:
                y_pred = torch.nn.functional.softmax(y_pred, dim=-1)

        return y_pred.detach().cpu().numpy()

from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins


class _NumEmbeddingMLPHypernetwork(nn.Module):
    """Embed selected numerical columns, append other columns, then apply an MLP."""

    def __init__(self, d_in, d_out, numeric_indices, bins, d_embedding,
                 embedding_activation, embedding_version, hidden_dims,
                 dropout):
        super().__init__()
        self.register_buffer('numeric_indices', torch.tensor(numeric_indices, dtype=torch.long))
        remaining = [i for i in range(d_in) if i not in set(numeric_indices)]
        self.register_buffer('remaining_indices', torch.tensor(remaining, dtype=torch.long))
        self.embeddings = None
        if numeric_indices:
            
            self.embeddings = PiecewiseLinearEmbeddings(
                [b.clone() for b in bins], d_embedding,
                activation=embedding_activation, version=embedding_version,
            )
        embedded_dim = len(numeric_indices) * d_embedding + len(remaining)
        self.mlp = MLP(embedded_dim, list(hidden_dims) + [d_out],
                        bias=True, dropout=dropout)

    def forward(self, x):
        if self.embeddings is None:
            z = x
        else:
            z = self.embeddings(x.index_select(1, self.numeric_indices)).flatten(1)
            if self.remaining_indices.numel():
                z = torch.cat((z, x.index_select(1, self.remaining_indices)), dim=1)
        return self.mlp(z)


class _NumEmbeddingMLPHypernetworkMixin:
    """Piecewise-linear numerical embeddings followed by the original MLP.

    Additional keyword-only arguments:
        num_emb_dim: trainable embedding width per numerical feature.
        num_emb_n_bins: maximum bins per feature (at least 2); automatically
            capped below the training row count for quantile/tree binning.
        num_emb_binning: 'quantile', 'uniform', or supervised 'tree'.
        num_emb_activation: apply ReLU inside the embedding.
        num_emb_version: RTDL embedding parametrization, 'A' or 'B'.
        num_emb_tree_kwargs: DecisionTreeClassifier options for tree binning;
            random_state defaults to the classifier's seed.
        num_emb_bins: optional sequence of strictly increasing edge vectors,
            one for each numerical column in num_emb_indices order. Overrides
            automatic bin fitting. Edges must be fitted on training data only.
        num_emb_indices: optional numerical column indices. Otherwise singleton
            groups in idx_num_cat are numerical; multi-column groups pass through.
            With idx_num_cat=None all columns are considered numerical.
        mlp_hidden_dims: explicit hidden widths, including [] for a linear head.
            If None, retain the original logarithmic rule based on raw d_in and
            d_out, with mlp_layers linear layers, avoiding inflated MLP widths.

    Inherited mlp_layers and dropout retain their original meanings. Bin edges
    are fixed; embeddings and MLP weights are trainable. Constant numerical
    columns pass through unchanged when bins are fitted automatically. All
    inputs must be finite; imputation remains the caller's responsibility.
    """

    def __init__(self, *args, num_emb_dim=12, num_emb_n_bins=48,
                 num_emb_binning='quantile', 
                 num_emb_version='B', num_emb_activation=False,
                 num_emb_tree_kwargs=None,
                 num_emb_bins=None, num_emb_indices=None, 
                 mlp_hidden_dims=None, **kwargs):
        super().__init__(*args, **kwargs)
        for name, value, minimum in [('num_emb_dim', num_emb_dim, 1),
                                     ('num_emb_n_bins', num_emb_n_bins, 2),
                                     ('mlp_layers', self.mlp_layers, 1)]:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if num_emb_binning not in ('quantile', 'uniform', 'tree'):
            raise ValueError("num_emb_binning must be 'quantile', 'uniform', or 'tree'")
        if num_emb_version not in ('A', 'B'):
            raise ValueError("num_emb_version must be 'A' or 'B'")
        if not isinstance(num_emb_activation, bool):
            raise ValueError('num_emb_activation must be a bool')
        if num_emb_tree_kwargs is not None and num_emb_binning != 'tree':
            raise ValueError("num_emb_tree_kwargs requires num_emb_binning='tree'")
        if not 0 <= self.dropout <= 1:
            raise ValueError('dropout must be between 0 and 1')
        if mlp_hidden_dims is not None:
            mlp_hidden_dims = list(mlp_hidden_dims)
            if any(isinstance(w, bool) or not isinstance(w, (int, np.integer)) or w < 1
                   for w in mlp_hidden_dims):
                raise ValueError('mlp_hidden_dims must contain positive integers')
        self.num_emb_dim = int(num_emb_dim)
        self.num_emb_n_bins = int(num_emb_n_bins)
        self.num_emb_binning = num_emb_binning
        self.num_emb_activation = num_emb_activation
        self.num_emb_version = num_emb_version
        self.num_emb_tree_kwargs = None if num_emb_tree_kwargs is None else dict(num_emb_tree_kwargs)
        self.num_emb_bins = num_emb_bins
        self.num_emb_indices = None if num_emb_indices is None else list(num_emb_indices)
        self.mlp_hidden_dims = mlp_hidden_dims

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        # Prepare once per fit, before the inherited fit creates either network.
        # Never retain the training matrix or use validation data to choose bins.
        X = np.asarray(X_train, dtype=np.float32)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError('X_train must be a nonempty finite 2-D matrix')
        if self.num_emb_indices is not None:
            indices = list(self.num_emb_indices)
        elif self.idx_num_cat is None:
            indices = list(range(X.shape[1]))
        else:
            indices = [g[0] for g in self.idx_num_cat if len(g) == 1]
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
            # RTDL rejects constant columns; preserve these as raw MLP inputs.
            indices = [i for i in indices if np.unique(X[:, i]).size > 1]
            bins = []
            if indices:
                
                values = torch.from_numpy(X[:, indices].copy())
                n_bins = min(self.num_emb_n_bins, max(2, len(X) - 1))
                if self.num_emb_binning == 'uniform':
                    bins = [torch.linspace(values[:, j].min(), values[:, j].max(),
                                           self.num_emb_n_bins + 1).unique()
                            for j in range(len(indices))]
                elif len(X) == 2:
                    # compute_bins requires n_bins < n_rows. With two rows,
                    # the only useful boundaries are the feature extrema.
                    bins = [values[:, j].sort().values for j in range(len(indices))]
                elif self.num_emb_binning == 'tree':
                    tree_kwargs = dict(self.num_emb_tree_kwargs or {})
                    tree_kwargs.setdefault('random_state', self.random_state)
                    bins = compute_bins(values, n_bins=n_bins,
                                        tree_kwargs=tree_kwargs,
                                        y=torch.as_tensor(np.asarray(y_train)),
                                        regression=False, verbose=bool(self.verbose))
                else:
                    bins = compute_bins(values, n_bins=n_bins)
        self.num_emb_indices_ = indices
        self.num_emb_bins_ = [b.detach().cpu().clone() for b in bins]
        return super().fit(X_train, y_train, X_val, y_val)

    def _make_hypernetwork(self, d_in, d_out):
        if not hasattr(self, 'num_emb_bins_'):
            raise RuntimeError('Call fit before constructing numerical-embedding hypernetworks')
        hidden_dims = self.mlp_hidden_dims
        if hidden_dims is None:
            hidden_dims = np.logspace(np.log2(d_in), np.log2(d_out),
                                      num=self.mlp_layers + 1, base=2).astype(int)[1:-1].tolist()
        return _NumEmbeddingMLPHypernetwork(
            d_in, d_out, self.num_emb_indices_, self.num_emb_bins_,
            self.num_emb_dim, self.num_emb_activation, self.num_emb_version,
            hidden_dims, self.dropout, 
        )

class NumEmbeddingMLPClassifier(_NumEmbeddingMLPHypernetworkMixin, MLPClassifier):
    """MLP with numerical-embedding."""