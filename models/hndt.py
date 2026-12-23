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


def is_one_hot_vector(arr):
    arr = np.asarray(arr)
    
    return (
        arr.ndim == 1 and
        np.all((arr == 0) | (arr == 1)) and
        np.sum(arr) == 1
    )

def is_one_hot_matrix(arr):
    arr = np.asarray(arr)
    
    return (
        arr.ndim == 2 and
        np.all((arr == 0) | (arr == 1)) and
        np.all(np.sum(arr, axis=1) == 1)
    )

def select_bins(h, temperature, hard):
    if hard:
        if not torch.isfinite(h).all().item():
            raise ValueError("Cannot hard-route non-finite binning logits")
        return F.one_hot(h.argmax(dim=-1), num_classes=h.shape[-1]).to(dtype=h.dtype)
    return F.softmax(h / temperature, dim=-1)



def hndt_get_explanations(clf, X_train, X_test, hard=True):
    
    feat_imp_test = []
    feat_rule_test = []

    for x in X_test:
        
        feat_rule_x = {}
        feat_imp_x = {} 
        for f in range(X_train.shape[1]):
            single_cut, single_leaf = clf.apply_single_feature(X_train, f, x_tree=x.reshape(1,-1), hard=hard)
                    
            tot_imp = entropy(single_leaf.sum(axis=0))
            feat_imp_x[f] = tot_imp/np.log(single_leaf.shape[1])
            if tot_imp>0.:
                feat_rule_x[f] = single_cut

        feat_imp_test.append(feat_imp_x)
        feat_rule_test.append(feat_rule_x)

    return clf.predict(X_test, hard=hard), feat_imp_test, feat_rule_test 


class _MLPHypernetworkMixin:
    def _make_hypernetwork(self, d_in, d_out):
        hidden_dims = np.logspace(
            np.log2(d_in), np.log2(d_out),
            num=self.mlp_layers + 1, base=2,
        ).astype(int)[1:-1]
        return MLP(d_in, list(hidden_dims) + [d_out],
                   bias=True, dropout=self.dropout)

class HNDTClassifier(_MLPHypernetworkMixin, nn.Module):
    def __init__(self, idx_num_cat=None,
                       num_cut=1, 
                       path_len=1, 
                       lambda_beta=0.0,
                       lambda_pi=0.0,
                       max_epochs=500, 
                       early_stopping=30, 
                       alpha=5,
                       learning_rate=0.01, 
                       batch_size=1024, 
                       mlp_layers=2, 
                       dropout=0.0, 
                       random_state=42,
                       verbose=0):
        super(HNDTClassifier, self).__init__()

        self.idx_num_cat=idx_num_cat
        self.num_cut = num_cut 
        self.path_len = path_len 
        self.lambda_beta = lambda_beta 
        self.lambda_pi = lambda_pi 

        self.max_epochs=max_epochs
        self.early_stopping=early_stopping
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size

        self.mlp_layers = mlp_layers
        self.dropout = dropout
        
        self.random_state = random_state
        self.verbose = verbose

        self.register_buffer(
            "W",
            torch.arange(1, num_cut + 2).float()
        )

    def _torch_kron_prod(self, a, b):
        #res = torch.einsum('ij,ik->ijk', [a, b])
        res = torch.bmm(a.unsqueeze(2), b.unsqueeze(1))
        res = torch.reshape(res, [-1, np.prod(res.shape[1:])])
        return res

    def torch_bin(self, x, cut_points, temperature, hard=False):

        N, D = x.shape
        K = cut_points.shape[-1]

        if K>1:
            cut_points, _ = torch.sort(cut_points, dim=-1)

        W = self.W.to(dtype=x.dtype)
        if x.get_device() != -1:
            W = W.cuda()
        
        b0 = torch.zeros(
            D, N, 1,
            device=x.device,
            dtype=x.dtype
        )

        b = torch.cumsum(
            torch.cat([b0, -cut_points], dim=-1),
            dim=-1
        )  # [D, N, K + 1]

        h = x.T.unsqueeze(-1) * W.view(1, 1, K + 1) + b   # [D, N, K+1]

        return select_bins(h, temperature, hard)

    def forward(self, x, temperature, hard=False):

        # cut_points_list contains the cut_points for each dimension of feature
        cut_points_list_nn = self.nn_cut_points_list.forward(x)
        cut_points_list = torch.split(cut_points_list_nn, self.num_cut, dim=1)
        
        bins = self.torch_bin(x, torch.stack(cut_points_list), temperature, hard=hard)

        leaf = torch.cat([reduce(self._torch_kron_prod, bins[i:i+self.path_len]) for i in range(self.input_dim +1 -self.path_len)], dim=1)

        leaf_score_nn = self.nn_leaf_score.forward(x)
        leaf_scores = torch.matmul(torch.unsqueeze(leaf, 1), leaf_score_nn.reshape(-1, self.num_leaf, self.num_class)).squeeze(1)
        
        return leaf, cut_points_list_nn, leaf_score_nn, leaf_scores#self.nn_leaf_score.forward(leaf)

    def _torch_bin_single_cut(self, x, cut_points, temperature, hard=False):

        N, D = x.shape
        K = cut_points.shape[-1]

        if K>1:
            cut_points, _ = torch.sort(cut_points, dim=-1)

        W = self.W.to(dtype=x.dtype)
        if x.get_device() != -1:
            W = W.cuda()
        
        b0 = torch.zeros(
            D, 1,
            device=x.device,
            dtype=x.dtype
        )

        b = torch.cumsum(
            torch.cat([b0, -cut_points], dim=-1),
            dim=-1
        )  # [D, K + 1]

        h = x.T.unsqueeze(-1) * W.view(1, 1, K + 1) + b.unsqueeze(1)   # [D, N, K+1]

        return select_bins(h, temperature, hard).squeeze(0)

    def _forward_from_single_cut(self, x, cut_points_list, x_tree, temperature, hard=False):

        # cut_points_list contains the cut_points for each dimension of feature
        bins = self._torch_bin_single_cut(x, torch.stack(cut_points_list), temperature, hard=hard)

        leaf = torch.cat([reduce(self._torch_kron_prod, bins[i:i+self.path_len]) for i in range(self.input_dim +1 -self.path_len)], dim=1)

        leaf_scores = torch.matmul(leaf, self.nn_leaf_score.forward(x_tree).reshape(self.num_leaf, self.num_class))

        return leaf, leaf_scores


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

        if not isinstance(self.num_cut, list):
            self.num_cut = [self.num_cut for _ in range(self.input_dim)]

        if self.path_len==None or self.path_len>self.input_dim:
            self.path_len = self.input_dim
        
        tot_num_cut = sum([_ for _ in self.num_cut])
        self.nn_cut_points_list = self._make_hypernetwork(self.input_dim, tot_num_cut).to(device)
                            
        self.dims_leaf = np.array([np.prod(np.array(self.num_cut)[i:i+self.path_len]+1) for i in range(self.input_dim +1 -self.path_len)])
        self.num_leaf = np.sum(self.dims_leaf)
       
        self.nn_leaf_score = self._make_hypernetwork(self.input_dim, self.num_leaf*self.num_class).to(device)
        
        if self.nr_classes > 2:
            loss_function = torch.nn.CrossEntropyLoss()
        else:
            loss_function = torch.nn.BCEWithLogitsLoss()

        jac_reg = JacobianReg(n=1)
        model_params = list(self.nn_cut_points_list.parameters()) + list(self.nn_leaf_score.parameters())
        optimizer = torch.optim.Adam(model_params, lr=self.learning_rate)

        l_jac1, l_jac2 = (self.lambda_beta, self.lambda_pi)

        epoch_train_losses = []
        epoch_val_losses = []
        best = np.inf
        wait = 0

        with tempfile.TemporaryDirectory(dir = './') as dname:

            for i,t in enumerate(np.logspace(0, -self.alpha, self.max_epochs)):

                batch_clf, batch_jac1, batch_jac2, batch_loss = [], [], [], []

                self.train()
                
                for X_batch, y_batch in train_loader:

                    optimizer.zero_grad()
                    X_batch.requires_grad_(True)
                    leaf_pred, cut_pred, scores_pred, y_pred = self.forward(X_batch, temperature=t)

                    if self.nr_classes == 2:
                        clf_loss = loss_function(y_pred.squeeze(1), y_batch.float())
                    else:
                        clf_loss = loss_function(y_pred, y_batch)

                    if l_jac1==0.0:
                        jac1_loss = torch.tensor(0., requires_grad=True)
                    else:
                        jac1_loss = jac_reg(X_batch, cut_pred)/(tot_num_cut*self.input_dim) 
                    if l_jac2==0.0:
                        jac2_loss = torch.tensor(0., requires_grad=True)
                    else:
                        jac2_loss = jac_reg(X_batch, scores_pred)/(self.num_leaf*self.num_class*self.input_dim)  

                    train_loss = clf_loss + l_jac1*jac1_loss + l_jac2*jac2_loss
                    train_loss.backward()
                    optimizer.step()

                    batch_loss.append(train_loss.item())
                    batch_clf.append(clf_loss.item())
                    batch_jac1.append(jac1_loss.item())
                    batch_jac2.append(jac2_loss.item())

                epoch_train_losses.append((np.mean(batch_clf), np.mean(batch_jac1), np.mean(batch_jac2), np.mean(batch_loss)))

                if self._validate:

                    batch_clf, batch_jac1, batch_jac2, batch_loss = [], [], [], []
                    #with torch.no_grad():
                    self.eval()
                    self.zero_grad()

                    X_val.requires_grad_(True)
                    leaf_pred, cut_pred, scores_pred, y_pred = self.forward(X_val, temperature=t)

                    if self.nr_classes == 2:
                        clf_loss = loss_function(y_pred.squeeze(1), y_val.float())
                    else:
                        clf_loss = loss_function(y_pred, y_val)
                        
                    if l_jac1==0.0:
                        jac1_loss = torch.tensor(0., requires_grad=True)
                    else:
                        jac1_loss = jac_reg(X_val, cut_pred)/(tot_num_cut*self.input_dim) 
                    if l_jac2==0.0:
                        jac2_loss = torch.tensor(0., requires_grad=True)
                    else:
                        jac2_loss = jac_reg(X_val, scores_pred)/(self.num_leaf*self.num_class*self.input_dim)
                    val_loss = clf_loss + l_jac1*jac1_loss + l_jac2*jac2_loss

                    batch_loss.append(val_loss.item())
                    batch_clf.append(clf_loss.item())
                    batch_jac1.append(jac1_loss.item())
                    batch_jac2.append(jac2_loss.item())

                    epoch_val_losses.append((np.mean(batch_clf), np.mean(batch_jac1), np.mean(batch_jac2), np.mean(batch_loss)))

                    if self.verbose:
                        if i % self.verbose == 0:
                            print('epoch', i, 
                                ', train loss %.4f' % epoch_train_losses[-1][0],
                                ', val loss %.4f' % epoch_val_losses[-1][0], 
                                ', val f1-macro %.4f' % metrics.f1_score(y_val.detach().cpu().numpy(), 
                                                                        np.argmax(y_pred.detach().cpu().numpy(), axis=1) if self.nr_classes>2 
                                                                                            else (y_pred.detach().cpu().numpy()>0.0).astype(int), 
                                                                        average='macro'))

                    if epoch_val_losses[-1][0] < best:
                        wait = 0
                        best = epoch_val_losses[-1][0]
                        torch.save(self.state_dict(), dname+'/NeuralTreeTemp.pt')
                    else:
                        wait += 1
                    if wait == self.early_stopping:
                        break   

            if self._validate:
                if os.path.isfile(dname+'/NeuralTreeTemp.pt'):
                    self.load_state_dict(torch.load(dname+'/NeuralTreeTemp.pt')) 

        self.losses = (epoch_train_losses, epoch_val_losses)

        return self

    def predict(self, X, x_tree=None, temperature=1e-15, hard=True):

        y_pred = self.predict_proba(X, x_tree, temperature, hard)

        return np.argmax(y_pred, axis=1)

    def predict_proba(self, X, x_tree=None, temperature=1e-15, hard=True):
        X = torch.from_numpy(X.astype(np.float32)).to(device)

        self.eval()
        with torch.no_grad():
            if x_tree is None:
                _, _, _, y_pred = self.forward(X, temperature, hard)
            else:
                x_tree = torch.from_numpy(x_tree.astype(np.float32)).to(device)
                assert(len(x_tree.shape)==2 and x_tree.shape[0]==1)

                cut_points_list = torch.split(self.nn_cut_points_list.forward(x_tree), self.num_cut, dim=1)
                cut_points_list = [c[0] for c in cut_points_list]

                _, y_pred = self._forward_from_single_cut(X, cut_points_list, x_tree, temperature, hard)

            if y_pred.shape[1]==1:
                y_pred = torch.nn.functional.sigmoid(y_pred)
                y_pred = torch.cat([1.-y_pred, y_pred], dim=-1)
            else:
                y_pred = torch.nn.functional.softmax(y_pred, dim=-1)

        return y_pred.detach().cpu().numpy()


    def apply(self, X, x_tree=None, temperature=1e-15, hard=True):
        self.eval()
        with torch.no_grad():
            X = torch.from_numpy(X.astype(np.float32)).to(device)

            if x_tree is None:                          
                leaf_pred, _, _, _ = self.forward(X, temperature, hard)

            else:
                x_tree = torch.from_numpy(x_tree.astype(np.float32)).to(device)
                assert(len(x_tree.shape)==2 and x_tree.shape[0]==1)

                cut_points_list = torch.split(self.nn_cut_points_list.forward(x_tree), self.num_cut, dim=1)
                cut_points_list = [c[0] for c in cut_points_list]

                leaf_pred, _ = self._forward_from_single_cut(X, cut_points_list, x_tree, temperature, hard)

            dims_split = np.cumsum(self.dims_leaf)[:-1]
            leaf_pred = np.split(leaf_pred.detach().cpu().numpy(), dims_split, axis=1)

            if hard:
                assert(np.all([is_one_hot_matrix(block) for block in leaf_pred]))

            leaf_coord = np.array([np.argmax(leaf, axis=1) for leaf in leaf_pred]).T

            leaf_idx = list(map(lambda x: ','.join(x), leaf_coord.astype(str)))
            
        return leaf_idx

    def apply_single_feature(self, X, feature_idx, x_tree=None, temperature=1e-15, hard=True):
        self.eval()
        with torch.no_grad():
            
            X = torch.from_numpy(X.astype(np.float32)).to(device)

            if x_tree is None:
                cut_points_list = torch.split(self.nn_cut_points_list.forward(X), self.num_cut, dim=1)
                leaf_pred = self.torch_bin(X[:, [feature_idx]], cut_points_list[feature_idx].unsqueeze(0), temperature, hard).squeeze(0)
                    
            else:
                x_tree = torch.from_numpy(x_tree.astype(np.float32)).to(device)
                assert(len(x_tree.shape)==2 and x_tree.shape[0]==1)

                cut_points_list = torch.split(self.nn_cut_points_list.forward(x_tree), self.num_cut, dim=1)
                cut_points_list = [c[0] for c in cut_points_list]

                leaf_pred = self._torch_bin_single_cut(X[:, [feature_idx]], cut_points_list[feature_idx].unsqueeze(0), temperature, hard)

            if hard:
                assert(is_one_hot_matrix(leaf_pred.detach().cpu().numpy()))

        return cut_points_list[feature_idx].detach().cpu().numpy(), leaf_pred.detach().cpu().numpy()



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
    HNDT shares bin edges/settings but has independent embedding/MLP weights.
    The tree still receives original features, preserving routing and Jacobians.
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

class HNDTNumEmbeddingMLPClassifier(_NumEmbeddingMLPHypernetworkMixin, HNDTClassifier):
    """HNDT with numerical-embedding MLP cut-point hypernetwork."""

    