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

def dndt_get_explanations(clf, X_train, X_test, hard=True):
    
    feat_rule_x = {}
    feat_imp_x = {}
    
    for f in range(X_train.shape[1]):
        single_cut, single_leaf = clf.apply_single_feature(X_train, f, hard=hard) 

        tot_imp = entropy(single_leaf.sum(axis=0))
        feat_imp_x[f] = tot_imp/np.log(single_leaf.shape[1])
        if tot_imp>0.:
            feat_rule_x[f] = single_cut

    return clf.predict(X_test, hard=hard), [feat_imp_x for x in X_test], [feat_rule_x for x in X_test]


class DNDTClassifier(nn.Module):
    def __init__(self, idx_num_cat=None,
                       num_cut=1, 
                       path_len=1, 
                       max_epochs=500, 
                       early_stopping=30,
                       alpha=5, 
                       learning_rate=0.01, 
                       batch_size=1024, 
                       random_state=42,
                       verbose=0):
        super(DNDTClassifier, self).__init__()

        self.idx_num_cat=idx_num_cat
        self.num_cut = num_cut 
        self.path_len = path_len 

        self.max_epochs=max_epochs
        self.early_stopping=early_stopping
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size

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

    def forward(self, x, temperature, hard=False):

        # cut_points_list contains the cut_points for each dimension of feature
        bins = self.torch_bin(x, torch.stack(list(self.cut_points_list)), temperature, hard)

        leaf = torch.cat([reduce(self._torch_kron_prod, bins[i:i+self.path_len]) for i in range(self.input_dim +1 -self.path_len)], dim=1)
            
        return leaf, self.leaf_score.forward(leaf)
        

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

        self.cut_points_list = nn.ParameterList([nn.Parameter(torch.randn(i, device=device))
                                                    for i in self.num_cut])
                            
        self.dims_leaf = np.array([np.prod(np.array(self.num_cut)[i:i+self.path_len]+1) for i in range(self.input_dim +1 -self.path_len)])
        self.num_leaf = np.sum(self.dims_leaf)

        self.leaf_score = torch.nn.Linear(self.num_leaf, self.num_class).to(device)
        
        if self.nr_classes > 2:
            loss_function = torch.nn.CrossEntropyLoss()
        else:
            loss_function = torch.nn.BCEWithLogitsLoss()

        model_params = list(self.cut_points_list) + list(self.leaf_score.parameters())
        optimizer = torch.optim.Adam(model_params, lr=self.learning_rate)

        epoch_train_losses = []
        epoch_val_losses = []
        best = np.inf
        wait = 0

        with tempfile.TemporaryDirectory(dir = './') as dname:

            for i,t in enumerate(np.logspace(0, -self.alpha, self.max_epochs)):

                train_losses = []

                self.train()

                for X_batch, y_batch in train_loader:

                    optimizer.zero_grad()
                    leaf_pred, y_pred = self.forward(X_batch, temperature=t)
    
                    if self.nr_classes == 2:
                        train_loss = loss_function(y_pred.squeeze(1), y_batch.float())
                    else:
                        train_loss = loss_function(y_pred, y_batch)

                    train_loss.backward()
                    optimizer.step()

                    train_losses.append(train_loss.item())
                epoch_train_losses.append(np.mean(train_losses))

                if self._validate:
                    with torch.no_grad():
                        _, y_pred = self.forward(X_val, temperature=t)

                        if self.nr_classes == 2:
                            val_loss = loss_function(y_pred.squeeze(1), y_val.float())
                        else:
                            val_loss = loss_function(y_pred, y_val)

                        epoch_val_losses.append(val_loss.item())

                        if self.verbose:
                            if i % self.verbose == 0:
                                print('epoch', i, 
                                    ', train loss %.4f' % train_loss.detach().cpu().numpy(), 
                                    ', val loss %.4f' % val_loss.detach().cpu().numpy(), 
                                    ', val f1-macro %.4f' % metrics.f1_score(y_val.detach().cpu().numpy(), 
                                                                        np.argmax(y_pred.detach().cpu().numpy(), axis=1) if self.nr_classes>2 
                                                                                            else (y_pred.detach().cpu().numpy()>0.0).astype(int), 
                                                                        average='macro'))
                        

                    if epoch_val_losses[-1] < best:
                        wait = 0
                        best = epoch_val_losses[-1]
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
                

    def predict(self, X, temperature=1e-15, hard=False):
        
        y_pred = self.predict_proba(X, temperature, hard)
        
        return np.argmax(y_pred, axis=1)

    def predict_proba(self, X, temperature=1e-15, hard=False):
        self.eval()
        with torch.no_grad():
            _, y_pred = self.forward(torch.from_numpy(X.astype(np.float32)).to(device), temperature, hard)

            if y_pred.shape[1]==1:
                y_pred = torch.nn.functional.sigmoid(y_pred)
                y_pred = torch.cat([1.-y_pred, y_pred], dim=-1)
            else:
                y_pred = torch.nn.functional.softmax(y_pred, dim=-1)

        return y_pred.detach().cpu().numpy()
        

    def apply(self, X, temperature=1e-15, hard=False):
        self.eval()
        with torch.no_grad():
            X = torch.from_numpy(X.astype(np.float32)).to(device)
            leaf_pred, _ = self.forward(X, temperature, hard)

            dims_split = np.cumsum(self.dims_leaf)[:-1]
            leaf_pred = np.split(leaf_pred.detach().cpu().numpy(), dims_split, axis=1)

            if hard:
                assert(np.all([is_one_hot_matrix(block) for block in leaf_pred]))
        
            leaf_coord = np.array([np.argmax(leaf, axis=1) for leaf in leaf_pred]).T

            leaf_idx = list(map(lambda x: ','.join(x), leaf_coord.astype(str)))
            
        return leaf_idx

    def apply_single_feature(self, X, feature_idx, temperature=1e-15, hard=False):
        self.eval()
        with torch.no_grad():
            X = torch.from_numpy(X.astype(np.float32)).to(device)
            leaf_pred = self.torch_bin(X[:, [feature_idx]], self.cut_points_list[feature_idx].unsqueeze(0), temperature, hard)

            if hard:
                assert(is_one_hot_matrix(leaf_pred.detach().cpu().numpy()))

        return self.cut_points_list[feature_idx].detach().cpu().numpy(), leaf_pred.detach().cpu().numpy()
