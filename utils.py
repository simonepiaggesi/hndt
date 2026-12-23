from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import pickle
pd.set_option('display.max_columns', None)
import time
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))

from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors, LocalOutlierFactor
from sklearn.tree import DecisionTreeClassifier
from treeple.tree import ObliqueDecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, ParameterGrid, ParameterSampler, train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import pearsonr, spearmanr, entropy
from numpy.random import default_rng
from collections import Counter
from itertools import groupby
from sklearn.cluster import KMeans
from numpy.linalg import norm
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from interpret.glassbox import ExplainableBoostingClassifier
import torch
from grande import GRANDE
from dtsemnet_wrapper import DTSemNetClassifier
from imn_wrapper import IMNClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from dndt import DNDTClassifier
from hndt import HNDTNumEmbeddingMLPClassifier
from tabpfn import TabPFNClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.metrics import Metric
import optuna


################### HPO ##################################################################


def log_loss_from_proba(y_true, y_proba, eps=1e-15):
    """
    Compute classification log loss from predict_proba outputs.
    
    Parameters:
        y_true  : array-like of shape (n_samples,)
                  True class labels (integer encoded: 0,1,...,K-1)
        y_proba : array-like of shape (n_samples, n_classes)
                  Output of model.predict_proba(X)
        eps     : small value to avoid log(0)
    
    Returns:
        log_loss : float
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    
    # Clip probabilities for numerical stability
    y_proba = np.clip(y_proba, eps, 1 - eps)
    
    # Select probability assigned to the correct class
    n_samples = y_true.shape[0]
    correct_class_probs = y_proba[np.arange(n_samples), y_true]
    
    # Compute log loss
    log_loss = -np.mean(np.log(correct_class_probs))
    
    return log_loss

def create_tabular_study():
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=10,
        multivariate=True,
        group=False,
        seed=42,
    )

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10,
        n_warmup_steps=1,      
    )

    return optuna.create_study(
        direction="minimize", 
        sampler=sampler,
        pruner=pruner,
    )

def dndt_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    idx_num_cat=None, n_trials=50, 
    timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {
                # 'num_cut': trial.suggest_int("num_cut", 1, 3),
                # 'path_len': trial.suggest_int("path_len", 1, min(8, X_train.shape[1])),
                'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                # 'alpha':trial.suggest_float("alpha", 1., 5.), 
                # 'batch_size':trial.suggest_categorical("batch_size", [128, 256, 512, 1024]), 
                }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = DNDTClassifier(idx_num_cat=idx_num_cat,
                                batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
                                random_state=42,
                                **params)
            clf.fit(X_train_kf, Y_train_kf, X_val_kf, Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)


    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = DNDTClassifier(idx_num_cat=idx_num_cat,
        batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
        random_state=42,
        **study.best_params
    )

    best_clf.fit(X_train, Y_train, X_val, Y_val)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def hndt_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    idx_num_cat=None, n_trials=50, 
    timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {
            #  'path_len': trial.suggest_int("path_len", 1, min(8, X_train.shape[1])),
             'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
            #  'alpha':trial.suggest_float("alpha", 1., 5.), 
             'lambda_beta': trial.suggest_float('lambda_beta', 1e-5, 1e1, log=True),
             'lambda_pi': trial.suggest_float('lambda_pi', 1e-5, 1e1, log=True),
             'mlp_layers': trial.suggest_int("mlp_layers", 1, 4),
            #  'batch_size':trial.suggest_categorical("batch_size", [128, 256, 512, 1024]), 
             'dropout': trial.suggest_float("dropout", 0.0, 0.3),
             "num_emb_n_bins": trial.suggest_categorical("num_emb_n_bins", [4, 8, 12, 16, 24, 32, 48, 64])
                }      
                         
        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = HNDTNumEmbeddingMLPClassifier(idx_num_cat=idx_num_cat,
                                batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
                                num_cut=1,
                                num_emb_dim=min(24, params['num_emb_n_bins']),
                                num_emb_version="B",
                                num_emb_activation=False,
                                random_state=42,
                                **params)
            clf.fit(X_train_kf, Y_train_kf, X_val_kf, Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)
    
    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = HNDTNumEmbeddingMLPClassifier(idx_num_cat=idx_num_cat,
                    batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
                    num_cut=1,
                    num_emb_dim=min(24, study.best_params['num_emb_n_bins']),
                    num_emb_version="B",
                    num_emb_activation=False,
                    random_state=42,
                    **study.best_params
                )

    best_clf.fit(X_train, Y_train, X_val, Y_val)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def obliquetree_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'max_depth': trial.suggest_int("max_depth", 2, 12),
                  'min_samples_split':trial.suggest_float("min_samples_split", 0.002, 0.2),
                  'min_samples_leaf':trial.suggest_float("min_samples_leaf", 0.001, 0.2),
                  'feature_combinations':trial.suggest_int("feature_combinations", 2, X.shape[1]),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = ObliqueDecisionTreeClassifier(random_state=42, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = ObliqueDecisionTreeClassifier(random_state=42, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def dectree_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'max_depth': trial.suggest_int("max_depth", 2, 12),
                  'min_samples_split':trial.suggest_float("min_samples_split", 0.002, 0.2),
                  'min_samples_leaf':trial.suggest_float("min_samples_leaf", 0.001, 0.2),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = DecisionTreeClassifier(random_state=42, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = DecisionTreeClassifier(random_state=42, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value

def logistic_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'penalty': trial.suggest_categorical("penalty", ['l1', 'l2']),
                  'C':trial.suggest_float("C", 1e-5, 1e1),
                  'max_iter':trial.suggest_int("max_iter", 100, 1000),
                }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = LogisticRegression(solver='liblinear',random_state=42, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = LogisticRegression(solver='liblinear',random_state=42, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value



def catb_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'n_estimators': trial.suggest_int("n_estimators", 50, 500),
                  'max_depth': trial.suggest_int("max_depth", 2, 12),
                  'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                  'l2_leaf_reg':trial.suggest_float("l2_leaf_reg", 1e0, 1e1, log=True),
                  'random_strength': trial.suggest_int("random_strength", 1, 20),
                  'bagging_temperature': trial.suggest_float("bagging_temperature", 1e-5, 1e1, log=True),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = CatBoostClassifier(random_state=42, verbose=False, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = CatBoostClassifier(random_state=42, verbose=False, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value

      
def xgb_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'n_estimators': trial.suggest_int("n_estimators", 50, 500),
                  'max_depth': trial.suggest_int("max_depth", 2, 12),
                  'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                  'min_child_weight':trial.suggest_float("min_child_weight", 1e0, 1e1, log=True),
                  'reg_alpha':trial.suggest_float("reg_alpha",  1e-6, 1e0, log=True),
                  'reg_lambda':trial.suggest_float("reg_lambda", 1e-5, 1e1, log=True),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=n_jobs, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=n_jobs, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def rf_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'n_estimators': trial.suggest_int("n_estimators", 50, 500),
                  'max_depth': trial.suggest_int("max_depth", 2, 12),
                  'min_samples_split':trial.suggest_float("min_samples_split", 0.002, 0.2),
                  'min_samples_leaf':trial.suggest_float("min_samples_leaf", 0.001, 0.2),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = RandomForestClassifier(random_state=42, n_jobs=n_jobs, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = RandomForestClassifier(random_state=42, n_jobs=n_jobs, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def ebm_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {'smoothing_rounds': trial.suggest_int("smoothing_rounds", 0, 100),
                  'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                  'interactions':trial.suggest_categorical("interactions", [0, '1x', '2x', '3x']),
                  'min_samples_leaf':trial.suggest_int("min_samples_leaf", 1, 12),
                  'interaction_smoothing_rounds': trial.suggest_int("interaction_smoothing_rounds", 0, 100),
                  'min_hessian':trial.suggest_float("min_hessian", 1e-6, 1e-1, log=True),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = ExplainableBoostingClassifier(random_state=42, n_jobs=n_jobs, **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = ExplainableBoostingClassifier(random_state=42, n_jobs=n_jobs, **study.best_params)

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def imn_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    idx_num_cat,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    nr_classes = np.unique(Y).shape[0]
    nr_features = X.shape[1]

    if nr_classes > 2:
        hidden_dim = np.logspace(np.log2(nr_features), np.log2(2*nr_features*nr_classes), num=3, base=2).astype(int)[1]
    else:
        hidden_dim = np.logspace(np.log2(nr_features), np.log2(2*nr_features), num=3, base=2).astype(int)[1]

    def objective(trial):

        params = {'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                'weight_decay':trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
                'weight_norm':trial.suggest_float("weight_norm", 1e-5, 1e-1, log=True),
                'dropout_rate':trial.suggest_float("dropout_rate", 0., 0.3),
                'nr_blocks':trial.suggest_int("nr_blocks", 0, 3),
                "num_emb_n_bins": trial.suggest_categorical("num_emb_n_bins", [4, 8, 12, 16, 24, 32, 48, 64])
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = IMNClassifier(seed=42, hidden_size=hidden_dim,
                                batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                                num_emb_dim=min(24, params['num_emb_n_bins']),
                                num_emb_version="B",
                                num_emb_activation=False,
                                num_emb_indices=numeric_idx,
                                **params)
            clf.fit(X_train_kf, Y_train_kf, X_val=X_val_kf, y_val=Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = IMNClassifier(seed=42, hidden_size=hidden_dim,
                            batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                            num_emb_dim=min(24, study.best_params['num_emb_n_bins']),
                            num_emb_version="B",
                            num_emb_activation=False,
                            num_emb_indices=numeric_idx,
                            **study.best_params)

    best_clf.fit(X_train, Y_train, X_val=X_val, y_val=Y_val)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def dtsemnet_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

                    
        params = {'depth': trial.suggest_int("depth", int(np.log2(np.unique(Y).shape[0]))+1, 12),
                'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
                'lambda_L1':trial.suggest_float("lambda_L1", 1e-6, 1e0, log=True),
                    }

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = DTSemNetClassifier(batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                                    random_state=42, **params)
            clf.fit(X_train_kf, Y_train_kf, X_val_kf, Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )


        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )


    best_clf = DTSemNetClassifier(batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
        random_state=42, 
        **study.best_params
    )

    best_clf.fit(X_train, Y_train, X_val, Y_val)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value



def gradtree_optuna_eval(
    X_train, Y_train, X_val, Y_val, feature_names, class_name,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    Y_train_df = pd.Series(Y_train, name=class_name)
    
    X_val_df = pd.DataFrame(X_val, columns=feature_names)
    Y_val_df = pd.Series(Y_val, name=class_name)

    X = pd.concat([X_train_df, X_val_df]).copy(deep=True)
    numeric_columns = [feature_names[i] for i in numeric_idx]
    if numeric_columns:
        X.loc[:, numeric_columns] = scaler.inverse_transform(
            X.loc[:, numeric_columns].to_numpy(dtype=np.float64))
    Y = pd.concat([Y_train_df, Y_val_df])

    params_grande = {                
                'n_estimators': 1,
                'learning_rate_weights': 0.001,

                'use_multi_estimator_lr': False,
                'estimator_lr_factors': None,

                'use_category_embeddings': False,
                'use_numeric_embeddings': False,
                'embedding_threshold': 1,
                'loo_cardinality': 10,

                'selected_variables': 0.8,
                'data_subset_fraction': 1.0,
                'bootstrap': False,
                'missing_values': False,

                'optimizer': 'adam',
                'cosine_decay_restarts': False,
                'reduce_on_plateau_scheduler': False,
                'label_smoothing': 0.0,
                'use_class_weights': False,
                'swa': False,
                'es_metric': False, 

                'epochs': 500,
                'batch_size': min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                'early_stopping_epochs': 30,

                'use_freq_enc': False,
                'use_robust_scale_smoothing': False,
                'problem_type': 'binary' if np.unique(Y).shape[0]==2 else 'multiclass',
                
                'random_seed': random_state,
                'verbose': 0,
            }

    def objective(trial):

        params = {'depth': trial.suggest_int("depth", 2, 12),
                # 'use_class_weights': trial.suggest_categorical("use_class_weights", [True, False]),
                'focal_loss': trial.suggest_categorical("focal_loss", [True, False]),
                'learning_rate_index': trial.suggest_float("learning_rate_index", 1e-4, 3e-1, log=True),
                'learning_rate_values':trial.suggest_float("learning_rate_values", 1e-4, 3e-1, log=True),
                'learning_rate_leaf':trial.suggest_float("learning_rate_leaf", 1e-4, 3e-1, log=True),  
                # 'dropout': trial.suggest_float("dropout", 0.0, 0.3)              
                 }

        params_grande.update(params)

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf = X.iloc[train_idx].copy(deep=True)
            X_val_kf = X.iloc[val_idx].copy(deep=True)
            if numeric_columns:
                fold_scaler = StandardScaler()
                X_train_kf.loc[:, numeric_columns] = fold_scaler.fit_transform(
                    X_train_kf.loc[:, numeric_columns].to_numpy(dtype=np.float64))
                X_val_kf.loc[:, numeric_columns] = fold_scaler.transform(
                    X_val_kf.loc[:, numeric_columns].to_numpy(dtype=np.float64))
            Y_train_kf, Y_val_kf = Y.iloc[train_idx], Y.iloc[val_idx]

            clf = GRANDE(params=params_grande)
            clf.fit(X_train_kf, Y_train_kf, X_val_kf, Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )


    params_grande.update(study.best_params)
    best_clf = GRANDE(params=params_grande)
    best_clf.fit(X_train_df, Y_train_df, X_val_df, Y_val_df)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def grande_optuna_eval(
    X_train, Y_train, X_val, Y_val, feature_names, real_feature_names, class_name, idx_num_cat,
    n_trials=50, timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    X_train_df = pd.concat([pd.from_dummies(X_train_df.iloc[:, num_cat], sep='=').astype(str) \
                    if len(num_cat)>1 else X_train_df.iloc[:, num_cat] for num_cat in idx_num_cat], axis=1)
    assert(np.all(np.array(X_train_df.columns) == np.array(real_feature_names)))
    Y_train_df = pd.Series(Y_train, name=class_name)
    
    X_val_df = pd.DataFrame(X_val, columns=feature_names)
    X_val_df = pd.concat([pd.from_dummies(X_val_df.iloc[:, num_cat], sep='=').astype(str) \
                    if len(num_cat)>1 else X_val_df.iloc[:, num_cat] for num_cat in idx_num_cat], axis=1)
    assert(np.all(np.array(X_val_df.columns) == np.array(real_feature_names)))
    Y_val_df = pd.Series(Y_val, name=class_name)

    X = pd.concat([X_train_df, X_val_df]).copy(deep=True)
    numeric_columns = [feature_names[i] for i in numeric_idx]
    if numeric_columns:
        X.loc[:, numeric_columns] = scaler.inverse_transform(
            X.loc[:, numeric_columns].to_numpy(dtype=np.float64))
    Y = pd.concat([Y_train_df, Y_val_df])

    params_grande = {                
                'n_estimators': 1,
                'learning_rate_weights': 0.001,

                'use_multi_estimator_lr': False,
                'estimator_lr_factors': None,

                'use_category_embeddings': False,
                'use_numeric_embeddings': False,
                'embedding_threshold': 1,
                'loo_cardinality': 10,

                'selected_variables': 0.8,
                'data_subset_fraction': 1.0,
                'bootstrap': False,
                'missing_values': False,

                'optimizer': 'adam',
                'cosine_decay_restarts': False,
                'reduce_on_plateau_scheduler': False,
                'label_smoothing': 0.0,
                'use_class_weights': False,
                'swa': False,
                'es_metric': False, 

                'epochs': 500,
                'batch_size': min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                'early_stopping_epochs': 30,

                'use_freq_enc': False,
                'use_robust_scale_smoothing': False,
                'problem_type': 'binary' if np.unique(Y).shape[0]==2 else 'multiclass',
                
                'random_seed': random_state,
                'verbose': 0,
            }

    def objective(trial):

        lr = trial.suggest_float("learning_rate_trees", 1e-4, 3e-1, log=True)

        params = {
                'n_estimators': trial.suggest_int("n_estimators", 50, 500),
                'depth': trial.suggest_int("depth", 2, 6),
                # 'use_class_weights': trial.suggest_categorical("use_class_weights", [True, False]),
                'focal_loss': trial.suggest_categorical("focal_loss", [True, False]),
                # 'learning_rate_index': trial.suggest_float("learning_rate_index", 1e-4, 3e-1, log=True),
                # 'learning_rate_values':trial.suggest_float("learning_rate_values", 1e-4, 3e-1, log=True),
                # 'learning_rate_leaf':trial.suggest_float("learning_rate_leaf", 1e-4, 3e-1, log=True), 
                'learning_rate_index': lr,
                'learning_rate_values': lr,
                'learning_rate_leaf': lr,
                'learning_rate_weights':trial.suggest_float("learning_rate_weights", 1e-4, 3e-1, log=True),   
                'dropout': trial.suggest_float("dropout", 0.0, 0.3)              
                 }

        params_grande.update(params)

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf = X.iloc[train_idx].copy(deep=True)
            X_val_kf = X.iloc[val_idx].copy(deep=True)
            if numeric_columns:
                fold_scaler = StandardScaler()
                X_train_kf.loc[:, numeric_columns] = fold_scaler.fit_transform(
                    X_train_kf.loc[:, numeric_columns].to_numpy(dtype=np.float64))
                X_val_kf.loc[:, numeric_columns] = fold_scaler.transform(
                    X_val_kf.loc[:, numeric_columns].to_numpy(dtype=np.float64))
            Y_train_kf, Y_val_kf = Y.iloc[train_idx], Y.iloc[val_idx]

            clf = GRANDE(params=params_grande)
            clf.fit(X_train_kf, Y_train_kf, X_val_kf, Y_val_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)

    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_params =  {
                'n_estimators': study.best_params["n_estimators"],
                'depth': study.best_params["depth"],
                # 'use_class_weights': study.best_params["use_class_weights"],
                'focal_loss': study.best_params["focal_loss"],
                'learning_rate_index': study.best_params["learning_rate_trees"],
                'learning_rate_values': study.best_params["learning_rate_trees"],
                'learning_rate_leaf': study.best_params["learning_rate_trees"],
                'learning_rate_weights': study.best_params["learning_rate_weights"],
                'dropout': study.best_params["dropout"]     
                 }

    params_grande.update(best_params)
    best_clf = GRANDE(params=params_grande)
    best_clf.fit(X_train_df, Y_train_df, X_val_df, Y_val_df)

    return study.trials_dataframe(), best_params, best_clf, study.best_value


def tabpfn_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, 
    timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()

    def objective(trial):

        params = {
             'n_estimators':trial.suggest_int("n_estimators", 1, 128),
             'softmax_temperature': trial.suggest_float("softmax_temperature", 1e-5, 1.0),
             'balance_probabilities': trial.suggest_categorical("balance_probabilities", [True, False]),
             'average_before_softmax': trial.suggest_categorical("average_before_softmax", [True, False])
                }                            

        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = TabPFNClassifier(random_state=42, ignore_pretraining_limits=True, 
                                device="cuda" if torch.cuda.is_available() else "cpu",
                                **params)
            clf.fit(X_train_kf, Y_train_kf)
            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)
    
    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )

    best_clf = TabPFNClassifier(random_state=42, ignore_pretraining_limits=True, 
                                device="cuda" if torch.cuda.is_available() else "cpu",
                                **study.best_params
    )

    best_clf.fit(X_train, Y_train)

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value


def tabnet_optuna_eval(
    X_train, Y_train, X_val, Y_val,
    n_trials=50, 
    timeout=9*60*60,
    random_state=42, n_jobs=-1, *, scaler, numeric_idx):
    """Tune with fold-local scaling; retain supplied scaling for the final fit.

    X_train and X_val must already use the shared scaler stored in ddict.
    Pass that fitted scaler and its numerical-column indices in the same order.
    Only the CV copies are inverse-transformed and standardized again.
    The four returned values and the final model's input coordinates are unchanged.
    """
    numeric_idx = list(numeric_idx)
    if (len(set(numeric_idx)) != len(numeric_idx) or
            any(isinstance(i, (bool, np.bool_)) or
                not isinstance(i, (int, np.integer)) or
                i < 0 or i >= X_train.shape[1] for i in numeric_idx)):
        raise ValueError("numeric_idx must contain unique valid column indices.")
    if numeric_idx:
        if scaler is None or not hasattr(scaler, 'n_features_in_'):
            raise ValueError("Pass the fitted ddict['scaler'] for numerical columns.")
        if scaler.n_features_in_ != len(numeric_idx):
            raise ValueError("numeric_idx must match the fitted scaler's column order and count.")


    X = np.concatenate([X_train, X_val]).astype(np.float64, copy=False)
    if numeric_idx:
        X[:, numeric_idx] = scaler.inverse_transform(X[:, numeric_idx])
    Y = np.concatenate([Y_train[:, None], Y_val[:, None]]).squeeze()


    class ce_loss(Metric):
        def __init__(self):
            self._name = "ce"
            self._maximize = False

        def __call__(self, y_true, y_score):
            return log_loss_from_proba(y_true, y_score)

    def objective(trial):

        params = {
             'n_d':trial.suggest_int("n_d", 8, 128),
             'n_steps':trial.suggest_int("n_steps", 3, 10),
             'gamma': trial.suggest_float("gamma", 1.0, 2.0),
            #  'momentum': trial.suggest_float("momentum",  0.01, 0.4),
             'lambda_sparse': trial.suggest_float("lambda_sparse",  1e-5, 1e-1, log=True),
             'learning_rate':trial.suggest_float("learning_rate", 1e-4, 3e-1, log=True),
             'weight_decay':trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
                }      

                              
        kf = StratifiedKFold(n_splits=4, shuffle=False)
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y)):
            
            X_train_kf, X_val_kf = X[train_idx].copy(), X[val_idx].copy()
            if numeric_idx:
                fold_scaler = StandardScaler()
                X_train_kf[:, numeric_idx] = fold_scaler.fit_transform(
                    X_train_kf[:, numeric_idx])
                X_val_kf[:, numeric_idx] = fold_scaler.transform(
                    X_val_kf[:, numeric_idx])
            Y_train_kf, Y_val_kf = Y[train_idx], Y[val_idx]

            clf = TabNetClassifier(seed=42,
                    n_a=params['n_d'],
                    optimizer_params={'lr': params['learning_rate'], 
                                      'weight_decay': params['weight_decay']},
                    verbose=0, 
                    device_name="cuda" if torch.cuda.is_available() else "cpu",
                    **{k:params[k] for k in params.keys() if k not in ['learning_rate', 'weight_decay']})

            clf.fit(X_train_kf, Y_train_kf,
                    eval_set=[(X_val_kf, Y_val_kf)], 
                    eval_metric=[ce_loss], 
                    max_epochs=500,
                    patience=30,
                    batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
                    virtual_batch_size=max(32, min(2048, 2**int(np.log2(X_train.shape[0]/10)))//8)
            )

            Y_pred_kf = clf.predict_proba(X_val_kf)
            scores.append(log_loss_from_proba(Y_val_kf, Y_pred_kf) )

        return np.mean(scores)
    
    study = create_tabular_study()
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
    )


    best_clf = TabNetClassifier(seed=42,
                        n_a=study.best_params['n_d'],
                        optimizer_params={'lr': study.best_params['learning_rate'], 
                                          'weight_decay': study.best_params['weight_decay']},
                        verbose=0, 
                        device_name="cuda" if torch.cuda.is_available() else "cpu",
                        **{k:study.best_params[k] for k in study.best_params.keys() 
                                if k not in ['learning_rate', 'weight_decay']})

    best_clf.fit(X_train, Y_train,
                    eval_set=[(X_val, Y_val)], 
                    eval_metric=[ce_loss], 
                    max_epochs=500,
                    patience=30,
                    batch_size=min(2048, 2**int(np.log2(X_train.shape[0]/10))),
                    virtual_batch_size=max(32, min(2048, 2**int(np.log2(X_train.shape[0]/10)))//8)
    )

    return study.trials_dataframe(), study.best_params, best_clf, study.best_value

################### RULES ##################################################################


import json
from collections import defaultdict
import copy


def vector2dict(x, feature_names):
    return {k: v for k, v in zip(feature_names, x)}


def record2str(x, feature_names, numeric_columns):
    xd = vector2dict(x, feature_names)
    s = '{ '
    for att, val in xd.items():
        if att not in numeric_columns and val == 0.0:
            continue
        if att in numeric_columns:
            s += '%s = %s, ' % (att, val)
        else:
            att_split = att.split('=')
            s += '%s = %s, ' % (att_split[0], att_split[1])

    s = s[:-2] + ' }'
    return s


class Condition(object):

    def __init__(self, att, op, thr, is_continuous=True):
        self.att = att
        self.op = op
        self.thr = thr
        self.is_continuous = is_continuous

    def __str__(self):
        if self.is_continuous:
            return '%s %s %.2f' % (self.att, self.op, self.thr)
        else:
            att_split = self.att.split('=')
            sign = '=' if self.op == '>' else '!='
            return '%s %s %s' % (att_split[0], sign, att_split[1])

    def __eq__(self, other):
        return self.att == other.att and self.op == other.op and self.thr == other.thr

    def __hash__(self):
        return hash(str(self))


class Rule(object):

    def __init__(self, premises, cons, class_name):
        self.premises = premises
        self.cons = cons
        self.class_name = class_name

    def _pstr(self):
        return '{ %s }' % (', '.join([str(p) for p in self.premises]))

    def _cstr(self):
        if not isinstance(self.class_name, list):
            return '{ %s: %s }' % (self.class_name, self.cons)
        else:
            return '{ %s }' % self.cons

    def __str__(self):
        return '%s --> %s' % (self._pstr(), self._cstr())

    def __eq__(self, other):
        return self.premises == other.premises and self.cons == other.cons

    def __len__(self):
        return len(self.premises)

    def __hash__(self):
        return hash(str(self))

    def is_covered(self, x, feature_names):
        xd = vector2dict(x, feature_names)
        for p in self.premises:
            if p.op == '<=' and xd[p.att] > p.thr:
                return False
            elif p.op == '>' and xd[p.att] <= p.thr:
                return False
        return True


def json2cond(obj):
    return Condition(obj['att'], obj['op'], obj['thr'], obj['is_continuous'])


def json2rule(obj):
    premises = [json2cond(p) for p in obj['premise']]
    cons = obj['cons']
    class_name = obj['class_name']
    return Rule(premises, cons, class_name)


def get_rule(x, dt, feature_names, class_name, class_values, numeric_columns):

    x = x.reshape(1, -1)
    feature = dt.tree_.feature
    threshold = dt.tree_.threshold

    leave_id = dt.apply(x)
    node_index = dt.decision_path(x).indices

    premises = list()
    for node_id in node_index:
        if leave_id[0] == node_id:
            break
        else:
            op = '<=' if x[0][feature[node_id]] <= threshold[node_id] else '>'
            att = feature_names[feature[node_id]]
            thr = threshold[node_id]
            iscont = att in numeric_columns
            premises.append(Condition(att, op, thr, iscont))

    dt_outcome = dt.predict(x)[0]
    cons = class_values[int(dt_outcome)]
    premises = compact_premises(premises)
    return Rule(premises, cons, class_name)


def compact_premises(plist):
    att_list = defaultdict(list)
    for p in plist:
        att_list[p.att].append(p)

    compact_plist = list()
    for att, alist in att_list.items():
        if len(alist) > 1:
            min_thr = None
            max_thr = None
            for av in alist:
                if av.op == '<=':
                    max_thr = min(av.thr, max_thr) if max_thr is not None else av.thr
                elif av.op == '>':
                    min_thr = max(av.thr, min_thr) if min_thr is not None else av.thr

            if max_thr is not None:
                compact_plist.append(Condition(att, '<=', max_thr))

            if min_thr is not None:
                compact_plist.append(Condition(att, '>', min_thr))
        else:
            compact_plist.append(alist[0])
    return compact_plist


def get_rule_explanation_complete(X_test, cuts_pred, feature_names):

    rule_dict_list = []

    for x, r in zip(X_test, cuts_pred):

        rule_dict = {}

        for feat_idx, feat_name in enumerate(feature_names):

            rule_dict[(feat_name, '<=')] = np.inf
            rule_dict[(feat_name, '>')] = -np.inf

            if feat_idx in r.keys():
                vals = r[feat_idx]
            
                for val in np.sort(vals):
                    if x[feat_idx]<=val:
                        rule_dict[(feat_name, '<=')] = val
                        break
                for val in np.sort(vals)[::-1]:
                    if x[feat_idx]>val:
                        rule_dict[(feat_name, '>')] = val
                        break

        rule_dict_list.append(rule_dict)

    return rule_dict_list
    

def get_rule_explanation_all(X_test, dt, feature_names, class_name, class_values, numeric_columns, get_values=False):

    rules = [get_rule(x, dt, feature_names, class_name, class_values, feature_names) for x in X_test]

    explanation_mask_list = [] 
    explanation_dict_list = []

    for idx,rule in enumerate(rules):

        explanation_mask = list()
        explanation_dict = dict()
        rule_premise = defaultdict(float)
        for p in rule.premises:
            sign = 1 if p.op == '>' else -1
            val = sign * p.thr
            rule_premise[p.att] += val

            explanation_dict[(p.att, p.op)] = p.thr

        for feature in sorted(feature_names):
            if not get_values:
                val = 1 if feature in rule_premise else 0
                explanation_mask.append(val)
            else:
                val = rule_premise[feature] if feature in rule_premise else 0.0
                explanation_mask.append(val)
    
            if (feature, '<=') not in explanation_dict:
                explanation_dict[(feature, '<=')] = np.inf
            if (feature, '>') not in explanation_dict:
                explanation_dict[(feature, '>')] = -np.inf
    
        explanation_mask = np.array(explanation_mask)
        explanation_mask_list.append(explanation_mask)
        explanation_dict_list.append(explanation_dict)

    return explanation_mask_list, explanation_dict_list


def simplify_rule_complete(expl_dict):
    expl_dict_new = {}
    for (att, op), val in expl_dict.items():
        if val not in [np.inf, -np.inf]:
            expl_dict_new[(att, op)] = val
    return expl_dict_new

def fix_cat_rule_complete(expl_dict, feature_names, numeric_idx):
    expl_dict_new = {}
    for (att, op) in expl_dict:
        val = expl_dict[(att, op)]
        expl_dict_new[(att, op)] = val
        if val not in [np.inf, -np.inf]:
            idx = feature_names.index(att)
            if idx not in numeric_idx:
                if op=='>':
                    assert(val<=(1.+1e-3))
                    if val<0.:
                        expl_dict_new[(att, op)] =-np.inf
                else:
                    assert(val>=(0.-1e-3))
                    if val>1.:
                        expl_dict_new[(att, op)] = np.inf

    return expl_dict_new


def inverse_transform_rule_complete(expl_dict, scaler, feature_names, numeric_idx):
    expl_dict_new = {}
    for (att, op), val in expl_dict.items():
        expl_dict_new[(att, op)] = val
        if val not in [np.inf, -np.inf]:
            idx = feature_names.index(att)
            if idx in numeric_idx:
                idx_scaler = StandardScaler()
                idx_scaler.mean_, idx_scaler.scale_ = scaler.mean_[numeric_idx.index(idx)], scaler.scale_[numeric_idx.index(idx)] 
                expl_dict_new[(att, op)] = idx_scaler.inverse_transform(np.array([[val]]))[0][0]
            
    return expl_dict_new


def mixed_distance(XA, XB, idx_cat, idx_num, metric=('neuclidean', 'hamming')):
    metric_continuous = metric[0]
    metric_categorical = metric[1]

    def neuclidean(x, y):
        return 0.5 * np.linalg.norm(x-y)**2 /(np.linalg.norm(x)**2 + np.linalg.norm(y)**2)
        
    if metric_continuous=='neuclidean':
        metric_continuous = lambda u,v: neuclidean(u, v) 

    if len(idx_cat)>0:
        dist_categorical = cdist(XA[:, idx_cat], XB[:, idx_cat],
                             metric=metric_categorical)
        ratio_categorical = len(idx_cat) / (len(idx_cat)+len(idx_num))
        dist = ratio_categorical * dist_categorical

        if len(idx_num)>0:
            dist_continuous = cdist(XA[:, idx_num], XB[:, idx_num],
                                metric=metric_continuous)
            ratio_continuous = len(idx_num) / (len(idx_cat)+len(idx_num))
            dist += ratio_continuous * dist_continuous 
    else:
        dist = cdist(XA, XB, metric=metric_continuous)

    return dist


def rule_based_similarity_complete(a, b, p=1):
    score = 0.0
    features = set(a.keys() | b.keys())
    den = 0
    for f in features:
        default = np.inf if f[1] == '<=' else -np.inf

        v_a = a[f] if f in a else default
        v_b = b[f] if f in b else default

        if (v_a == v_b and v_a == np.inf) or (v_a == v_b and v_a == -np.inf):
            continue
        den += 1
        if p==2:
            val = 1 / (1 + (v_a - v_b)**2)
        elif p==1:
            val = 1 / (1 + np.abs(v_a - v_b))
        elif p==0:
            val = (1. if v_a == v_b else 0.)

        score += val
    if den > 0:
        score = score / den
    if p==0:
        score = float(score==1.)
    return score

def stability_eval(X, Y, R, KNN_dist, KNN_idx, esim_fn):

    measure = []
    for i, (x, neigh_dist, neigh_idx) in enumerate(zip(X, KNN_dist, KNN_idx)):
        stability = [(esim_fn(R[i], R[n])) if Y[n]==Y[i] else np.nan for d,n in zip(neigh_dist[1:], neigh_idx[1:])]
        measure.append(stability)
    return np.asarray(measure, dtype=float)

def precision_eval(X, Y, R, KNN_dist, KNN_idx, feature_names):

    def is_valid(x, r, feature_names):

        for feat_idx, feat_name in enumerate(feature_names):

            if (feature_names[feat_idx], '<=') in r.keys():
                val_up = r[(feature_names[feat_idx], '<=')]
                if val_up != np.inf:
                    if x[feat_idx] > val_up:
                        return False
                    
            if (feature_names[feat_idx], '>') in r.keys():
                val_down = r[(feature_names[feat_idx], '>')]
                if val_down != -np.inf:
                    if x[feat_idx] <= val_down:
                        return False

        return True
          
    measure = []
    for i, (x, neigh_dist, neigh_idx) in enumerate(zip(X, KNN_dist, KNN_idx)):
        assert(is_valid(X[i], R[i], feature_names))
  
        precision = [int(is_valid(X[n], R[i], feature_names) and Y[n]==Y[i])
                        for d,n in zip(neigh_dist[1:], neigh_idx[1:])]
        precision_norm = [int(is_valid(X[n], R[i], feature_names)) for d,n in zip(neigh_dist[1:], neigh_idx[1:])]
        measure.append(np.cumsum(precision)/(np.cumsum(precision_norm)+1e-15))
    return np.asarray(measure, dtype=float)


def coverage_eval(X, Y, R, KNN_dist, KNN_idx, feature_names):

    def is_valid(x, r, feature_names):

        for feat_idx, feat_name in enumerate(feature_names):

            if (feature_names[feat_idx], '<=') in r.keys():
                val_up = r[(feature_names[feat_idx], '<=')]
                if val_up != np.inf:
                    if x[feat_idx] > val_up:
                        return False
                    
            if (feature_names[feat_idx], '>') in r.keys():
                val_down = r[(feature_names[feat_idx], '>')]
                if val_down != -np.inf:
                    if x[feat_idx] <= val_down:
                        return False

        return True
          
    measure = []
    for i, (x, neigh_dist, neigh_idx) in enumerate(zip(X, KNN_dist, KNN_idx)):
        assert(is_valid(X[i], R[i], feature_names))
        
        coverage = [int(is_valid(X[n], R[i], feature_names))
                        for d,n in zip(neigh_dist[1:], neigh_idx[1:])]
        coverage_norm = [1 for d,n in zip(neigh_dist[1:], neigh_idx[1:])]
        measure.append(np.cumsum(coverage)/(np.cumsum(coverage_norm)))
    return np.asarray(measure, dtype=float)