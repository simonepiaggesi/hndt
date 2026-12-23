from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"

import pandas as pd
import pickle
pd.set_option('display.max_columns', None)
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn import datasets, svm
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors, LocalOutlierFactor
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, ParameterGrid, train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import pearsonr, spearmanr
from numpy.random import default_rng
from collections import Counter
from sklearn.cluster import KMeans
from numpy.linalg import norm
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'models'))
PROCESSED = os.path.join(ROOT, 'processed')
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(PROCESSED, exist_ok=True)
import torch
from grande import GRANDE
import data_utils
from utils import log_loss_from_proba, create_tabular_study, grande_optuna_eval

model_name = 'grande'

for dataset_name in ['sonar','ecoli','ionosphere','home','breast','australian','diabetes','titanic','german','yeast','ctg','aids',
                     'churn','bank','spam','wine','compas','fico','drybean','adult']:

    print(dataset_name)

    for repeat in range(1):

        data_dict_file = os.path.join(PROCESSED, f'{dataset_name}_data_dict.{repeat}.p')
        if not os.path.isfile(data_dict_file):
            ddict = data_utils.get_tabular_dataset(dataset_name, random_state=repeat)
            pickle.dump(ddict, open(data_dict_file, 'wb'))
        else:
            ddict = pickle.load(open(data_dict_file, 'rb'))

        X_train, y_train = (ddict['X_train'].copy(), ddict['y_train'].copy())
        X_val, y_val = (ddict['X_val'].copy(), ddict['y_val'].copy())
        X_test, y_test = (ddict['X_test'].copy(), ddict['y_test'].copy())

        features_map = ddict['features_map']
        idx_num_cat = [list(d.values()) for i,d in features_map.items()]

        folder_path = RESULTS + os.sep
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        result_path = folder_path + f'{dataset_name}_nobb_-_-_{model_name}_metrics.{repeat}.p'

        if os.path.isfile(result_path):
            continue
        else:
            d = {}

        print(result_path)

        study_df, best_params, best_clf, _ = grande_optuna_eval(X_train, y_train, X_val, y_val, ddict['feature_names'], ddict['real_feature_names'], ddict['class_name'], idx_num_cat, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))

        print(result_path)

        X_train = pd.DataFrame(X_train, columns=ddict['feature_names'])
        X_train = pd.concat([pd.from_dummies(X_train.iloc[:, num_cat], sep='=').astype(str) \
                        if len(num_cat)>1 else X_train.iloc[:, num_cat] for num_cat in idx_num_cat], axis=1)
        assert(np.all(np.array(X_train.columns) == np.array(ddict['real_feature_names'])))
        y_train = pd.Series(y_train, name=ddict['class_name'])

        X_test = pd.DataFrame(X_test, columns=ddict['feature_names'])
        X_test = pd.concat([pd.from_dummies(X_test.iloc[:, num_cat], sep='=').astype(str) \
                        if len(num_cat)>1 else X_test.iloc[:, num_cat] for num_cat in idx_num_cat], axis=1)
        assert(np.all(np.array(X_test.columns) == np.array(ddict['real_feature_names'])))
        y_test = pd.Series(y_test, name=ddict['class_name'])

        d_input_dfs = {model_name: study_df}
        d_input_params = {model_name: best_params}
        d_input_class = {model_name: (best_clf.predict_proba(X_train), best_clf.predict_proba(X_test))}

        model_path = folder_path + f'{dataset_name}_nobb_-_-_{model_name}_model.{repeat}.pt'
        torch.save(best_clf.model.state_dict(), model_path) 

        d['optuna_df_gt'] = d_input_dfs
        d['input_params_gt'] = d_input_params
        d['input_class_gt'] = d_input_class
            
        pickle.dump(d, open(result_path, 'wb'))