from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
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
from sklearn.tree import DecisionTreeClassifier
from treeple.tree import ObliqueDecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'models'))
PROCESSED = os.path.join(ROOT, 'processed')
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(PROCESSED, exist_ok=True)
import data_utils
from utils import log_loss_from_proba, create_tabular_study, logistic_optuna_eval, dectree_optuna_eval, obliquetree_optuna_eval

model_name = 'interpretable'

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

        df_lreg, params_lreg, clf_lreg, val_lreg_score = logistic_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=-1, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
        df_dtree, params_dtree, clf_dtree, val_dtree_score = dectree_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=-1, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
        df_otree, params_otree, clf_otree, val_otree_score = obliquetree_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=-1, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
       
        
        d_input_dfs = {'logreg': df_lreg,
                        'cdt': df_dtree,
                        'qdt': df_otree,
                        }
        
        d_input_params = {
                        'logreg': params_lreg,
                        'cdt': params_dtree,
                        'qdt': params_otree,
                        }

        d_input_class = {
                        'logreg':(clf_lreg.predict_proba(X_train), clf_lreg.predict_proba(X_test)),
                        'cdt':(clf_dtree.predict_proba(X_train), clf_dtree.predict_proba(X_test)),
                        'qdt':(clf_otree.predict_proba(X_train), clf_otree.predict_proba(X_test)),
                        }
        
        d_input_models = {
                        'logreg': clf_lreg,
                        'cdt': clf_dtree,
                        'qdt': clf_otree,
                        }

        d['optuna_df_gt'] = d_input_dfs
        d['input_params_gt'] = d_input_params
        d['input_class_gt'] = d_input_class 
        d['input_models_gt'] = d_input_models 

        pickle.dump(d, open(result_path, 'wb'))


                            
