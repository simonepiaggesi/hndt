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

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier, AdaBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'models'))
PROCESSED = os.path.join(ROOT, 'processed')
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(PROCESSED, exist_ok=True)
import data_utils
from utils import log_loss_from_proba, create_tabular_study, catb_optuna_eval, rf_optuna_eval, xgb_optuna_eval

model_name = 'ensemble'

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


        df_rf, params_rf, clf_rf, val_rf_score = rf_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=36, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
        df_xgb, params_xgb, clf_xgb, val_xgb_score = xgb_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=36, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
        df_catb, params_catb, clf_catb, val_catb_score = catb_optuna_eval(X_train, y_train, X_val, y_val, n_jobs=36, scaler=ddict['scaler'], numeric_idx=ddict.get('numeric_idx', [i for i, name in enumerate(ddict['feature_names']) if name in ddict['numeric_columns']]))
       
        d_input_dfs = {'RF': df_rf,
                        'XGB': df_xgb,
                        'CATB': df_catb,
                        }
        
        d_input_params = {'RF': params_rf,
                        'XGB': params_xgb,
                        'CATB': params_catb,
                        }

        d_input_class = {'RF':(clf_rf.predict_proba(X_train), clf_rf.predict_proba(X_test)),
                        'XGB':(clf_xgb.predict_proba(X_train), clf_xgb.predict_proba(X_test)),
                        'CATB':(clf_catb.predict_proba(X_train), clf_catb.predict_proba(X_test)),
                        }

        d_input_models = {'RF': clf_rf,
                        'XGB': clf_xgb,
                        'CATB': clf_catb,
                        }
        
        d['optuna_df_gt'] = d_input_dfs
        d['input_params_gt'] = d_input_params
        d['input_class_gt'] = d_input_class 
        d['input_models_gt'] = d_input_models 
        
        pickle.dump(d, open(result_path, 'wb'))


                            
