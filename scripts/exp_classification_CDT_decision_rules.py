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

os.environ["CUDA_VISIBLE_DEVICES"]="-1"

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
import data_utils
from utils import get_rule_explanation_all, inverse_transform_rule_complete, get_rule_explanation_complete, rule_based_similarity_complete
from utils import stability_eval, precision_eval, coverage_eval, mixed_distance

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
        numeric_idx = [f[0] for f in idx_num_cat if len(f)==1]
        categoric_idx = [c for f in idx_num_cat for c in f if len(f)>1]

        X_train0 = X_train.copy()
        X_test0 = X_test.copy()
        if len(numeric_idx)>0:
            X_train0[:, numeric_idx] = ddict['scaler'].inverse_transform(X_train0[:, numeric_idx])
            X_test0[:, numeric_idx] = ddict['scaler'].inverse_transform(X_test0[:, numeric_idx])

        feature_names = ddict['feature_names']
        
        test_kneigh_eu_input = NearestNeighbors(n_neighbors=30+1, algorithm="brute", metric=lambda u,v : \
                        mixed_distance(u[None, :], v[None, :], categoric_idx, numeric_idx, metric=('neuclidean', 'hamming')).ravel()[0]).fit(X_test0)
        test_kneigh_eu_scaled = NearestNeighbors(n_neighbors=30+1, algorithm="brute", metric=lambda u,v : \
                        mixed_distance(u[None, :], v[None, :], categoric_idx, numeric_idx, metric=('neuclidean', 'hamming')).ravel()[0]).fit(X_test)

        knn_dist0, knn_idx0 = test_kneigh_eu_input.kneighbors(X_test0)
        knn_dist, knn_idx = test_kneigh_eu_scaled.kneighbors(X_test)
   
        folder_path = RESULTS + os.sep
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        tree_model = 'cdt'
        result_path = folder_path + f'{dataset_name}_nobb_-_-_interpretable_metrics.{repeat}.p'
        d = pickle.load(open(result_path, 'rb'))
        print(result_path)

        clf_dtree  = d['input_models_gt'][tree_model] 

        rules_path = folder_path + f'{dataset_name}_nobb_-_-_{tree_model}_rules.{repeat}.p'

        y_test_pred = clf_dtree.predict(X_test)

        _, scaled_rules_list = get_rule_explanation_all(X_test, clf_dtree, 
                                                feature_names, ddict['class_name'], ddict['class_values'], feature_names)

        rules_list = [{(att, op): val for (att, op), val in inverse_transform_rule_complete(ex, ddict['scaler'], 
                                                        feature_names, numeric_idx).items()} for ex in scaled_rules_list]

        d_input_rules = {tree_model: {}}
        d_input_rules[tree_model]['input_rules_gt'] = (rules_list, scaled_rules_list)
                                                                
        d_input_rules[tree_model]['input_stability_gt'] = stability_eval(X_test0, y_test_pred, scaled_rules_list, knn_dist0, knn_idx0,
                                                                                                    lambda u,v: rule_based_similarity_complete(u, v, p=1) )
        d_input_rules[tree_model]['scaled_stability_gt'] = stability_eval(X_test, y_test_pred, scaled_rules_list, knn_dist, knn_idx,
                                                                                                    lambda u,v: rule_based_similarity_complete(u, v, p=1) )

        d_input_rules[tree_model]['input_precision_gt'] = precision_eval(X_test, y_test_pred, scaled_rules_list, knn_dist0, knn_idx0, feature_names)          
        d_input_rules[tree_model]['scaled_precision_gt'] = precision_eval(X_test, y_test_pred, scaled_rules_list, knn_dist, knn_idx, feature_names)  
                                                
        d_input_rules[tree_model]['input_coverage_gt'] = coverage_eval(X_test, y_test_pred, scaled_rules_list, knn_dist0, knn_idx0, feature_names)    
        d_input_rules[tree_model]['scaled_coverage_gt'] = coverage_eval(X_test, y_test_pred, scaled_rules_list, knn_dist, knn_idx, feature_names)  
               

        pickle.dump(d_input_rules, open(rules_path, 'wb'))






            

                                
