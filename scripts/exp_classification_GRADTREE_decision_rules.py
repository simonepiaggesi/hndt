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

os.environ["CUDA_VISIBLE_DEVICES"]="0"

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
import torch
from grande import GRANDE

from utils import get_rule_explanation_all, inverse_transform_rule_complete, get_rule_explanation_complete, rule_based_similarity_complete
from utils import stability_eval, precision_eval, coverage_eval, mixed_distance
from explain_gradtree import explain_gradtree_path, decode_parallel_rule_complete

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
        categorical_columns = list(np.array(feature_names)[categoric_idx])
        
        test_kneigh_eu_input = NearestNeighbors(n_neighbors=30+1, algorithm="brute", metric=lambda u,v : \
                        mixed_distance(u[None, :], v[None, :], categoric_idx, numeric_idx, metric=('neuclidean', 'hamming')).ravel()[0]).fit(X_test0)
        test_kneigh_eu_scaled = NearestNeighbors(n_neighbors=30+1, algorithm="brute", metric=lambda u,v : \
                        mixed_distance(u[None, :], v[None, :], categoric_idx, numeric_idx, metric=('neuclidean', 'hamming')).ravel()[0]).fit(X_test)

        knn_dist0, knn_idx0 = test_kneigh_eu_input.kneighbors(X_test0)
        knn_dist, knn_idx = test_kneigh_eu_scaled.kneighbors(X_test)

   
        folder_path = RESULTS + os.sep
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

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

                'epochs': 1,
                'batch_size': min(2048, 2**int(np.log2(X_train.shape[0]/10))), 
                'early_stopping_epochs': 30,
                'problem_type' : 'binary' if np.unique(list(y_train)+list(y_val)).shape[0]==2 else 'multiclass',

                'use_freq_enc': False,
                'use_robust_scale_smoothing': False,
                
                'random_seed': 42,
                'verbose': 0,
            }

        X_train_df = pd.DataFrame(X_train, columns=ddict['feature_names'])
        y_train_df = pd.Series(y_train, name=ddict['class_name'])

        X_val_df = pd.DataFrame(X_val, columns=ddict['feature_names'])
        y_val_df = pd.Series(y_val, name=ddict['class_name'])

        X_test_df = pd.DataFrame(X_test, columns=ddict['feature_names'])
        y_test_df = pd.Series(y_test, name=ddict['class_name'])
        
        tree_model = 'gradtree'
        result_path = folder_path + f'{dataset_name}_nobb_-_-_{tree_model}_metrics.{repeat}.p'
        d = pickle.load(open(result_path, 'rb'))
        print(result_path)

        rules_path = folder_path + f'{dataset_name}_nobb_-_-_{tree_model}_rules.{repeat}.p'

        best_params = d['input_params_gt'][tree_model]
        params_grande.update(best_params)
        best_clf=GRANDE(params=params_grande)
        best_clf.fit(X_train_df, y_train_df, X_val_df, y_val_df)
        best_clf.model.load_state_dict(torch.load(folder_path+f'{dataset_name}_nobb_-_-_{tree_model}_model.{repeat}.pt', map_location=('cuda' if torch.cuda.is_available() else 'cpu')))

        y_test_pred = best_clf.predict(X_test_df)

        with torch.no_grad():
            local_feat = best_clf.model.split_index_array[0].argmax(dim=-1)
            global_feat = best_clf.model.features_by_estimator[0][local_feat].cpu().numpy()

        W_eff = np.zeros((best_clf.model.internal_node_num_, best_clf.model.number_of_variables), dtype=np.float32)
        W_eff[np.arange(best_clf.model.internal_node_num_), global_feat] = 1

        best_clf._explainer_verbose = False
        dtd = {'feature_names': ['z'+str(i) for i in range(best_clf.model.internal_node_num_)],
                'original_feature_names': ['x'+str(j) for j in range(X_train.shape[1])],
                'weight_names': [['w_'+str(i)+'_'+str(j) for j in range(X_train.shape[1])] for i in range(best_clf.model.internal_node_num_)],                    
                }

        feature_names = dtd['original_feature_names']

        scaled_paths_list = [explain_gradtree_path(best_clf, X_test_df.iloc[i], X_train_raw=X_train_df,
                                binary_feature_columns=categorical_columns) for i,x in enumerate(X_test_df.values)]    
        scaled_rules_list = [{('z'+str(p['node']), p['operator']): p['threshold_raw']
                             for p in scaled_paths_list[i]['path']} for i,x in enumerate(X_test_df.values)]
        W_test = [W_eff for i,x in enumerate(X_test_df.values)]
        scaled_rules_list = [decode_parallel_rule_complete(x, w, e, dtd) for x,w,e in zip(X_test_df.values, W_test, scaled_rules_list)]
        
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






            

                                
