import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
import pandas as pd
from typing import Callable
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold, KFold
#import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import make_scorer, f1_score, accuracy_score, roc_auc_score, precision_score, confusion_matrix, ConfusionMatrixDisplay, recall_score
import streamlit as st


#data = st.session_state['data']
#analisis de distribucion
#print(target['target'].value_counts())
#print(target['target'].value_counts(normalize=True) * 100) 
#print(data.describe())
#correlation matrix
#target = data.drop('target', axis=1)
#print('debug', target.describe())
#correlation_matrix = target.corr('pearson')




'''param_grid = [
    {'C': [0.01, 0.1, 1, 10], 'gamma': [2, 1, 0.1, 0.01, 0.0001], 'kernel': ['linear']},
    {'C': [0.01, 0.1, 1, 10], 'gamma': [2, 1, 0.1, 0.01, 0.0001], 'kernel': ['rbf']},
    {'C': [0.01, 0.1, 1, 10], 'gamma': [2, 1, 0.1, 0.01, 0.0001], 'kernel': ['poly']},
    {'C': [0.01, 0.1, 1, 10], 'gamma': [2, 1, 0.1, 0.01, 0.0001], 'kernel': ['sigmoid']},
]


# Seleccionar características con baja correlación
corr_threshold = 0.9
upper_triangle = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
high_corr_features = [column for column in upper_triangle.columns if any(upper_triangle[column] > corr_threshold)]

print(f'Características eliminadas debido a alta correlación: {high_corr_features}')

svc = svm.SVC()
grid_search = GridSearchCV(svc, param_grid=param_grid, scoring='f1', cv=5, n_jobs=-1)
grid_search.fit(data, target.values.ravel())
best_params = grid_search.best_params_
print(f'Best params found: {best_params}')'''

def scale_data_selected(x_train, x_test, scaler_func:Callable):
    
    scaler = scaler_func()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    st.write(pd.DataFrame(x_train_scaled).describe())
    return x_train_scaled, x_test_scaled

def train_svm_no_gridsearch(x_train, y_train, C, gamma, kernel):
    st.subheader('Training started...')
    svc = svm.SVC(C=C, gamma=gamma, kernel=kernel, random_state=42)

    stratified_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_results = cross_val_score(svc, x_train, y_train.values.ravel(), cv=stratified_kfold, verbose=1, scoring='f1')

    svc.fit(x_train, y_train.values.ravel())
    return svc, cv_results


def get_svm_metrics(x_test, y_test, cv_results, svc):
    predict = svc.predict(x_test)
    score_f1 = f1_score(y_test, predict)
    precision = precision_score(y_test, predict)
    accuracy = accuracy_score(y_test, predict)
    rauc_score = roc_auc_score(y_test, predict)
    conf_matrix = confusion_matrix(y_test, predict)
    recall = recall_score(y_test, predict)

    st.write(f'Max f1-score for cross validation splits selected: {max(cv_results)}')
    st.write(f'f1 score using SVM after fitted: {score_f1}')
    st.write(f'precision on SVM was: {precision}')
    st.write(f'accuracy on SVM was: {accuracy}')
    st.write(f'recall on SVM was: {recall}')
    st.write(f'ROC-AUC score on SVM was: {rauc_score}')

    display_graph(conf_matrix)
    
    
    
def display_graph(c_matrix=None):
    if c_matrix is not None:
        fig, ax = plt.subplots()
        sns.heatmap(c_matrix, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Real')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
    