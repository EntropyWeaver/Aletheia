import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
    
SCALERS = {
    'StandardScaler': StandardScaler,
    'MinMaxScaler': MinMaxScaler,
    'MaxAbsScaler': MaxAbsScaler,
    'RobustScaler': RobustScaler
}

def scale_data(scaler_name, x_train, x_test):
    '''Applies selected scaler to x_train, x_test
    If scaler_name is Nonetype, it doesn't
    '''
    
    if scaler_name is None:
        return x_train, x_test
    else:
        scaler = SCALERS[scaler_name]()
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)
        return x_train_scaled, x_test_scaled
    
def evaluate_model(model, X_test, y_test, cv_scores=None):
    """
    Muestra y retorna varias métricas de clasificación:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC (binario)
    - Matriz de confusión
    cv_scores: si vienes de cross_val_score, se puede pasar para mostrar el CV F1 máximo.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        roc_auc = roc_auc_score(y_test, y_pred)
    except ValueError:
        # Si es multi-clase y no binario, roc_auc_score podría fallar
        roc_auc = None

    conf_mat = confusion_matrix(y_test, y_pred)
    
    
    # Mostrar en Streamlit
    if cv_scores is not None:
        st.write(f"**CV F1-score (max)**: {cv_scores.max():.4f}")
    st.write(f"**Accuracy**: {acc:.4f}")
    st.write(f"**Precision**: {prec:.4f}")
    st.write(f"**Recall**: {rec:.4f}")
    st.write(f"**F1-score**: {f1:.4f}")
    if roc_auc is not None:
        st.write(f"**ROC-AUC**: {roc_auc:.4f}")

    plot_conf_matrix(conf_mat)

    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': conf_mat
    }
    
def plot_conf_matrix(conf_mat:np.ndarray):
    
    if conf_mat is not None \
        and isinstance(conf_mat, np.ndarray) \
        and conf_mat.size != 0:
        # Matriz de confusión
        fig, ax = plt.subplots()
        sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Real')
        ax.set_title('Confusion Matrix')
        st.pyplot(fig)
    else:
        return
              
def train_svm_no_gridsearch(X_train, y_train, C=1.0, gamma='scale', kernel='rbf'):
    """
    Entrena SVM con StratifiedKFold para mostrar un CV F1-score.
    Retorna: (modelo entrenado, array de cross_val_scores)
    """
    svc = SVC(C=C, gamma=gamma, kernel=kernel, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(svc, X_train, y_train, cv=skf, scoring='f1')
    svc.fit(X_train, y_train)
    return svc, cv_scores

def train_svm_gridsearch(x_train, y_train, param_grid):
    '''GridSearchCV for SVM.
    param_grid is a dict with values lists:
    {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'kernel': ['linear', 'rbf', 'poly', 'sigmoid']}
    '''
    y_train = y_train.values.ravel()
    svc = SVC()
    grid_search = GridSearchCV(svc, param_grid=param_grid, cv=5, n_jobs=-1)
    grid_search.fit(x_train, y_train)
    return grid_search.best_estimator_, grid_search

def train_random_forest_no_gridsearch(X_train, y_train, n_estimators=100, max_depth=None):
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=skf, scoring='f1')
    rf.fit(X_train, y_train)
    return rf, cv_scores

def train_rf_gridsearch(x_train, y_train, param_grid):
    
    y_train = y_train.values.ravel()
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid=param_grid, cv=5, n_jobs=-1)
    grid_search.fit(x_train, y_train)
    return grid_search.best_estimator_, grid_search

def train_xgboost_no_gridsearch(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=6):
    xgb = XGBClassifier(n_estimators=n_estimators,
                        learning_rate=learning_rate,
                        max_depth=max_depth,
                        random_state=42,
                        use_label_encoder=False,
                        eval_metric='logloss')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(xgb, X_train, y_train, cv=skf, scoring='f1')
    xgb.fit(X_train, y_train)
    return xgb, cv_scores

def train_xgb_gridsearch(x_train, y_train, param_grid):
    
    y_train = y_train.values.ravel()
    xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    grid_search = GridSearchCV(xgb, param_grid=param_grid, cv=5, n_jobs=-1)
    grid_search.fit(x_train, y_train)
    return grid_search.best_estimator_, grid_search

def on_success_training_results(session_state):
    
    st.success(f"Grid Search complete for {session_state['model_name']}.")
    st.write(f"**Best Params**: {session_state['grid_search'].best_params_}")
    st.write(f"**Best Score (F1)**: {session_state['grid_search'].best_score_:.4f}")
    st.write("All results from GridSearch:")
    st.dataframe(pd.DataFrame(session_state['grid_search'].cv_results_).astype(str))