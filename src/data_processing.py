import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

@st.cache_data
def load(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        return None

#process and description/describe stadistics for the dataset

def eda_descriptor(data:pd.DataFrame) -> tuple:
    '''return resume, shape, types
    '''
    resume = data.describe(include='all')
    shape, types = data.shape, data.dtypes
    return resume, shape, types

def measures_central_trend(data:pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    '''return mean, media, mode
    '''
    if 'target' in data.columns:
        x = data.drop(['target'], axis=1)
    else:
        x = data
    
    mean, median, mode = x.mean(axis=0, numeric_only=True), x.median(axis=0, numeric_only=True), x.mode(numeric_only=True, dropna=True)
    return mean, median, mode
    
def dispersion_measures(data:pd.DataFrame, value) -> tuple[pd.DataFrame]:
    '''desviacion estandar, rango, cuantiles, percentiles
    '''
    numeric_cols = data.select_dtypes(include=[np.number])
    data_std = numeric_cols.std(axis=0, numeric_only=True)
    data_range = numeric_cols.max(numeric_only=True) - numeric_cols.min(numeric_only=True)  # Rango real
    data_quantile = numeric_cols.quantile(q=value, axis=0, interpolation='nearest')
    
    return data_std, data_range, data_quantile
    
def warning_no_data():
    if st.session_state['data'] is None:
        st.warning('No data available. Please upload a dataset.')

def pca_graph_comparison_2d(x_train:pd.DataFrame, x_train_scaled:pd.DataFrame, y_train:pd.Series):
    
    pca1 = PCA(n_components=2)
    x_pca = pca1.fit_transform(x_train)

    pca2 = PCA(n_components=2)
    x_pca_scaled = pca2.fit_transform(x_train_scaled)

    x_pca = pca1.fit_transform(x_train)
    x_pca_scaled = pca2.fit_transform(x_train_scaled)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    explained_var_1 = pca1.explained_variance_ratio_.sum()
    ax1.scatter(x_pca[:, 0], x_pca[:, 1], c=y_train, cmap='coolwarm', alpha=0.7)
    ax1.set_title(f'PCA - Original data ({explained_var_1:.2%} var. exp.)')
    ax1.set_xlabel('Principal component 1')
    ax1.set_ylabel('Principal component 2')
    
    ax2.scatter(x_pca_scaled[:, 0], x_pca_scaled[:, 1], c=y_train, cmap='coolwarm', alpha=0.7)
    ax2.set_title('PCA - Scaled data')
    ax2.set_xlabel('Principal component 1')
    ax2.set_ylabel('Principal component 2')
    explained_var_2 = pca2.explained_variance_ratio_.sum()
    ax2.set_title(f'PCA - Scaled data ({explained_var_2:.2%} var. exp.)')
    
    plt.tight_layout()
    
    st.pyplot(fig)
    
def check_float(value, name:str):
    try:
        if not isinstance(value, (int, float)):
            value = float(value)
    except ValueError as ve:
        st.warning(f'{ve}', icon = '⚠️')
    except Exception as ex:
        st.warning(f'An exception occured: {ex}', icon = '⚠️')
    else:
        st.session_state[name] = value
        return st.session_state[name]