import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import seaborn as sns

def hist_plot(data, bins):
    
    fig, ax = plt.subplots()
    ax.hist(data, bins, color='skyblue', edgecolor='black')
    ax.set_title(f'Dataset histogram {bins} bins')
    ax.set_xlabel('Values')
    ax.set_ylabel('Frequency')
    
    st.pyplot(fig)
    
def scatter_plot(x, y, alpha, label_x, label_y):
     
    fig, ax = plt.subplots()
    ax.scatter(x, y, color='red', alpha=alpha)
    ax.set_title(f'Scatter Graphic {label_x} vs {label_y}')
    ax.set_xlabel(f'{label_x}')
    ax.set_ylabel(f'{label_y}')
    st.pyplot(fig)
    
def heatmap_plot(data):
    
    corr_matrix = data.corr(method='pearson', numeric_only=True)  # Calcula la matriz de correlación
    fig, ax = plt.subplots(figsize=(12, 10))  # Ajusta el tamaño de la figura
    sns.heatmap(
        corr_matrix,         # Muestra los valores numéricos          # Formato de los valores (2 decimales)
        cmap='Blues', 
        ax=ax,
        vmin=-1, vmax=1     # Rango de la correlación
    )
    ax.set_title('Heatmap - Correlation between features', fontsize=16)
    st.pyplot(fig)