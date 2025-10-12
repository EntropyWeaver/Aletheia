import streamlit as st




# ---- Estilo de la página ----
st.set_page_config(page_title="ML Explorer", layout="wide")

# ---- Título principal ----
st.markdown('''
# Machine Learning Explorer 🏆
Welcome to **Machine Learning Explorer**, a streamlined environment for:
''')

# ---- Secciones con iconos ----
st.markdown("""
- **EDA (Exploratory Data Analysis)** 🔎  
- **Model Training** (SVM, XGBoost, Random Forest) 🤖  
- **Visualization of Metrics & Results** 📊  
""")

# ---- Explicación de funcionalidades ----
st.markdown("""
### 🔥 What can you do here?
1. **Upload and inspect** your dataset.  
2. **Explore** descriptive statistics and correlations.  
3. **Train** cutting-edge models (SVM, XGBoost, Random Forest).  
4. **Visualize** your results with interactive charts.  
5. **Compare** performance metrics and fine-tune parameters.  
""")

# ---- Barra de progreso fake para efecto visual ----
import time

progress_bar = st.progress(0)
for i in range(100):
    time.sleep(0.01)  # Simulación de carga
    progress_bar.progress(i + 1)

# ---- Botón para ir al análisis de datos ----
st.markdown("### 🚀 Ready to begin?")
if st.button("Go to EDA Section 🔎"):
    st.switch_page("pages/01_load_and_eda_descriptors.py")  # Cambia a la página de EDA

# ---- Mini FAQ con expander ----
with st.expander("ℹ️ **How does this work?**"):
    st.write("""
    - **What is this?** → A simple ML pipeline for dataset exploration and model training.  
    - **Can I upload my own dataset?** → Yes! The app supports CSV uploads.  
    - **Which models are available?** → Currently, SVM, XGBoost, and Random Forest. More coming soon!  
    - **What metrics can I see?** → Accuracy, precision, recall, F1-score, confusion matrix, and feature importance.
    """)

# ---- Solo porque sí, globos al cargar ----
st.balloons()
