# 🌟 Aletheia — Bilingual README

## 🧠 About / Acerca de

**EN**:  
A Streamlit-based ML app for classification tasks on tabular datasets with a `target` column.  
Originally developed using a cancer dataset, this project includes:
- Linear SVM, XGBoost, Random Forest
- GridSearchCV hyperparameter tuning
- PCA as optional preprocessing
- Stratified K-Fold evaluation
- Streamlit UI with EDA & training pages

> ✨ *Inspired the later work that led to our academic-style fraud detection paper with XGBoost and Random Forest.*

**ES**:  
Una aplicación de clasificación con interfaz en Streamlit, diseñada para datasets tabulares con una columna `target`.  
Usando como base un dataset de cáncer de mama, incluye:
- Modelos SVM lineal, XGBoost, Random Forest
- Búsqueda de hiperparámetros con GridSearchCV
- Reducción dimensional con PCA opcional
- Validación cruzada estratificada
- Interfaz dividida en páginas (EDA y entrenamiento)

> ✨ *Inspiró el posterior proyecto de detección de fraude con XGBoost y Random Forest que fue convertido en un artículo técnico.*

---

## 🧩 Features / Características

✅ EDA interactivo  
✅ Entrenamiento con selección de modelo  
✅ Opciones visuales para matrices de confusión y métricas  
✅ Compatible con cualquier dataset que tenga un campo `target`

---

## 📂 Project Structure / Estructura del Proyecto

src/
├── pages/
│ ├── 01_load_and_eda_descriptors.py
│ └── 02_transform_training.py
├── data_processing.py
├── model_utils.py
├── svm_utils.py
├── graphs.py
└── gui.py


---

## 🧪 How to Run / Cómo ejecutarlo

**EN:**
```bash
git clone https://github.com/EntropyWeaver/Aletheia.git
cd REPO_NAME
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/gui.py

ES:

git clone https://github.com/EntropyWeaver/Aletheia.git
cd NOMBRE_DEL_REPO
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/gui.py

📊 Results / Resultados

✅ SVM lineal fue el modelo más sólido, alcanzando niveles de acierto sobresalientes
✅ XGBoost ofreció excelente rendimiento con tiempos razonables
✅ Random Forest fue competitivo pero menos eficaz en anomalías
✅ El uso de PCA redujo la dimensionalidad de forma significativa en algunos datasets
✅ KFold estratificado equilibró el desbalance de clases, mejorando métricas finales
💬 Final Thoughts / Reflexión final

EN:
This project started as a personal challenge and turned into a validation of classic ML done right.
It reminded me that “simple” doesn’t mean “mediocre”, and that there's value in clarity, care, and honest analysis.

ES:
Este proyecto empezó como un experimento modesto, y acabó demostrando que hacer bien lo clásico también puede ser poderoso.
Me recordó que “simple” no significa “mediocre”, y que hay valor en la claridad, el cuidado y el análisis honesto.