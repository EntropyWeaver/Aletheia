import streamlit as st
from sklearn.model_selection import train_test_split

from model_utils import (
    scale_data,
    train_svm_no_gridsearch, train_svm_gridsearch,
    train_random_forest_no_gridsearch, train_rf_gridsearch,
    train_xgboost_no_gridsearch, train_xgb_gridsearch,
    evaluate_model, on_success_training_results
)
from data_processing import pca_graph_comparison_2d

st.markdown(
    """
    <style>
    .block-container {
        max-width: 900px;
        ;/* Ajusta el valor a tu gusto */
    }
    </style>
    """,
    unsafe_allow_html=True
)
def run_transform_train():
    st.title("Transform and Train Models")

    # Verificar si tenemos data en session_state
    if 'data' not in st.session_state or st.session_state['data'] is None:
        st.warning("No dataset found. Please upload a dataset in the previous page.")
        return

    data = st.session_state['data']
    if 'target' not in data.columns:
        st.warning("No 'target' column found in dataset. Please ensure you have a 'target' column.")
        return

    X = data.drop('target', axis=1)
    y = data['target']

    with st.form("train_form"):
        st.subheader("Split and Scale Settings")
        test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
        scale_option = st.selectbox(
            "Select a scaler (optional)",
            [None, "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler"]
        )

        # Check para mostrar PCA
        show_pca = st.checkbox("Show PCA 2D comparison (Original vs. Scaled)", value=False)

        st.subheader("Model Selection")
        model_type = st.selectbox("Choose a model", ["SVM", "RandomForest", "XGBoost"])

        st.subheader("Hyperparameters")
        search_method = st.selectbox("Parameter Tuning", ["Manual", "Grid Search"])

        # --- Parámetros Manual ---
        if model_type == "SVM" and search_method == "Manual":
            C_value = st.number_input("C", value=1.0)
            gamma_value = st.text_input("Gamma", value="scale")
            kernel_value = st.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])

        elif model_type == "RandomForest" and search_method == "Manual":
            n_estimators = st.number_input("n_estimators", value=100, step=10)
            max_depth = st.number_input("max_depth", value=0, step=1,
                                        help="0 means None (unlimited)")

        elif model_type == "XGBoost" and search_method == "Manual":
            n_estimators = st.number_input("n_estimators", value=100, step=10)
            learning_rate = st.number_input("learning_rate", value=0.1, step=0.01)
            max_depth = st.number_input("max_depth", value=6, step=1)

        # --- Parámetros Grid Search ---
        if search_method == "Grid Search":
            st.info("Enter parameter values as comma-separated lists.")
            if model_type == "SVM":
                C_values_str = st.text_input("C values", "0.1,1,10")
                gamma_values_str = st.text_input("Gamma values", "scale,auto,0.1")
                kernel_values_str = st.text_input("Kernel values", "linear,rbf,poly,sigmoid")
            elif model_type == "RandomForest":
                n_estimators_str = st.text_input("n_estimators", "100,200,300")
                max_depth_str = st.text_input("max_depth", "None,10,20")
            elif model_type == "XGBoost":
                n_estimators_str = st.text_input("n_estimators", "100,200")
                learning_rate_str = st.text_input("learning_rate", "0.01,0.1")
                max_depth_str = st.text_input("max_depth", "3,6,10")

        # Botón de entrenamiento
        submitted = st.form_submit_button("Train Model")

    if submitted:
        # 1) Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        # 2) Escalado
        X_train_scaled, X_test_scaled = scale_data(scale_option, X_train, X_test)

        # 3) (Opcional) Mostrar PCA
        if show_pca:
            pca_graph_comparison_2d(X_train, X_train_scaled, y_train)

        # 4) Entrenamiento
        if search_method == "Manual":
            if model_type == "SVM":
                # Intentar parsear gamma
                try:
                    gamma_float = float(gamma_value)
                except ValueError:
                    gamma_float = gamma_value  # 'scale' o 'auto'

                model, cv_scores = train_svm_no_gridsearch(
                    X_train_scaled, y_train,
                    C=C_value, gamma=gamma_float, kernel=kernel_value
                )
                st.success("SVM trained (Manual).")

            elif model_type == "RandomForest":
                max_depth_param = None if max_depth == 0 else int(max_depth)
                model, cv_scores = train_random_forest_no_gridsearch(
                    X_train_scaled, y_train,
                    n_estimators=int(n_estimators),
                    max_depth=max_depth_param
                )
                st.success("RandomForest trained (Manual).")

            elif model_type == "XGBoost":
                model, cv_scores = train_xgboost_no_gridsearch(
                    X_train_scaled, y_train,
                    n_estimators=int(n_estimators),
                    learning_rate=float(learning_rate),
                    max_depth=int(max_depth)
                )
                st.success("XGBoost trained (Manual).")

            # Mostrar métricas
            evaluate_model(model, X_test_scaled, y_test, cv_scores=cv_scores)

        else:  # Grid Search
            if model_type == "SVM":
                st.session_state['model_name'] = 'SVM'
                # Parsear C
                C_list = [float(x.strip()) for x in C_values_str.split(",")]
                # Parsear gamma
                gamma_list = []
                for val in gamma_values_str.split(","):
                    val = val.strip()
                    try:
                        val = float(val)
                    except ValueError:
                        pass
                    gamma_list.append(val)
                # Parsear kernels
                kernel_list = [k.strip() for k in kernel_values_str.split(",")]

                param_grid = {
                    'C': C_list,
                    'gamma': gamma_list,
                    'kernel': kernel_list
                }
                
                
                best_model, st.session_state['grid_search'] = train_svm_gridsearch(X_train_scaled, y_train, param_grid)
                on_success_training_results(st.session_state)
                model = best_model
                st.write(model.get_params(deep=True))

            elif model_type == "RandomForest":
                st.session_state['model_name'] = 'RandomForest'
                n_estimators_list = [int(x.strip()) for x in n_estimators_str.split(",")]
                max_depth_list = []
                for val in max_depth_str.split(","):
                    val = val.strip()
                    if val.lower() == "none":
                        max_depth_list.append(None)
                    else:
                        max_depth_list.append(int(val))

                param_grid = {
                    'n_estimators': n_estimators_list,
                    'max_depth': max_depth_list
                }
                best_model, st.session_state['grid_search'] = train_rf_gridsearch(X_train_scaled, y_train, param_grid)
                on_success_training_results(st.session_state)
                model = best_model
                st.write(model.get_params(deep=True))

            elif model_type == "XGBoost":
                st.session_state['model_name'] = 'XGBoost'
                n_estimators_list = [int(x.strip()) for x in n_estimators_str.split(",")]
                learning_rate_list = [float(x.strip()) for x in learning_rate_str.split(",")]
                max_depth_list = [int(x.strip()) for x in max_depth_str.split(",")]

                param_grid = {
                    'n_estimators': n_estimators_list,
                    'learning_rate': learning_rate_list,
                    'max_depth': max_depth_list
                }
                best_model, st.session_state['grid_search'] = train_xgb_gridsearch(X_train_scaled, y_train, param_grid)
                on_success_training_results(st.session_state)
                model = best_model
                st.write(model.get_params(deep=True))
            # Mostrar métricas (sin CV manual, ya que grid_search hace su propio CV)
            evaluate_model(model, X_test_scaled, y_test)


run_transform_train()

