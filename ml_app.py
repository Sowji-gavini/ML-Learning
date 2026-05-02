import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, r2_score

st.title("📊 Machine Learning All-in-One App")

# -------------------------------
# LOAD DATA
# -------------------------------
classification_data = load_breast_cancer()
regression_data = load_diabetes()

X_class = pd.DataFrame(classification_data.data, columns=classification_data.feature_names)
y_class = classification_data.target

X_reg = pd.DataFrame(regression_data.data)
y_reg = regression_data.target

# -------------------------------
# SPLIT DATA
# -------------------------------
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_class, y_class, test_size=0.2, random_state=42)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

scaler = StandardScaler()
Xc_train = scaler.fit_transform(Xc_train)
Xc_test = scaler.transform(Xc_test)

Xr_train = scaler.fit_transform(Xr_train)
Xr_test = scaler.transform(Xr_test)

# -------------------------------
# MODEL SELECTION
# -------------------------------
option = st.sidebar.selectbox("Choose Algorithm", [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "Linear Regression",
    "Polynomial Regression",
    "KMeans",
    "PCA"
])

# -------------------------------
# CLASSIFICATION MODELS
# -------------------------------
if option == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)

elif option == "Decision Tree":
    model = DecisionTreeClassifier()
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)

elif option == "Random Forest":
    model = RandomForestClassifier()
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)

elif option == "XGBoost":
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(Xc_train, yc_train)
    preds = model.predict(Xc_test)

# -------------------------------
# REGRESSION MODELS
# -------------------------------
elif option == "Linear Regression":
    model = LinearRegression()
    model.fit(Xr_train, yr_train)
    preds = model.predict(Xr_test)

    st.write("R2 Score:", r2_score(yr_test, preds))
    st.write("MSE:", mean_squared_error(yr_test, preds))

elif option == "Polynomial Regression":
    poly = PolynomialFeatures(degree=2)
    X_poly_train = poly.fit_transform(Xr_train)
    X_poly_test = poly.transform(Xr_test)

    model = LinearRegression()
    model.fit(X_poly_train, yr_train)
    preds = model.predict(X_poly_test)

    st.write("R2 Score:", r2_score(yr_test, preds))
    st.write("MSE:", mean_squared_error(yr_test, preds))

# -------------------------------
# CLUSTERING
# -------------------------------
elif option == "KMeans":
    k = st.slider("Choose number of clusters", 2, 10, 3)
    kmeans = KMeans(n_clusters=k)
    clusters = kmeans.fit_predict(X_class)

    st.write("Cluster Labels:", clusters[:10])

    plt.scatter(X_class.iloc[:, 0], X_class.iloc[:, 1], c=clusters)
    st.pyplot(plt)

# -------------------------------
# PCA
# -------------------------------
elif option == "PCA":
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_class)

    st.write("Explained Variance:", pca.explained_variance_ratio_)

    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_class)
    st.pyplot(plt)

# -------------------------------
# EVALUATION METRICS (FOR CLASSIFICATION)
# -------------------------------
if option in ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]:
    st.subheader("📈 Evaluation Metrics")

    acc = accuracy_score(yc_test, preds)
    pre = precision_score(yc_test, preds)
    rec = recall_score(yc_test, preds)
    f1 = f1_score(yc_test, preds)
    cm = confusion_matrix(yc_test, preds)

    st.write("Accuracy:", acc)
    st.write("Precision:", pre)
    st.write("Recall:", rec)
    st.write("F1 Score:", f1)
    st.write("Confusion Matrix:\n", cm)
