# Machine Learning All-in-One App

A Streamlit web application that demonstrates eight machine learning algorithms on built-in scikit-learn datasets. Users can select any algorithm from the sidebar and instantly see predictions, evaluation metrics, or visualizations depending on the type of algorithm chosen.


## Overview

This project is a single-file Streamlit app that covers classification, regression, clustering, and dimensionality reduction under one roof. It uses the Breast Cancer dataset for classification and clustering tasks, and the Diabetes dataset for regression tasks. All models are trained and evaluated on the fly each time the app runs.


## Features

- Supports four classification algorithms with full evaluation metrics
- Supports two regression algorithms with R2 score and MSE
- KMeans clustering with an adjustable number of clusters via a slider
- PCA visualization showing the dataset reduced to two dimensions
- Confusion matrix output for all classification models
- No dataset upload required; uses built-in scikit-learn datasets


## Algorithms Supported

Logistic Regression — binary classification on the Breast Cancer dataset

Decision Tree — tree-based classification on the Breast Cancer dataset

Random Forest — ensemble classification on the Breast Cancer dataset

XGBoost — gradient boosted classification on the Breast Cancer dataset

Linear Regression — regression on the Diabetes dataset

Polynomial Regression — degree-2 polynomial regression on the Diabetes dataset

KMeans — unsupervised clustering on the Breast Cancer feature set with adjustable k

PCA — 2D projection of the Breast Cancer feature set with explained variance output


## Datasets Used

Breast Cancer dataset (from sklearn.datasets.load_breast_cancer) — used for classification models, KMeans clustering, and PCA. Contains 569 samples and 30 features.

Diabetes dataset (from sklearn.datasets.load_diabetes) — used for regression models. Contains 442 samples and 10 features.


## Project Structure

    ml-allinone-app/
    |
    |-- app.py
    |-- requirements.txt
    |-- README.md


## Installation

1. Clone the repository

        git clone https://github.com/your-username/ml-allinone-app.git
        cd ml-allinone-app

2. Create and activate a virtual environment (optional but recommended)

        python -m venv venv
        source venv/bin/activate        # On Windows: venv\Scripts\activate

3. Install dependencies

        pip install -r requirements.txt

4. Run the app

        streamlit run app.py


## Requirements

Add the following to your requirements.txt file:

    streamlit
    pandas
    numpy
    matplotlib
    scikit-learn
    xgboost


## How to Use

1. Launch the app using the command above
2. Use the sidebar dropdown to select an algorithm
3. For KMeans, use the slider to choose the number of clusters (between 2 and 10)
4. Results appear in the main panel based on the selected algorithm type

For classification models, the app displays accuracy, precision, recall, F1 score, and confusion matrix.

For regression models, the app displays R2 score and mean squared error.

For KMeans, the app displays the first 10 cluster labels and a 2D scatter plot colored by cluster.

For PCA, the app displays the explained variance ratio and a 2D scatter plot colored by class label.


## Evaluation Metrics

Classification models are evaluated using accuracy score, precision score, recall score, F1 score, and a confusion matrix. These are computed on a held-out test set representing 20 percent of the data.

Regression models are evaluated using R2 score and mean squared error on the same 80/20 split.


## Notes

- All features are standardized using StandardScaler before training; classification and regression use separate scaler instances
- The train/test split is fixed at 80/20 with random_state=42 for reproducibility
- Polynomial regression uses degree 2; this can be changed by modifying the PolynomialFeatures call in app.py
- KMeans and PCA operate on the raw unscaled Breast Cancer feature matrix
- The app does not persist any state between reruns; all models are retrained on each interaction


## License

This project is open source and available under the MIT License.
