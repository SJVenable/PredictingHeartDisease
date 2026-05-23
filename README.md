# Heart Disease Prediction Using Machine Learning

A comprehensive machine learning project analyzing the UCI Heart Disease dataset to predict the presence of heart disease using k-Nearest Neighbors (kNN) classification.

## Project Overview

This project explores the relationship between various health indicators and heart disease using machine learning techniques. The analysis includes exploratory data analysis (EDA), feature selection, model development, and hyperparameter optimisation.

## Dataset

- **Source**: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Size**: 303 patient records
- **Features**: 13 clinical features
- **Target Variable**: Heart disease severity (0 = no disease, 1-4 = increasing severity)

### Key Features

- **age**: Age in years
- **sex**: Sex (1 = male, 0 = female)
- **cp**: Chest pain type (1-4)
- **trestbps**: Resting blood pressure (mm Hg)
- **chol**: Serum cholesterol (mg/dl)
- **fbs**: Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
- **restecg**: Resting electrocardiographic results (0-2)
- **thalach**: Maximum heart rate achieved
- **exang**: Exercise induced angina (1 = yes, 0 = no)
- **oldpeak**: ST depression induced by exercise
- **slope**: Slope of peak exercise ST segment (1-3)
- **ca**: Number of major vessels colored by fluoroscopy (0-3)
- **thal**: Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)

## Project Structure

```
PredictingHeartDisease/
├── README.md                          # This file
├── heart_disease_analysis.ipynb       # Main analysis notebook
├── PACKAGE_MANAGEMENT_GUIDE.md        # Package installation guide
└── requirements.txt                   # Python dependencies (if created)
```

## Key Findings

### Dataset Characteristics
- **Average Age:** 54 years
- **Missing Data:** Features `ca` and `thal` are not recorded for all 303 patients
- **Data Quality Issue:** Fasting Blood Pressure (`trestbps`) and Cholestorol (`chol`) has many '0' values, likely representing missing data
- **Gender imbalance**: 68% male, 32% female patients
- **High-risk demographic**: Males over 50 represent a significant portion of cases

### Model Performance

| Model | Accuracy | Notes |
|-------|----------|-------|
| Best Single-Feature kNN | 80.33% | Using only chest pain type (cp) |
| Multi-Feature kNN (default) | 81.97% | 7 selected features, k=5 |
| **GridSearchCV Optimized kNN** | **84.58%** (CV) / **81.58%** (test) | Best overall performance |

### Optimal Model Parameters
- **n_neighbors**: 11
- **weights**: 'distance'
- **metric**: 'euclidean'

### Selected Features (R² > 0.1)
1. **ca** (Number of major vessels): R² = 0.3844
2. **thal** (Thalassemia): R² = 0.2116
3. **oldpeak** (ST depression): R² = 0.2116
4. **thalach** (Max heart rate): R² = 0.1936
5. **cp** (Chest pain type): R² = 0.1600
6. **exang** (Exercise induced angina): R² = 0.1444
7. **slope** (ST segment slope): R² = 0.1156

## Methodology

### 1. Exploratory Data Analysis
- Distribution analysis of Heart Disease severity
- Demographic analysis (age, sex)
- Feature correlation analysis
- Missing value identification

### 2. Data Preprocessing
- Missing value imputation (median strategy)
- Feature selection using R² correlation
- Min-Max scaling for kNN algorithm

### 3. Model Development
- Individual feature evaluation with simple kNN models
- Multi-feature kNN model
- Hyperparameter optimization using GridSearchCV

### 4. Model Evaluation
- Cross-validation (5-fold)
- Confusion matrix analysis
- Precision, recall, and F1-score metrics

## Results Summary

### Confusion Matrix (Optimised Model)
```
                Predicted
              No Disease  Disease
Actual No        33         6      (85% recall)
       Disease    8        29      (78% recall)
```

### Performance Metrics
- **Accuracy**: 81.58%
- **Precision**: 0.82 (weighted average)
- **Recall**: 0.82 (weighted average)
- **F1-Score**: 0.82

## Key Insights

1. **Feature Selection Impact**: Selecting features with R² > 0.1 reduced complexity while maintaining predictive power
2. **Hyperparameter Tuning**: GridSearchCV improved cross-validation accuracy by 2.61% over default parameters
3. **Distance Weighting**: Distance-weighted voting proved more effective than uniform weighting
4. **Optimal k Value**: k=11 provided better generalization than smaller values

## Limitations

- Small dataset (303 samples) limits model complexity
- Class imbalance (94% with disease) affects evaluation
- Gender imbalance may affect generalization to female patients
- False negatives (8 cases) have clinical implications

## Acknowledgments

- UCI Machine Learning Repository for providing the Heart Disease dataset

## Requirements For Use

### Python Version
- Python 3.8 or higher

### Required Libraries
```python
pandas
numpy
matplotlib
seaborn
scikit-learn
ucimlrepo
```

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd PredictingHeartDisease
```

2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo
```

Or if you have a requirements.txt:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook heart_disease_analysis.ipynb
```

## Usage

1. Open `heart_disease_analysis.ipynb` in Jupyter Notebook or JupyterLab
2. Run all cells sequentially to reproduce the analysis
3. The notebook is organized into clear sections:
   - Setup and Data Loading
   - Exploratory Data Analysis
   - Data Preprocessing
   - Model Development
   - Model Evaluation
   - Conclusions
---