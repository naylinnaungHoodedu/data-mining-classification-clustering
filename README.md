# 📊 Data Mining — Classification & Clustering Pipeline

<div align="center">

**Book Purchase Prediction + Spotify Music Clustering**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

This repository implements a complete data mining pipeline in two parts:

1. **Part I — Classification:** Predicting customer purchases for the *Art History of Florence* book using the Charles Book Club (CBC) dataset with Logistic Regression, Random Forest, and XGBoost+SMOTE.

2. **Part II — Clustering:** Building a music recommendation system by clustering 42,305 Spotify songs using K-Means, DBSCAN, and Hierarchical Agglomerative Clustering.

---

## Part I: Classification — Book Purchase Prediction

### Problem
Given 4,000 customer records with purchasing history across 11 book categories, predict which customers will buy the *Art History of Florence* (target variable: `Florence`).

### Challenge: Severe Class Imbalance
- **91.55%** No Purchase vs **8.45%** Purchase (10.83:1 ratio)

### Pipeline

```
Raw Data (4,000 records, 19 features)
    ↓
EDA + Outlier Analysis (IQR method)
    ↓
Feature Engineering (+6 new features)
    ├── Italian_Interest (ItalCook + ItalAtlas + ItalArt)
    ├── Art_Affinity (ArtBks + GeoBks)
    ├── Customer_Value (M × F / (R + 1))
    ├── Purchase_Diversity (non-zero category count)
    ├── Engagement_Rate (F / (FirstPurch + 1))
    └── Has_Italian_Purchase (binary)
    ↓
Feature Selection (LASSO L1 + RFE → 7 consensus features)
    ↓
SMOTE Oversampling (2,560 → 4,688 training samples)
    ↓
Model Training + GridSearchCV
    ├── Logistic Regression (class_weight='balanced')
    ├── Random Forest (100 trees)
    └── XGBoost + SMOTE (gradient boosting)
    ↓
10-Fold Stratified Cross-Validation
    ↓
Final Holdout Evaluation (800 records)
```

### Results

| Model | CV AUC-ROC | Test AUC-ROC | Val AUC-ROC | Test Recall |
|:------|:-----------|:-------------|:------------|:------------|
| **Logistic Regression** | **0.6471 ±0.05** | **0.6688** | **0.6039** | **0.5185** |
| Random Forest | 0.5492 ±0.04 | 0.5896 | 0.5362 | 0.0000 |
| XGBoost + SMOTE | 0.5954 ±0.05 | 0.5605 | 0.5252 | 0.0556 |

**Winner:** Logistic Regression — best generalization and non-zero minority class recall.

### Business Impact

| Scenario | Cost | Profit | Improvement |
|:---------|:-----|:-------|:------------|
| Mail Everyone | $8,000 | -$3,268 | — |
| **Targeted (Model-Driven)** | **$2,770** | **-$320** | **$2,948 saved** |

- **65.4%** cost reduction through targeted customer selection
- **36.9%** ROI enhancement vs. blanket mailing

### Key Insight
Random Forest achieves 99.9% training AUC but **zero** test recall — a textbook demonstration of severe overfitting on imbalanced data. The simpler Logistic Regression model generalizes significantly better.

---

## Part II: Clustering — Spotify Music Recommendation

### Dataset
- **42,305 songs** across **15 genres** (sampled to 10,000 for efficiency)
- **9 audio features:** danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo

### Algorithms

| Algorithm | Approach | Hyperparameter Selection |
|:----------|:---------|:------------------------|
| **K-Means** | Centroid-based partitioning | Elbow Method + Silhouette Score |
| **DBSCAN** | Density-based spatial clustering | eps/min_samples grid search |
| **Hierarchical** | Agglomerative (Ward linkage) | Dendrogram analysis |

### Evaluation Metrics
- **Silhouette Score** (cohesion vs separation)
- **Davies-Bouldin Index** (cluster similarity ratio)
- **Calinski-Harabasz Score** (between/within variance ratio)

### Preprocessing
- StandardScaler normalization (critical for distance-based algorithms)
- PCA for 2D visualization of cluster boundaries

---

## Notebook

| # | Notebook | Description |
|:--|:---------|:------------|
| 01 | [`CS522_DataMining_FinalProject.ipynb`](notebooks/CS522_DataMining_FinalProject.ipynb) | Complete pipeline: EDA → Feature Engineering → Classification → Clustering |

The notebook contains **84 cells** with comprehensive markdown documentation, inline references, and publication-quality visualizations.

---

## Methodology Highlights

### Data Integrity
- ✅ Zero missing values in CBC dataset
- ✅ `Related purchase` column excluded to prevent data leakage
- ✅ SMOTE applied only to training data (no test contamination)
- ✅ Stratified splits maintain class proportions

### Feature Selection Consensus
LASSO (L1) and RFE independently identify 7 overlapping features:
`Gender, R, F, ChildBks, CookBks, ArtBks, RefBks`

### Evaluation Rigor
- 10-fold stratified cross-validation for all models
- CV vs. holdout consistency check (LogReg: -0.043 AUC difference → consistent)
- Confusion matrix analysis with business cost implications

---

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook notebooks/CS522_DataMining_FinalProject.ipynb
```

> **Note:** The notebook expects `CBC.csv` and `genres.csv` in the working directory. These datasets are loaded via Kaggle in the notebook.

---

## References

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python
3. Breiman, L. (2001). Random Forests
4. MacQueen, J. (1967). K-Means Clustering
5. Ester, M., et al. (1996). DBSCAN
6. Rousseeuw, P. (1987). Silhouette Score
7. Powers, D. (2011). Evaluation: From Precision, Recall and F-Measure...
8. Chawla, N., et al. (2002). SMOTE
9. Bergstra, J. & Bengio, Y. (2012). Random Search for Hyperparameter Optimization
10. James, G., et al. (2013). *An Introduction to Statistical Learning*
11. Chen, T. & Guestrin, C. (2016). XGBoost

---

## Citation

```bibtex
@misc{aung2026datamining,
  author = {Nay Linn Aung},
  title  = {Data Mining Pipeline: Classification with SMOTE and Multi-Algorithm Clustering},
  year   = {2026},
  url    = {https://github.com/naylinnaungHoodedu/data-mining-classification-clustering}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
