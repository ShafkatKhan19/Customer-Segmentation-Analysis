# Week 3 Project: Customer Segmentation and Analysis
**Course:** AI250 — LIU Brooklyn  
**Author:** Shafkat Khalek Khan  
**Project:** Week 3 — Unsupervised Learning (K-Means + PCA)

## Overview
Applies K-Means Clustering and PCA to segment 200 mall customers into meaningful groups and extract business insights.

## Results Summary
| Metric | Value |
|--------|-------|
| Optimal K | 5 clusters |
| Best Silhouette Score | 0.444 (at K=5) |
| PCA Variance (2 PCs) | 90.3% retained |
| ARI (original vs PCA) | 0.9749 — near perfect |

## Customer Segments
| Cluster | Name | Avg Income | Avg Spending |
|---------|------|------------|--------------|
| 0 | Average Joes | 61k$ | 50/100 |
| 1 | Impulsive Buyers | 31k$ | 80/100 |
| 2 | High Rollers | 109k$ | 82/100 |
| 3 | Careful Spenders | 109k$ | 19/100 |
| 4 | Budget Conscious | 32k$ | 21/100 |

## How to Run
```bash
pip install numpy pandas matplotlib scikit-learn seaborn
python week3_project.py
```

## Visualizations (7 charts)
- Feature distributions, correlation heatmap, gender analysis
- Elbow method + silhouette scores
- Cluster scatter plots (income vs spending, age vs spending)
- PCA scree plot + cumulative variance
- PCA 2D scatter + feature loadings
