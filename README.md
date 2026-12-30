<div align="center">

# 🔬 Nuclear Morphology of Benign and Malignant Breast Masses

**CBIO310 Data Analysis and Visualization · Capstone Project · Track D**

**Habiba Essam** · ID 231001460

</div>

---

## 📌 Overview
How do the size, shape and texture of cell nuclei differ between benign and malignant breast masses?

| Samples | Malignant | Benign | Features | Figures |
|:---:|:---:|:---:|:---:|:---:|
| 569 | 212 | 357 | 30 | 7 |

## ❓ Research questions
1. Which nuclear features differ most, and by how much?
2. How redundant are the measurements?
3. Does PCA separate the two diagnoses?
4. Is variability in nuclear size greater in malignant samples?

## 📊 Key findings
- **27 of 30** features differ significantly (q < 0.05).
- **Size and concavity** differ most (worst perimeter: Cliff’s delta 0.95).
- **Radius, perimeter and area** carry nearly the same information (rho ≥ 0.997).
- **PC1 and PC2** explain 64.5% of variance, and PC1 largely separates the groups.
- **Relative size variability** is also higher in malignant samples (delta about 0.46).
The most notable pattern in our analysis is the broad separation across nuclear morphology features—where 27 of 30 features show significant differences and PC1/PC2 capture the main variance structure—which aligns with the dataset's biological context. However, because this is an observational and exploratory analysis with potential feature redundancy and sample-level constraints, these findings reflect statistical association rather than direct causation and require follow-up validation[cite: 3, 4].

<div align="center">
<img src="figures/fig3.png" width="70%" alt="Largest effect sizes">
<img src="figures/fig5.png" width="70%" alt="PCA of 30 features">
</div>

> These are associations from a single dataset. This is not a diagnostic tool.

## ▶️ How to run
```bash
pip install -r requirements.txt
jupyter notebook CBIO310_analysis.ipynb   # then Restart & Run All
```
It also runs on Google Colab: upload the notebook and choose **Run all**.

## 📁 Repository structure
| Path | Content |
|---|---|
| `CBIO310_analysis.ipynb` | Preprocessing, statistics, figures, interpretation |
| `CBIO310_analysis.py` | The same code as a script |
| `data/` | Dataset and group comparison table |
| `figures/` | Seven figures |
| `docs/` | Proposal, report and presentation |
| `requirements.txt` | Dependencies |

## 🗂️ Data source
Wolberg, Street & Mangasarian, *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine Learning Repository, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) (CC BY 4.0), loaded through scikit-learn. Columns were renamed and the target recoded to Malignant/Benign.

## 🤖 AI use
Limited AI assistance was used strictly for troubleshooting minor Python/plotting syntax. All statistical logic, figure generation, interpretations, and report text were manually verified and finalized by the author.
