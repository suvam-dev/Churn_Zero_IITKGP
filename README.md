# Churn Zero — Cost-Optimized Banking Customer Churn Prediction

An end-to-end, portfolio-grade machine learning project designed to identify high-risk banking customers and optimize retention spending under highly asymmetric business costs.

---

## 💼 Business Problem & Objective

In retail banking, customer churn is highly expensive. While standard machine learning models typically optimize for general accuracy or symmetric metrics (using a default decision threshold of `0.50`), real-world retention campaigns operate under heavily asymmetric costs:

*   **False Negative (FN) Cost:** **₹40,000**  
    *Failing to identify a customer who subsequently churns, resulting in a complete loss of their lifetime value.*
*   **False Positive (FP) Cost:** **₹500**  
    *Falsely flagging an active, loyal customer as high-risk, incurring unnecessary marketing or retention offer costs.*

This leads to a **Cost Optimization Ratio of $FN / FP = 80$**. The primary business objective is to find a decision threshold $\tau$ that minimizes the total business cost:

$$\text{Total Cost} = \text{False Negatives (FN)} \times ₹40,000 + \text{False Positives (FP)} \times ₹500$$

By utilizing a robust ensemble model and tuning the probability threshold, this solution achieves maximum financial savings while retaining critical bank customers.

---

## 🚀 Key Results & Performance

Our 5-fold cross-validated blending ensemble composed of **LightGBM, XGBoost, and CatBoost** delivers exceptional predictive accuracy and business savings:

| Metric | Baseline (LightGBM only) | Optimized Blended Ensemble | Change |
| :--- | :--- | :--- | :--- |
| **PR-AUC (OOF)** | 0.99984 | **0.99991** | +0.00007 |
| **F1-Score @ 0.50** | 0.99148 | **0.99615** | +0.00467 |
| **F1-Score @ optimal** | 0.96409 | **0.97128** | +0.00719 |
| **Optimal Threshold** | 0.0120 | **0.0769** | More conservative |
| **Total Validation Cost** | ₹48,500 | **₹38,500** | ₹10,000 saved |
| **False Negatives (FN)** | 0 | **0** | Zero missed churners |
| **False Positives (FP)** | 97 | **77** | 20 fewer false alarms |
| **Financial Savings %** | 99.91% | **99.93%** | Saves ₹52.04M vs. predict-nothing |

*The predict-nothing baseline (all customers marked active) costs ₹52,080,000 on the validation set.*

---

## 📁 Repository Structure

The project directory is structured cleanly to follow production-grade engineering principles:

```text
├── assets/
│   └── confusion_matrix.png       # OOF Confusion Matrix visualization
├── data/
│   ├── ChurnZero_dataset_v1.csv   # Raw training and validation data
│   └── ChurnZero_test_v1.csv      # Raw holdout test dataset
├── docs/
│   ├── Churn_Zero_Problem_Statement.pdf # Detailed problem specs and business rules
│   └── ChurnZero_Presentation.pptx     # Executive PowerPoint slides for leadership
├── notebooks/
│   └── exploration.ipynb          # Clean, readable exploratory notebook
├── src/
│   └── model.py                   # Production-grade 5-fold regularized ensemble script
├── predictions.csv                # Final holdout test set churn predictions
├── requirements.txt               # Locked library versions
├── .gitignore                     # Git ignore rules
└── README.md                      # Project documentation and summary
```

---

## 🛠️ Installation & Reproduction

To replicate the results, set up the project environment by following these steps:

### 1. Clone & Initialize Environment
Set up a clean virtual environment using Python 3.10+ (Python 3.12/3.14 compatible):

```bash
# Initialize virtual environment
python -m venv .venv

# Activate the virtual environment (macOS/Linux)
source .venv/bin/env/bin/activate  # or: source .venv/bin/activate

# For Windows (Command Prompt)
.venv\Scripts\activate.bat
```

### 2. Install Project Dependencies
Install the required packages pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Run the Production Pipeline
To run the full feature engineering pipeline, 5-fold cross-validation training, threshold optimization, and holdout prediction generation, execute:

```bash
python src/model.py
```

This script will:
1.  Load the dataset from `data/`.
2.  Generate robust, domain-driven features.
3.  Perform Stratified 5-Fold Cross-Validation.
4.  Optimize the decision threshold to minimize the asymmetric business cost function.
5.  Generate and save the OOF confusion matrix plot to `assets/confusion_matrix.png`.
6.  Export predictions on the holdout test set to `predictions.csv` in the root folder.

### 4. Interactive Exploratory Analysis
To walk through the data visualizations, feature correlations, and step-by-step model tuning interactively, open the Jupyter Notebook:

```bash
jupyter notebook notebooks/exploration.ipynb
```

---

## 🧠 Methodology & Robustness

### 1. Feature Engineering
We engineered clean, domain-specific features without introducing target leakage:
*   **Engagement Ratios:** Debit/cash/UPI transaction counts normalized by total transaction frequency.
*   **Financial Stability Index:** Rolling credit utilization averages, Debt-to-Income (DTI) flags, and EMI payment delay counts.
*   **Service Friction Index:** Unresolved complaints counts, escalations, and resolution time tracking.
*   **Holding Depth:** Product holdings (loans, investments, cards) mapped into aggregate customer depth scores.

### 2. Regularized Blended Ensemble
To prevent overfitting and reduce model overconfidence, we used a Stratified 5-Fold Cross-Validation approach combining three distinct GBDT architectures:
*   **LightGBM:** Fast, leaf-wise split tree booster with balanced L1/L2 regularization (`lambda_l1`, `lambda_l2`).
*   **XGBoost:** Depth-wise tree booster utilizing `reg_alpha` and `reg_lambda` to control feature weights.
*   **CatBoost:** Symmetric tree builder with native categorical support, configured with L2 leaf regularization (`l2_leaf_reg`).

The out-of-fold predictions from all three models are blended equally ($0.33 \times \text{LGB} + 0.33 \times \text{XGB} + 0.34 \times \text{Cat}$) to output a smooth, robust probability profile.

---

## 📈 Visualizations

### Out-of-Fold Optimized Confusion Matrix
The confusion matrix below demonstrates how our optimized probability decision threshold of **`0.0769`** completely eliminates False Negatives (critical churners missed) while maintaining a controlled number of False Positives (unnecessary promotional offers).

![Confusion Matrix](assets/confusion_matrix.png)

