# 🏦 Personal Loan Approval Predictor

A Streamlit machine-learning dashboard that predicts whether a bank customer
should be approved for a personal loan.

---

## Project Structure

```
loan_prediction_dashboard/
├── app.py                 # Streamlit dashboard
├── train_model.py         # Model training script
├── model.pkl              # Trained Random Forest model
├── scaler.pkl             # Fitted MinMax scaler
├── model_metadata.json    # Metrics, feature importances, class distribution
├── dataset.csv            # Universal Bank dataset (5,000 rows)
├── requirements.txt       # Python dependencies
└── README.md
```

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🚀 Deploy to Streamlit Community Cloud (Free)

1. **Push this folder to a GitHub repository**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
   git push -u origin main
   ```

2. **Go to** [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.

3. Click **"New app"** → select your repository → set **Main file path** to `app.py`.

4. Click **Deploy** — it will install requirements and launch your app at a public URL.

> ⚠️ Make sure `model.pkl`, `scaler.pkl`, and `model_metadata.json` are committed
> to the repository — Streamlit Cloud needs them at startup.

---

## Model Details

| Item | Value |
|---|---|
| Algorithm | Random Forest (200 trees) |
| Train / Test split | 80% / 20% |
| Normalization | Min-Max (0–1) |
| Accuracy | **98.9%** |
| Precision | **94.7%** |
| Recall | **93.8%** |

---

## Features Used

| Feature | Description |
|---|---|
| Age | Customer age (years) |
| Experience | Years of professional experience |
| Income | Annual income ($000s) |
| Family | Family size (1–4) |
| CCAvg | Monthly credit-card spend ($000s) |
| Education | 1=Undergrad, 2=Graduate, 3=Advanced |
| Mortgage | Mortgage value ($000s) |
| Securities Account | Has securities account? (0/1) |
| CD Account | Has certificate of deposit account? (0/1) |
| Online | Uses online banking? (0/1) |
| CreditCard | Holds bank-issued credit card? (0/1) |

*Dropped: ID, ZIP Code (non-predictive identifiers)*
