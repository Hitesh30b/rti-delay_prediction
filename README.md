# RTI Delay Prediction

Predicts whether a Right to Information (RTI) request will be delayed or on time,
using a Streamlit dashboard and a machine learning model.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Train the model first. This creates the `models/` folder and may take a few minutes.

```bash
python train_model.py
```

Then start the dashboard:

```bash
streamlit run app.py
```

## Files

- `rti_dataset.csv`: 5,000 records used for training and the dashboard
- `preprocess.py`: cleaning and feature creation
- `train_model.py`: trains XGBoost and Logistic Regression and saves one of them
- `app.py`: Streamlit dashboard
