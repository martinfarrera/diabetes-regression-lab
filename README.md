# Diabetes Progression Regression Lab

A reproducible data science experiment predicting a quantitative measure of diabetes disease progression one year after baseline. It compares ridge regression with a mean-prediction baseline using scikit-learn's built-in diabetes dataset.

## Run

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests
```

The command prints JSON containing train/test sample counts, mean absolute error (MAE) for both models, the ridge model's test R², and five-fold cross-validation R² mean and standard deviation. Lower MAE is better; higher R² is better. The test suite confirms that the experiment is deterministic and beats the baseline on MAE.

## Method

The dataset has 442 samples and 10 baseline features; see the [scikit-learn dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset). A fixed random seed splits 75% for training and 25% for testing. Standardization is fitted inside the model pipeline on training data only, avoiding test-set leakage. The baseline always predicts the training target mean. Five-fold shuffled cross-validation provides a stability estimate across alternative splits.

## Limitations

This small historical dataset and single test split cannot establish real-world performance. There is no external validation, clinical assessment, or fairness analysis. **This project is educational and must not be used for medical decisions.** Cross-validation and independently collected data would be appropriate next steps.
