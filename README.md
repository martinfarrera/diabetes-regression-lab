# Diabetes Progression Regression Lab

A reproducible data science experiment predicting a quantitative measure of diabetes disease progression one year after baseline. It compares ridge regression with a mean-prediction baseline using scikit-learn's built-in diabetes dataset.

## Run

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python experiment.py
python error_analysis.py
streamlit run app.py
python -m unittest discover -s tests
```

The command prints JSON containing train/test sample counts, mean absolute error (MAE) for both models, the ridge model's test R², and five-fold cross-validation R² mean and standard deviation. Lower MAE is better; higher R² is better. The test suite confirms that the experiment is deterministic and beats the baseline on MAE.

## Method

The dataset has 442 samples and 10 baseline features; see the [scikit-learn dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset). A fixed random seed splits 75% for training and 25% for testing. Standardization is fitted inside the model pipeline on training data only, avoiding test-set leakage. The baseline always predicts the training target mean. Five-fold shuffled cross-validation provides a stability estimate across alternative splits.

## Web app

Launch the interactive dashboard with `streamlit run app.py`. Use the sidebar to switch between absolute error and signed error, then compare Ridge with the baseline across observed progression quartiles. The app calculates the report on startup and does not upload data.

## Error analysis

`python error_analysis.py` reports out-of-fold errors for Ridge and the mean baseline. Each of the 442 samples is predicted by a model that did not train on it. The report groups samples by quartiles of observed progression after prediction, keeping ties together. Positive mean error indicates overprediction, negative mean error indicates underprediction, and MAE measures error size without direction. The quartile groups are descriptive, not patient categories or inputs to the models.

These scores use five-fold out-of-fold predictions; they are separate from the 25% holdout scores in `experiment.py`.

## Limitations

This small historical dataset cannot establish real-world performance. There is no external validation, clinical assessment, or fairness analysis. **This project is educational and must not be used for medical decisions.** Validation on independently collected data would be an appropriate next step.
