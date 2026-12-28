# Freight Rate Prediction

Predicts the posted rate of a truckload from its lane, equipment, weight, date and market index.
Trained on 48,000 loads (January-October 2025); predicts 12,000 loads for November-December 2025.

On a September-October holdout, the model has a mean absolute error of **$40 per load** and a
median error of **1.5%**, on loads with believable rates (98.6% of them). A median-rate baseline
gets $79. Details are in [report.pdf](report.pdf).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python src/predict.py    # train, save the model, write both prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To reproduce the validation (each stage writes a CSV to `results/`):

```bash
python src/validate.py tune      # hyperparameter search on the rolling splits
python src/validate.py rolling   # compare models on future months
python src/validate.py signal    # is quote_signal safe to use?
python src/validate.py kfold     # shuffled and unseen-city 5-fold
python src/validate.py holdout   # September-October
python -m pytest tests
```

## How it works

1. **Clean.** Drop training loads whose rate per mile is more than 1.65x away from the usual one
   for their equipment and distance; fix negative weights; fill missing values.
2. **Remove the calendar effect.** Market index, weekday, a ramp through the last month of each
   quarter, and a slow trend that is held flat after the training period.
3. **Learn the load's price.** Average of a Ridge regression and gradient-boosted trees, both
   predicting log rate per mile.
4. **Predict.** Add the calendar effect for the load's date and multiply by distance.

`quote_signal` is not used. It tracks rate per mile closely in most months, but its sign flips
between months and it carries no such link in August, November or December.

## Files

| Path | Contents |
|---|---|
| `src/features.py` | Cleaning, features, corrupted-rate filter |
| `src/model.py` | Calendar effect, Ridge, boosting and blend |
| `src/validate.py` | Rolling splits, tuning, k-fold, holdout |
| `src/predict.py` | Final training and both prediction files |
| `models/rate_model.joblib` | Trained model (load with `src/` on the Python path) |
| `validation_predictions.csv` | Final predictions |
| `scorer_results/candidate_december.png` | December chart from `score.py` |
