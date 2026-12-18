# Diabetes Risk Prediction

A scikit-learn model that predicts whether a patient is likely to have diabetes from 8 health measurements. Built as a learning project in Python.

## What I did

- Loaded 768 patient records (Pima Indians Diabetes dataset, via `fetch_openml`)
- Cleaned the data with pandas: zeros in glucose, blood pressure, skin thickness, insulin and BMI actually mean "not measured", so I treated them as missing and filled them with each column's median
- Trained a Random Forest classifier on 80% of the data and tested it on the hidden 20%

## Results

- **Accuracy: 77.9%** on 154 patients the model had never seen (a model that always says "no diabetes" would score about 65%)
- **Recall for diabetes: 59%**, so the model misses some positive cases
- **Most important feature:** glucose (27%), followed by BMI (16%)

## Limitations

- Educational project, not a medical tool and not medical advice
- Missing values are filled before the train-test split, which leaks a little information; a scikit-learn Pipeline would fix this
- Next step: tune the model to improve recall

## Run it

```
pip install -r requirements.txt
python diabetes.py
```
