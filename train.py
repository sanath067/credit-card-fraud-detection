"""Train a Random Forest with and without SMOTE, and save the better one.

Usage: python train.py path/to/train.csv path/to/test.csv

Dataset: https://huggingface.co/datasets/pointe77/credit-card-transaction
"""
import pickle
import sys

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import LabelEncoder

CATEGORICAL = ['merchant', 'category', 'gender', 'city', 'state', 'job']
# Only details that the web form asks for
COLUMNS = ['merchant', 'category', 'amt', 'gender', 'city', 'state', 'zip', 'lat', 'long', 'city_pop', 'job',
           'age', 'hour', 'day', 'weekday']


def load(path):
    source = [col for col in COLUMNS if col not in ('age', 'hour', 'day', 'weekday')]
    df = pd.read_csv(path, usecols=source + ['trans_date_trans_time', 'dob', 'is_fraud'],
                     dtype={**{col: 'category' for col in CATEGORICAL + ['dob']}, 'amt': 'float32', 'lat': 'float32',
                            'long': 'float32', 'zip': 'int32', 'city_pop': 'int32', 'is_fraud': 'int8'})
    time = pd.to_datetime(df.pop('trans_date_trans_time'), format='%Y-%m-%d %H:%M:%S')
    birth_year = df.pop('dob').astype(str).str[:4].astype('int16')
    df['age'] = (time.dt.year - birth_year).astype('int16')
    df['hour'] = time.dt.hour.astype('int8')
    df['day'] = time.dt.day.astype('int8')
    df['weekday'] = time.dt.day_of_week.astype('int8')  # 0 = Monday
    return df


def encode(df, encoders):
    """Replace each category by its number, or -1 if it is not in the training data"""
    for col, encoder in encoders.items():
        numbers = {value: i for i, value in enumerate(encoder.classes_)}
        df[col] = df[col].astype(object).map(numbers).fillna(-1).astype('int32')
    return df


def train_model(X, y):
    model = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2, max_features=5, n_jobs=2,
                                   random_state=42)
    return model.fit(X, y)


def best_cutoff(actual, probability):
    """The cutoff with the best balance of precision and recall (F1 score)"""
    precision, recall, cutoffs = precision_recall_curve(actual, probability)
    f1 = 2 * precision * recall / (precision + recall).clip(1e-9)
    return float(cutoffs[f1[:-1].argmax()])


def main(train_path, test_path):
    train = load(train_path)
    encoders = {col: LabelEncoder().fit(train[col].astype(str)) for col in CATEGORICAL}
    train = encode(train, encoders)
    test = encode(load(test_path), encoders)

    # The rows are in order of time: use the last 15% to compare the models and to choose the cutoff
    split = int(len(train) * 0.85)
    fit, validation = train[:split], train[split:]

    # Train on all fraud and 200,000 random normal transactions, so that it runs on a small computer
    normal = fit[fit['is_fraud'] == 0].sample(200000, random_state=42)
    fit = pd.concat([fit[fit['is_fraud'] == 1], normal])
    X, y = fit[COLUMNS], fit['is_fraud']

    # SMOTE creates artificial fraud rows. SMOTENC is the version for data with categories.
    smote = SMOTENC([COLUMNS.index(col) for col in CATEGORICAL], sampling_strategy=0.2, random_state=42)

    results = []
    for name, resample in (('Random Forest', None), ('Random Forest + SMOTE', smote)):
        model = train_model(*(resample.fit_resample(X, y) if resample else (X, y)))
        probability = model.predict_proba(validation[COLUMNS])[:, 1]
        score = average_precision_score(validation['is_fraud'], probability)
        cutoff = best_cutoff(validation['is_fraud'], probability)
        results.append((score, name, model, cutoff))

        # Evaluate on later transactions that were not used for training or for choosing the cutoff
        actual, probability = test['is_fraud'], model.predict_proba(test[COLUMNS])[:, 1]
        prediction = probability >= cutoff
        print(f'\n{name}')
        print(f'Validation average precision: {score:.3f}, cutoff: {cutoff:.3f}')
        print(f'Precision: {precision_score(actual, prediction):.3f}')
        print(f'Recall: {recall_score(actual, prediction):.3f}')
        print(f'ROC-AUC: {roc_auc_score(actual, probability):.4f}')
        print(f'Average precision: {average_precision_score(actual, probability):.3f}')
        print('Confusion matrix (rows: actual, columns: predicted):')
        print(confusion_matrix(actual, prediction), flush=True)

    # Keep the model that is better on the validation data
    _, name, model, cutoff = max(results, key=lambda result: result[0])
    model.n_jobs = 1  # the app predicts one transaction at a time
    for file_name, value in (('model', model), ('encoders', encoders), ('columns', COLUMNS), ('cutoff', cutoff)):
        with open(f'{file_name}.pkl', 'wb') as file:
            pickle.dump(value, file)
    print(f'\nSaved: {name}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
