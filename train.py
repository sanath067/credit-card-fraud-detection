"""Train the fraud model.

Usage: python train.py path/to/train.csv path/to/test.csv

Dataset: https://huggingface.co/datasets/pointe77/credit-card-transaction
"""
import pickle
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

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
    df['weekday'] = time.dt.dayofweek.astype('int8')  # 0 = Monday
    return df


def encode(df, encoders):
    """Replace each category by its number, or -1 if it is not in the training data"""
    for col, encoder in encoders.items():
        numbers = {value: i for i, value in enumerate(encoder.classes_)}
        df[col] = df[col].astype(object).map(numbers).fillna(-1).astype('int32')
    return df


def main(train_path, test_path):
    train = load(train_path)
    encoders = {col: LabelEncoder().fit(train[col].astype(str)) for col in CATEGORICAL}
    train = encode(train, encoders)

    # The rows are in order of time: use the last 15% to decide when to stop training
    split = int(len(train) * 0.85)
    X, y = train[COLUMNS], train['is_fraud']
    model = XGBClassifier(n_estimators=600, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                          tree_method='hist', eval_metric='aucpr', early_stopping_rounds=40, random_state=42)
    model.fit(X[:split], y[:split], eval_set=[(X[split:], y[split:])], verbose=50)
    print('Trees used:', model.best_iteration + 1)

    # Evaluate on later transactions that were not used for training
    test = encode(load(test_path), encoders)
    probability = model.predict_proba(test[COLUMNS])[:, 1]
    prediction = probability >= 0.5
    actual = test['is_fraud']
    print(f'Precision: {precision_score(actual, prediction):.3f}')
    print(f'Recall: {recall_score(actual, prediction):.3f}')
    print(f'ROC-AUC: {roc_auc_score(actual, probability):.4f}')
    print(f'Average precision: {average_precision_score(actual, probability):.3f}')
    print('Confusion matrix (rows: actual, columns: predicted):')
    print(confusion_matrix(actual, prediction))

    for name, value in (('model', model), ('encoders', encoders), ('columns', COLUMNS)):
        with open(f'{name}.pkl', 'wb') as file:
            pickle.dump(value, file)
    print('Saved model.pkl, encoders.pkl and columns.pkl')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
