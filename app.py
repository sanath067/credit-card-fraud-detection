import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)


def load_pickle(name):
    with open(os.path.join(BASE_DIR, name), "rb") as file:
        return pickle.load(file)


model = load_pickle("model.pkl")
encoders = load_pickle("encoders.pkl")
columns = load_pickle("columns.pkl")
cutoff = load_pickle("cutoff.pkl")  # fraud score from which a transaction is reported as fraud

# The values the model knows for each category
OPTIONS = {col: [str(value) for value in encoder.classes_] for col, encoder in encoders.items()}

# Allowed range and type of each number in the form
NUMBERS = {
    'amt': ('Amount', float, 0.01, 1000000),
    'zip': ('Zip', int, 1, 99999),
    'lat': ('Latitude', float, -90, 90),
    'long': ('Longitude', float, -180, 180),
    'city_pop': ('City population', int, 1, 50000000),
    'age': ('Age', int, 13, 120),
    'hour': ('Hour', int, 0, 23),
    'day': ('Day', int, 1, 31),
    'weekday': ('Weekday', int, 0, 6),
}

stats = {"total": 0, "fraud": 0, "safe": 0}


class InvalidInput(ValueError):
    """A form field is missing or has an unusable value"""


def read_form(form):
    """Check the form values and convert them to the numbers the model expects"""
    row = {}
    for col, options in OPTIONS.items():
        value = form.get(col, '').strip()
        if value not in options:
            raise InvalidInput(f"{col.capitalize()}: please choose a value from the list.")
        row[col] = options.index(value)

    for col, (label, convert, low, high) in NUMBERS.items():
        try:
            row[col] = convert(form.get(col, '').strip())
        except ValueError:
            raise InvalidInput(f"{label} must be a {'whole ' if convert is int else ''}number.")
        if not low <= row[col] <= high:
            raise InvalidInput(f"{label} must be between {low} and {high}.")

    return pd.DataFrame([row])[columns]


def show_form(form=None, error=None):
    return render_template("index.html", options=OPTIONS, numbers=NUMBERS, stats=stats, form=form or {}, error=error)


@app.route('/')
def home():
    return show_form()


@app.route('/predict', methods=["POST"])
def predict():
    try:
        data = read_form(request.form)
    except InvalidInput as e:
        return show_form(request.form, str(e)), 400

    score = float(model.predict_proba(data)[0][1])

    stats["total"] += 1
    if score >= cutoff:
        stats["fraud"] += 1
        result = "🚨 Fraud Detected!"
    else:
        stats["safe"] += 1
        result = "✅ Safe Transaction"

    return render_template("result.html", result=result, score=round(score * 100, 1), cutoff=round(cutoff * 100, 1))


@app.route('/health')
def health():
    return {"status": "healthy"}


if __name__ == '__main__':
    app.run(port=int(os.environ.get("PORT", 5000)))
