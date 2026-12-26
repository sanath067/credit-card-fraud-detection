# Credit Card Fraud Detection Web App

**Live demo:** https://credit-card-fraud-detection-wkd8.onrender.com (the first visit may be slow while the app wakes up)

## Overview

This project is a machine learning-based web application that predicts whether a credit card transaction is fraudulent or legitimate.

The application allows users to enter transaction details through a simple web interface and instantly receive a prediction along with a fraud score.

## Features

- Fraud detection using Machine Learning
- User-friendly web interface
- Real-time prediction
- Fraud score
- Transaction statistics dashboard

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-Learn
- Imbalanced-learn (SMOTE)
- HTML
- CSS

## Project Structure

├── app.py  
├── train.py  
├── model.pkl  
├── encoders.pkl  
├── columns.pkl  
├── cutoff.pkl  
├── requirements.txt  
├── requirements-train.txt (only needed for training)  
├── render.yaml (deployment settings)  
├── templates/  
│   ├── index.html  
│   └── result.html  
├── static/  
│   └── css/style.css  

## How to Run

1. Clone the repository

```bash
git clone <repository-link>
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the application

```bash
python app.py
```

4. Open your browser and visit

```text
http://127.0.0.1:5000
```

## Machine Learning Workflow

- Data preprocessing
- Feature encoding
- Model training
- Fraud prediction
- Result visualization

## Model and Results

The model is a Random Forest trained on [simulated card transactions](https://huggingface.co/datasets/pointe77/credit-card-transaction), not real bank data. Fraud is rare (about 0.4% of the test transactions), so I also tested SMOTE, which adds artificial fraud examples to the training data.

Both versions were tested on 555,719 later transactions that were not used for training, of which 2,145 are fraud:

| | Random Forest | Random Forest + SMOTE |
|---|---|---|
| Precision (fraud warnings that are correct) | **91.5%** | 82.5% |
| Recall (fraud that is caught) | 75.7% | **76.5%** |
| False alarms | **151** | 348 |
| ROC-AUC | **0.993** | 0.987 |
| Average precision | **0.861** | 0.817 |

SMOTE caught slightly more fraud but more than doubled the false alarms, so the app uses the Random Forest without SMOTE. The choice and the cutoff for a fraud warning are based on separate validation data, not on the test data.

Accuracy is not reported because a model that never reports fraud would already be 99.6% accurate. The fraud score is not an exact probability, because the training data contains a larger share of fraud than the real data.

To train the model again, download the train and test files of the dataset and run:

```bash
pip install -r requirements-train.txt
python train.py train.csv test.csv
```

## Future Improvements

- Catch more fraud without adding false alarms
- Add transaction history
- Real-time fraud monitoring

## Author

Sanath Shetty

B.Tech – Information Science & Engineering

LinkedIn: www.linkedin.com/in/sanath-shetty-b7895b289
