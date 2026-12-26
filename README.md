# Credit Card Fraud Detection Web App

**Live demo:** https://credit-card-fraud-detection-wkd8.onrender.com (the first visit may be slow while the app wakes up)

## Overview

This project is a machine learning-based web application that predicts whether a credit card transaction is fraudulent or legitimate.

The application allows users to enter transaction details through a simple web interface and instantly receive a prediction along with the fraud probability.

## Features

- Fraud detection using Machine Learning
- User-friendly web interface
- Real-time prediction
- Fraud probability score
- Transaction statistics dashboard

## Technologies Used

- Python
- Flask
- Pandas
- Scikit-Learn
- XGBoost
- HTML
- CSS

## Project Structure

├── app.py  
├── train.py  
├── model.pkl  
├── encoders.pkl  
├── columns.pkl  
├── requirements.txt  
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

The model is an XGBoost classifier trained on [simulated card transactions](https://huggingface.co/datasets/pointe77/credit-card-transaction), not real bank data. It was tested on 555,719 later transactions that were not used for training, of which 2,145 are fraud:

| Metric | Result |
|---|---|
| Precision (fraud warnings that are correct) | 91.0% |
| Recall (fraud that is caught) | 73.9% |
| ROC-AUC | 0.995 |
| Average precision | 0.859 |

Accuracy is not reported because only about 0.4% of the transactions are fraud.

To train the model again, download the train and test files of the dataset and run:

```bash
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
