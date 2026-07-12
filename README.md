# AI Internship Projects – Codec Technologies

This repository contains two AI/ML projects completed as part of my 1-Month Artificial Intelligence Internship at Codec Technologies.

## Projects Included

### 1. Customer Service Chatbot
A rule-based and simple NLP-based chatbot that answers basic customer queries like greetings, order status, shipping, returns, contact info, pricing, and product details.

### 2. Stock Price Predictor
A machine learning project that predicts stock closing prices using historical data. It uses Linear Regression and Random Forest Regressor.

## Features

- Customer service chatbot with rule-based responses
- Simple NLP using NLTK
- Stock price prediction using historical data
- Comparison of actual vs predicted prices
- Visualization of prediction results

## Requirements

### For Chatbot
- Python
- NLTK

### For Stock Predictor
- Python
- yfinance
- pandas
- numpy
- scikit-learn
- matplotlib

## Project Structure

```text
ai-internship-projects/
│
├── chatbot/
│   ├── customer_service_chatbot.py
│   ├── download_nltk_data.py
│   └── requirements_chatbot.txt
│
└── stock_price_predictor/
    ├── src/
    │   └── main_stock.py
    ├── actual_vs_predicted.png
    └── requirements.txt


    🌟🌟🌟HOW TO RUN
           
           🌟cd stock_price_predictor
                    pip install -r requirements.txt
                    python src/main_stock.pycd chatbot
                    
            🌟cd chatbot        
                    pip install -r
                    requirements_chatbot.txt
                    python download_nltk_data.py
                    python customer_service_chatbot.py  