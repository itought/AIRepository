import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf
from chronos import BaseChronosPipeline

COMPANIES = {"1": "AAPL", "2": "MSFT", "3": "NVDA"}

EXPERIMENT = {"A": {"percentage": 50, "model": "amazon/chronos-bolt-small"},
              "B": {"percentage": 50, "model": "amazon/chronos-t5-small"}}


def get_group(user):
    users = json.load(open("ab_users.json")) if os.path.exists("ab_users.json") else {}
    if user not in users:
        users[user] = random.choices(list(EXPERIMENT), [g["percentage"] for g in EXPERIMENT.values()])[0]
        json.dump(users, open("ab_users.json", "w"))
    return users[user]


def predict(model, prices, days):
    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    _, mean = pipe.predict_quantiles(torch.tensor(prices.values, dtype=torch.float32), prediction_length=days)
    return mean[0].numpy()


user = input("Ваше имя: ")
group = get_group(user)
model = EXPERIMENT[group]["model"]
print(f"Группа {group}, модель {model}")

ticker = COMPANIES[input("Компания (1 - Apple, 2 - Microsoft, 3 - NVIDIA): ")]
days = int(input("Дней прогноза (5, 10, 30): "))
close = yf.Ticker(ticker).history(period="2y")["Close"].dropna()

error = close[-10:].values - predict(model, close[:-10], 10)
mae = np.mean(np.abs(error))
print(f"MAE = {mae:.2f}, RMSE = {np.sqrt(np.mean(error ** 2)):.2f}")

forecast = predict(model, close, days)
dates = pd.bdate_range(close.index[-1], periods=days + 1)[1:]
print(f"\n{ticker}, сейчас: ${close.iloc[-1]:.2f}")
for date, price in zip(dates, forecast):
    print(f"{date.date()}: Цена - ${price:.2f}")
pd.DataFrame({"date": dates.date, "price": forecast}).to_csv("stock_predictions.csv", index=False)

pd.DataFrame([{"user": user, "group": group, "ticker": ticker, "MAE": mae}]).to_csv(
    "ab_log.csv", mode="a", index=False, header=not os.path.exists("ab_log.csv"))
print("\nСредняя MAE по группам:")
print(pd.read_csv("ab_log.csv").groupby("group")["MAE"].mean().round(2).to_string())

plt.plot(close[-120:], label="История")
plt.plot(dates, forecast, "r--", label="Прогноз")
plt.axvline(close.index[-1], color="black", linestyle=":")
plt.legend()
plt.show()