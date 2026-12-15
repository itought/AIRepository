import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf
from chronos import BaseChronosPipeline

COMPANIES = {"1": "AAPL", "2": "MSFT", "3": "NVDA"}


def predict(model, prices, days):
    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    _, mean = pipe.predict_quantiles(torch.tensor(prices.values, dtype=torch.float32), prediction_length=days)
    return mean[0].numpy()


ticker = COMPANIES[input("Компания (1 - Apple, 2 - Microsoft, 3 - NVIDIA): ")]
days = int(input("Дней прогноза (5, 10, 30): "))
close = yf.Ticker(ticker).history(period="2y")["Close"].dropna()

for model in ["amazon/chronos-bolt-small", "amazon/chronos-t5-small"]:
    error = close[-10:].values - predict(model, close[:-10], 10)
    print(f"{model}: MAE = {np.mean(np.abs(error)):.2f}, RMSE = {np.sqrt(np.mean(error ** 2)):.2f}")

forecast = predict("amazon/chronos-bolt-small", close, days)
dates = pd.bdate_range(close.index[-1], periods=days + 1)[1:]
print(f"\n{ticker}, сейчас: ${close.iloc[-1]:.2f}")
for date, price in zip(dates, forecast):
    print(f"{date.date()}: Цена - ${price:.2f}")

pd.DataFrame({"date": dates.date, "price": forecast}).to_csv("stock_predictions.csv", index=False)

plt.plot(close[-120:], label="История")
plt.plot(dates, forecast, "r--", label="Прогноз")
plt.axvline(close.index[-1], color="black", linestyle=":")
plt.legend()
plt.show()