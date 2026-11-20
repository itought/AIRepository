import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf
from chronos import BaseChronosPipeline


def predict(model, prices, days):
    pipe = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    _, mean = pipe.predict_quantiles(torch.tensor(prices.values, dtype=torch.float32), prediction_length=days)
    return mean[0].numpy()


ticker = input("Компанія (APPLE, MICRFOSOFT, NVIDIA): ")
days = int(input("Днів прогнозу (5, 10, 30): "))
close = yf.Ticker(ticker).history(period="2y")["Close"].dropna()

for model in ["amazon/chronos-bolt-small", "amazon/chronos-t5-small"]:
    error = close[-10:].values - predict(model, close[:-10], 10)
    print(model, "MAE:", np.mean(np.abs(error)), "RMSE:", np.sqrt(np.mean(error ** 2)))



forecast = predict("amazon/chronos-bolt-small", close, days)
dates = pd.bdate_range(close.index[-1], periods=days + 1)[1:]
result = pd.DataFrame({"date": dates.date, "price": forecast, "change_%": (forecast / close.iloc[-1] - 1) * 100})
print(result)
result.to_csv("stock_predictions.csv", index=False)

plt.plot(close[-120:], label="Історія")
plt.plot(dates, forecast, "r--", label="Прогноз")
plt.axvline(close.index[-1], color="black", linestyle=":")
plt.legend()
plt.show()
