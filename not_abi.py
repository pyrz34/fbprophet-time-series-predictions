from prophet import Prophet
import yfinance as yf
import pandas as pd

# Veri çek
df = yf.download("GOOG", "2019-01-01", "2024-04-26")

# Sadece kapanış fiyatı
df = df[["Close"]].reset_index()
df.columns = ["ds", "y"]

# Tarihleri datetime olarak güvenli biçimde ayarla
df['ds'] = pd.to_datetime(df['ds'], format='%Y-%m-%d', errors='coerce')

# Geçersiz satırları çıkar
df = df[df['ds'].notna() & df['y'].notna()]

# Prophet modelini oluştur ve fit et
model = Prophet()
model.fit(df)

# Tahmin için geleceğe tarih oluştur
future = model.make_future_dataframe(periods=30)  # 30 gün sonrası
forecast = model.predict(future)

# Sonuçları görüntüle
print(forecast[['ds','yhat','yhat_lower','yhat_upper']].tail())


gelecek=model.make_future_dataframe(360)
tahmin=model.predict(gelecek)
model.plot(tahmin);
