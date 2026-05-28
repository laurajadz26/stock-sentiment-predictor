import feedparser
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from textblob import TextBlob
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

STOCK_TICKER = "AMZN"
SEARCH_QUERY = "Amazon stock OR Amazon earnings OR AWS"
NEWS_LIMIT = 100

rss_url = (
    "https://news.google.com/rss/search?q="
    + SEARCH_QUERY.replace(" ", "+")
    + "&hl=en-US&gl=US&ceid=US:en"
)

feed = feedparser.parse(rss_url)

news_rows = []

for entry in feed.entries[:NEWS_LIMIT]:
    headline = entry.title
    published = entry.published

    sentiment = TextBlob(headline).sentiment.polarity

    news_rows.append({
        "date": published,
        "headline": headline,
        "sentiment": sentiment
    })

news_df = pd.DataFrame(news_rows)

news_df["date"] = pd.to_datetime(news_df["date"], format="mixed", utc=True).dt.date
news_df.to_csv("data/recent_amazon_news.csv", index=False)

daily_sentiment = (
    news_df.groupby("date")["sentiment"]
    .mean()
    .reset_index()
    .rename(columns={"sentiment": "avg_sentiment"})
)

stock = yf.download(STOCK_TICKER, period="6mo", progress=False, auto_adjust=False)

if isinstance(stock.columns, pd.MultiIndex):
    stock.columns = stock.columns.get_level_values(0)

stock = stock.reset_index()
stock["date"] = pd.to_datetime(stock["Date"]).dt.date
stock["daily_return"] = stock["Close"].pct_change()
stock["movement"] = stock["daily_return"].apply(
    lambda x: "Increase" if x > 0 else "Decrease"
)

merged = pd.merge(daily_sentiment, stock, on="date", how="inner")

merged["predicted_movement"] = merged["avg_sentiment"].apply(
    lambda x: "Increase" if x > 0 else "Decrease"
)

if len(merged) > 1:
    correlation = merged["avg_sentiment"].corr(merged["daily_return"])
    accuracy = (
        merged["predicted_movement"] == merged["movement"]
    ).mean() * 100
else:
    correlation = 0
    accuracy = 0

merged.to_csv("data/sentiment_stock_analysis.csv", index=False)

ml_accuracy = 0

if len(merged) >= 10:
    merged["target"] = merged["movement"].apply(
        lambda x: 1 if x == "Increase" else 0
    )

    X = merged[["avg_sentiment"]]
    y = merged["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    ml_accuracy = model.score(X_test, y_test) * 100

print("\nRecent Amazon News Sentiment Analysis")
print("------------------------------------")
print(f"Articles analyzed: {len(news_df)}")
print(f"Matching trading days analyzed: {len(merged)}")
print(f"Correlation between sentiment and stock return: {correlation:.4f}")
print(f"Prediction accuracy: {accuracy:.2f}%")
print(f"Machine learning model accuracy: {ml_accuracy:.2f}%")

average_recent_sentiment = news_df["sentiment"].tail(20).mean()

if average_recent_sentiment > 0.15:
    tomorrow_prediction = "BUY"
elif average_recent_sentiment < -0.15:
    tomorrow_prediction = "SELL"
else:
    tomorrow_prediction = "HOLD"

print(f"\nPredicted next market movement: {tomorrow_prediction}")
print(f"Average recent sentiment score: {average_recent_sentiment:.4f}")

confidence_score = min(abs(average_recent_sentiment) * 100, 100)

print(f"Trading confidence score: {confidence_score:.2f}%")

print("\nSample recent headlines:")
print(news_df[["date", "headline", "sentiment"]].head(10))

plt.figure(figsize=(10, 6))
plt.scatter(merged["avg_sentiment"], merged["daily_return"])
plt.title("Amazon News Sentiment vs. Stock Return")
plt.xlabel("Average Daily News Sentiment")
plt.ylabel("Amazon Daily Stock Return")
plt.axhline(0)
plt.axvline(0)
plt.savefig("figures/sentiment_vs_stock_return.png")
print("\nChart saved to figures/sentiment_vs_stock_return.png")

positive_count = len(news_df[news_df["sentiment"] > 0])
negative_count = len(news_df[news_df["sentiment"] < 0])
neutral_count = len(news_df[news_df["sentiment"] == 0])

plt.figure(figsize=(8,5))

categories = ["Positive", "Negative", "Neutral"]
values = [positive_count, negative_count, neutral_count]

plt.bar(categories, values)

plt.title("Amazon News Sentiment Distribution")
plt.xlabel("Sentiment Type")
plt.ylabel("Number of Headlines")

plt.savefig("figures/sentiment_distribution.png")

print("Chart saved to figures/sentiment_distribution.png")
