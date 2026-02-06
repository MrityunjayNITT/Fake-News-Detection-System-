from news_fetcher import fetch_news

news = fetch_news(query="technology")

for article in news:
    print(article["text"])
