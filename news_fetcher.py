import os

from dotenv import load_dotenv
from newsapi import NewsApiClient

load_dotenv()


def fetch_live_news(query="politics", page_size=5):
    """Fetch recent news articles from NewsAPI."""

    api_key = os.getenv("NEWS_API_KEY")

    if not api_key:
        raise ValueError(
            "NEWS_API_KEY not found in environment variables"
        )

    newsapi = NewsApiClient(api_key=api_key)

    response = newsapi.get_everything(
        q=query,
        language="en",
        sort_by="publishedAt",
        page_size=page_size
    )

    articles_data = []

    for article in response.get("articles", []):

        title = article.get("title") or ""
        description = article.get("description") or ""

        combined_text = (
            f"{title} {description}"
        ).strip()

        if combined_text:

            articles_data.append({
                "title": title,
                "description": description,
                "source": (
                    article.get("source", {}).get(
                        "name",
                        "Unknown"
                    )
                ),
                "url": article.get("url"),
                "published_at": article.get("publishedAt"),
                "text": combined_text
            })

    return articles_data