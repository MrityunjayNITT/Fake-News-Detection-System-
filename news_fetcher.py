from newsapi import NewsApiClient
import os
from dotenv import load_dotenv

load_dotenv()

def fetch_news(query='politics',page_size=5):
    api_key=os.getenv("NEWS_API_KEY")

    newsapi=NewsApiClient(api_key=api_key)


    response = newsapi.get_everything(
        q=query,
        language="en",
        sort_by="publishedAt",
        page_size=page_size
    )
    articles_data=[]

    for article in response["articles"]:
        title = article.get("title") or ""
        description = article.get("description") or ""

        combined_text = (title + " " + description).strip()
        if combined_text:
            articles_data.append({
                "source": article["source"]["name"],
                "text": combined_text
            })

    return articles_data
