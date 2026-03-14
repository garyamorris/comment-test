# review_sentiment_anchor_grouping.py
# pip install openai numpy scikit-learn

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

client = OpenAI()

comments = [
    "I love this product, it's amazing",
    "Fantastic quality and works perfectly",
    "Really happy with this purchase",
    "It's okay, nothing special",
    "Does the job but could be better",
    "Pretty average overall",
    "This is terrible, it broke immediately",
    "Really disappointed with the quality",
    "Waste of money",
]
comments = [f"Customer review sentiment: {c}" for c in comments]

# sentiment anchors
anchors = {
    "positive": "a very positive customer review",
    "neutral": "a neutral customer review",
    "negative": "a very negative customer review"
}

texts = comments + list(anchors.values())

# create embeddings
response = client.embeddings.create(
    model="text-embedding-3-large",
    input=texts
)

vectors = np.array([e.embedding for e in response.data])

comment_vectors = vectors[:len(comments)]
anchor_vectors = vectors[len(comments):]

# compute similarity
results = {}

for comment, vec in zip(comments, comment_vectors):
    sims = cosine_similarity([vec], anchor_vectors)[0]
    sentiment = list(anchors.keys())[np.argmax(sims)]
    results.setdefault(sentiment, []).append(comment)

# output grouped by sentiment
for sentiment, items in results.items():
    print(f"\n{sentiment.upper()}")
    for i in items:
        print("-", i)
