# review_sentiment_anchor_scoring.py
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

# anchor phrases representing sentiment extremes
anchors = [
    "a very positive customer review full of praise",
    "a very negative customer review expressing frustration"
]

texts = comments + anchors

# create embeddings
response = client.embeddings.create(
    model="text-embedding-3-large",
    input=texts
)

vectors = np.array([e.embedding for e in response.data])

comment_vectors = vectors[:len(comments)]
positive_anchor = vectors[-2]
negative_anchor = vectors[-1]

results = []

# compute sentiment score
for comment, vec in zip(comments, comment_vectors):

    pos_sim = cosine_similarity([vec], [positive_anchor])[0][0]
    neg_sim = cosine_similarity([vec], [negative_anchor])[0][0]

    sentiment_score = pos_sim - neg_sim

    results.append((comment, sentiment_score))

# sort from most negative to most positive
results.sort(key=lambda x: x[1])

for comment, score in results:
    print(f"{score:.3f}  |  {comment}")
