# review_embedding_clustering.py
# pip install openai scikit-learn numpy

from openai import OpenAI
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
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

# 1️⃣ Create embeddings
response = client.embeddings.create(
    model="text-embedding-3-large",
    input=comments
)

vectors = np.array([e.embedding for e in response.data])

# 2️⃣ Normalize (important for cosine similarity)
vectors = normalize(vectors)

# 3️⃣ Cluster using cosine distance
clusterer = AgglomerativeClustering(
    n_clusters=3,
    metric="cosine",
    linkage="average"
)

labels = clusterer.fit_predict(vectors)

# 4️⃣ Print grouped results
groups = {}
for comment, label in zip(comments, labels):
    groups.setdefault(label, []).append(comment)

for g, items in groups.items():
    print(f"\nGroup {g}")
    for i in items:
        print(" -", i)
