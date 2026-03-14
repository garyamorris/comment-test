# youtube_live_moment_tracking.py
# pip install openai numpy scikit-learn

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import numpy as np
import json

client = OpenAI()

seed_comments = [
    "Roy Keane, absolutely hilarious. 😂😂",
    "Roy, absolutely class quick come backs 👏😄",
    "I need subtitles for Rooney lol",
    "As an Aussie I'm afraid I just cannot understand Wayne Rooney.",
    "This podcast really needs a sponsor 😅",
    "Perfectly timed, for the drive home after work",
    "Keano hates gk passing from back 😭",
    "Wazza's views on the keeper incident is so refreshing saying he would've taken him off for less",
]

incoming_comments = [
    "55:10 Hahaha The most Roy reply ever lol",
    "YES! ROONEY!!! 🔥",
    "that zip on wrighty's jacket would drive me mad 😆",
    "Roy was on one today not in the mood lol",
    "Good morning all",
    "Wrighty SPOT ON about the FA Cup - it should all be on terrestrial TV",
    "Gary to Roy: Hang on, why do you think 1-1? Roy: Because I think they'll get 1 goal & the other team will score 🤣",
    "I love the bromance between Roy and Wright 😂",
    "Spurs are going down quicker than Bonnie Blue",
    "I agree with Roy about the illness, you're either okay or you're not",
]


def embed_texts(texts, model="text-embedding-3-large"):
    response = client.embeddings.create(model=model, input=texts)
    vectors = np.array([x.embedding for x in response.data], dtype=np.float32)
    return normalize(vectors)


def summarise_cluster(comments):
    prompt = f"""
You are analysing football fan comments.

Turn this cluster into one fan moment.

Return ONLY valid JSON:
{{
  "title": "short headline",
  "summary": "one or two sentences",
  "tone": "humour|banter|praise|criticism|debate|meta",
  "entities": ["entity1", "entity2"]
}}

Comments:
{json.dumps(comments, ensure_ascii=False, indent=2)}
""".strip()

    response = client.responses.create(
        model="gpt-5.4",
        input=prompt
    )

    try:
        return json.loads(response.output_text)
    except Exception:
        return {
            "title": "Fan discussion moment",
            "summary": "Fans are reacting to a recurring discussion point.",
            "tone": "discussion",
            "entities": []
        }


class ClusterStore:
    def __init__(self, similarity_threshold=0.78):
        self.similarity_threshold = similarity_threshold
        self.clusters = []

    def add_comment(self, comment, vector):
        if not self.clusters:
            self.clusters.append({
                "comments": [comment],
                "vectors": [vector],
                "centroid": vector.copy()
            })
            return 0

        centroids = np.vstack([c["centroid"] for c in self.clusters])
        sims = cosine_similarity([vector], centroids)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.similarity_threshold:
            cluster = self.clusters[best_idx]
            cluster["comments"].append(comment)
            cluster["vectors"].append(vector)
            cluster["centroid"] = normalize(
                np.mean(np.vstack(cluster["vectors"]), axis=0, keepdims=True)
            )[0]
            return best_idx
        else:
            self.clusters.append({
                "comments": [comment],
                "vectors": [vector],
                "centroid": vector.copy()
            })
            return len(self.clusters) - 1

    def ranked_moments(self):
        moments = []

        for idx, cluster in enumerate(self.clusters):
            centroid = cluster["centroid"]
            vectors = np.vstack(cluster["vectors"])
            sims = cosine_similarity(vectors, [centroid]).flatten()
            confidence = float(np.mean(sims))

            summary = summarise_cluster(cluster["comments"][:6])

            moments.append({
                "cluster_id": idx,
                "title": summary["title"],
                "summary": summary["summary"],
                "tone": summary["tone"],
                "entities": summary["entities"],
                "engagement": len(cluster["comments"]),
                "confidence": round(confidence, 2),
                "comments": cluster["comments"][:5]
            })

        moments.sort(
            key=lambda x: (x["engagement"] * 0.7) + (x["confidence"] * 10 * 0.3),
            reverse=True
        )
        return moments


store = ClusterStore(similarity_threshold=0.78)

# seed initial clusters
seed_vectors = embed_texts(seed_comments)
for comment, vector in zip(seed_comments, seed_vectors):
    store.add_comment(comment, vector)

# stream comments in one by one
incoming_vectors = embed_texts(incoming_comments)
for comment, vector in zip(incoming_comments, incoming_vectors):
    cluster_id = store.add_comment(comment, vector)
    print(f"NEW COMMENT -> cluster {cluster_id}: {comment}")

print("\n" + "=" * 80)
print("LIVE FAN MOMENTS")
print("=" * 80)

for i, moment in enumerate(store.ranked_moments(), start=1):
    print(f"\n#{i} {moment['title']} [{moment['tone']}]")
    print(moment["summary"])
    print(f"Engagement: {moment['engagement']}  Confidence: {moment['confidence']}")
    print("Entities:", ", ".join(moment["entities"]) if moment["entities"] else "None")
    print("Comments:")
    for c in moment["comments"]:
        print(" -", c)
