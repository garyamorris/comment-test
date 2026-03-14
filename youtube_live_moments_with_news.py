# youtube_live_moments_with_news.py
# pip install openai numpy scikit-learn

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import numpy as np
import json
import time

client = OpenAI()

# ------------------------------------------------------------------
# 1. Seed streams
# In a real system these would come from APIs, scraping, webhooks, etc.
# ------------------------------------------------------------------

comment_stream = [
    {"type": "comment", "text": "Roy Keane, absolutely hilarious. 😂😂", "source": "youtube"},
    {"type": "comment", "text": "I need subtitles for Rooney lol", "source": "youtube"},
    {"type": "comment", "text": "This podcast really needs a sponsor 😅", "source": "youtube"},
    {"type": "comment", "text": "Wrighty SPOT ON about the FA Cup - it should all be on terrestrial TV", "source": "youtube"},
    {"type": "comment", "text": "Keano hates gk passing from back 😭", "source": "youtube"},
    {"type": "comment", "text": "Gary to Roy: Hang on, why do you think 1-1? Roy: Because I think they'll get 1 goal & the other team will score 🤣", "source": "youtube"},
    {"type": "comment", "text": "Roy was on one today not in the mood lol", "source": "youtube"},
    {"type": "comment", "text": "As an Aussie I'm afraid I just cannot understand Wayne Rooney. The subtitles help...but not much 🙄😆", "source": "youtube"},
    {"type": "comment", "text": "Wazza's views on the keeper incident is so refreshing saying he would've taken him off for less", "source": "youtube"},
    {"type": "comment", "text": "What an episode 😂😂😂", "source": "youtube"},
]

news_stream = [
    {
        "type": "news",
        "text": "Wayne Rooney backs former teammate and reflects on the pressure of management after a difficult spell in the dugout.",
        "source": "article:football_daily"
    },
    {
        "type": "news",
        "text": "Pundits reignite debate over whether goalkeepers should keep playing out from the back after another high-profile mistake.",
        "source": "article:match_analysis"
    },
    {
        "type": "news",
        "text": "Discussion grows around the FA Cup's place in the modern football calendar, with renewed criticism of reduced free-to-air access.",
        "source": "article:sports_opinion"
    },
    {
        "type": "news",
        "text": "Roy Keane's sharp studio exchanges and deadpan humour continue to dominate social clips and fan reaction online.",
        "source": "article:media_watch"
    },
]

# Interleave them to simulate a live mixed stream
live_stream = [
    comment_stream[0],
    comment_stream[1],
    news_stream[0],
    comment_stream[2],
    comment_stream[3],
    news_stream[2],
    comment_stream[4],
    news_stream[1],
    comment_stream[5],
    comment_stream[6],
    news_stream[3],
    comment_stream[7],
    comment_stream[8],
    comment_stream[9],
]


# ------------------------------------------------------------------
# 2. Embedding helper
# ------------------------------------------------------------------

def embed_texts(texts, model="text-embedding-3-large"):
    response = client.embeddings.create(
        model=model,
        input=texts
    )
    vectors = np.array([x.embedding for x in response.data], dtype=np.float32)
    return normalize(vectors)


# ------------------------------------------------------------------
# 3. Cluster naming
# We use both comments and news as evidence when naming a moment.
# ------------------------------------------------------------------

def name_moment(items):
    simplified = [
        {
            "type": item["type"],
            "text": item["text"],
            "source": item["source"]
        }
        for item in items[:8]
    ]

    prompt = f"""
You are analysing a live football discussion across fan comments and news coverage.

Your task is to convert this mixed evidence cluster into one ranked "fan moment".

Return ONLY valid JSON in this exact shape:
{{
  "title": "short sharp fan-moment headline or question",
  "summary": "1-2 sentences describing what fans are reacting to",
  "why_it_mattered": "1 sentence explaining why this became a moment",
  "tone": "humour|banter|praise|criticism|debate|meta|nostalgia|controversy",
  "entities": ["entity1", "entity2", "entity3"]
}}

Rules:
- Focus on the underlying point of attention
- Use the news only as context, not as the main voice
- The moment should explain why many comments exist
- Keep it concise
- No markdown
- No extra text

Cluster evidence:
{json.dumps(simplified, ensure_ascii=False, indent=2)}
""".strip()

    response = client.responses.create(
        model="gpt-5.4",
        input=prompt
    )

    try:
        return json.loads(response.output_text)
    except Exception:
        return {
            "title": "Live fan discussion moment",
            "summary": "Fans and coverage are converging on a recurring talking point.",
            "why_it_mattered": "This moment is attracting repeated attention across comments and context.",
            "tone": "debate",
            "entities": []
        }


# ------------------------------------------------------------------
# 4. Live cluster store
# Each cluster can contain both comments and news items.
# ------------------------------------------------------------------

class LiveMomentStore:
    def __init__(self, similarity_threshold=0.78):
        self.similarity_threshold = similarity_threshold
        self.clusters = []

    def add_item(self, item, vector):
        if not self.clusters:
            self.clusters.append({
                "items": [item],
                "vectors": [vector],
                "centroid": vector.copy()
            })
            return 0, 1.0

        centroids = np.vstack([c["centroid"] for c in self.clusters])
        sims = cosine_similarity([vector], centroids)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= self.similarity_threshold:
            cluster = self.clusters[best_idx]
            cluster["items"].append(item)
            cluster["vectors"].append(vector)
            cluster["centroid"] = normalize(
                np.mean(np.vstack(cluster["vectors"]), axis=0, keepdims=True)
            )[0]
            return best_idx, best_sim

        self.clusters.append({
            "items": [item],
            "vectors": [vector],
            "centroid": vector.copy()
        })
        return len(self.clusters) - 1, best_sim

    def build_ranked_moments(self):
        moments = []

        for idx, cluster in enumerate(self.clusters):
            items = cluster["items"]
            vectors = np.vstack(cluster["vectors"])
            centroid = cluster["centroid"]

            sims = cosine_similarity(vectors, [centroid]).flatten()
            confidence = float(np.mean(sims))

            comment_items = [x for x in items if x["type"] == "comment"]
            news_items = [x for x in items if x["type"] == "news"]

            # Ignore single orphan items for cleaner output
            if len(items) < 2:
                continue

            summary = name_moment(items)

            # Representative evidence: closest items to centroid
            ranked_pairs = sorted(
                zip(items, sims),
                key=lambda x: x[1],
                reverse=True
            )

            evidence_comments = [x[0]["text"] for x in ranked_pairs if x[0]["type"] == "comment"][:4]
            evidence_news = [x[0]["text"] for x in ranked_pairs if x[0]["type"] == "news"][:2]

            fan_engagement = len(comment_items)
            news_support = len(news_items)

            # Simple score:
            # comments matter most, news gives extra weight, coherence boosts confidence
            engagement = float(fan_engagement + (news_support * 1.5))
            interest = float((fan_engagement * 2.0) + (news_support * 3.0) + (confidence * 5.0))

            moments.append({
                "cluster_id": idx,
                "title": summary["title"],
                "summary": summary["summary"],
                "why_it_mattered": summary["why_it_mattered"],
                "tone": summary["tone"],
                "entities": summary["entities"],
                "engagement": round(engagement, 2),
                "interest": round(interest, 2),
                "confidence": round(confidence, 2),
                "fan_comments": fan_engagement,
                "news_items": news_support,
                "evidence_comments": evidence_comments,
                "evidence_news": evidence_news,
            })

        moments.sort(
            key=lambda x: (x["engagement"] * 0.6) + (x["interest"] * 0.3) + (x["confidence"] * 10 * 0.1),
            reverse=True
        )
        return moments


# ------------------------------------------------------------------
# 5. Run the live simulation
# ------------------------------------------------------------------

def main():
    store = LiveMomentStore(similarity_threshold=0.78)

    for i, item in enumerate(live_stream, start=1):
        vec = embed_texts([item["text"]])[0]
        cluster_id, sim = store.add_item(item, vec)

        print(f"\n[{i}] NEW {item['type'].upper()} -> cluster {cluster_id} (sim={sim:.2f})")
        print(item["text"])

        # Every few items, refresh live ranked moments
        if i % 4 == 0 or i == len(live_stream):
            print("\n" + "=" * 90)
            print("LIVE RANKED FAN MOMENTS")
            print("=" * 90)

            moments = store.build_ranked_moments()
            for rank, moment in enumerate(moments, start=1):
                print(f"\n#{rank} {moment['title']} [{moment['tone']}]")
                print(moment["summary"])
                print(moment["why_it_mattered"])
                print(
                    f"Engagement: {moment['engagement']}    "
                    f"Interest: {moment['interest']}    "
                    f"Confidence: {moment['confidence']}"
                )
                print(
                    f"Fan comments: {moment['fan_comments']}    "
                    f"News items: {moment['news_items']}"
                )
                print("Entities:", ", ".join(moment["entities"]) if moment["entities"] else "None")

                if moment["evidence_comments"]:
                    print("Comment evidence:")
                    for c in moment["evidence_comments"]:
                        print(" -", c)

                if moment["evidence_news"]:
                    print("News evidence:")
                    for n in moment["evidence_news"]:
                        print(" -", n)

        # Optional: uncomment to make it feel live
        # time.sleep(1)


if __name__ == "__main__":
    main()
