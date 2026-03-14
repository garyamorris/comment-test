# youtube_live_attention_tracking.py
# pip install openai numpy scikit-learn

from collections import Counter
import math
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


client = OpenAI() if OpenAI and os.getenv("OPENAI_API_KEY") else None

live_stream = [
    {
        "ts": 20,
        "type": "transcript",
        "source": "commentary",
        "text": "The referee stops play and gives a foul against Lewis in a dangerous area.",
    },
    {
        "ts": 35,
        "type": "event",
        "source": "match_feed",
        "text": "Live feed: foul awarded against Lewis and Riverside get a free kick.",
        "impact": 1.4,
    },
    {
        "ts": 42,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Never a foul on Lewis.",
        "engagement": 28,
    },
    {
        "ts": 55,
        "type": "transcript",
        "source": "commentary",
        "text": "The replay is on screen and the crowd do not like the call at all.",
    },
    {
        "ts": 65,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Ref has lost the plot already.",
        "engagement": 24,
    },
    {
        "ts": 80,
        "type": "poll",
        "source": "engagement_tool",
        "text": "Poll: Was the foul on Lewis a fair call? 81% say no from 186 votes.",
        "engagement": 186,
    },
    {
        "ts": 110,
        "type": "event",
        "source": "match_feed",
        "text": "Live feed: yellow card shown to Mendes after the follow-up challenge.",
        "impact": 1.2,
    },
    {
        "ts": 120,
        "type": "comment",
        "source": "youtube_chat",
        "text": "That yellow was coming after the first foul.",
        "engagement": 16,
    },
    {
        "ts": 155,
        "type": "transcript",
        "source": "commentary",
        "text": "Patel gets in behind and drags a big chance wide of the far post.",
    },
    {
        "ts": 163,
        "type": "event",
        "source": "match_feed",
        "text": "Live feed: big chance recorded for Patel from inside the box.",
        "impact": 1.6,
    },
    {
        "ts": 175,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Patel has to score that chance.",
        "engagement": 19,
    },
    {
        "ts": 190,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Patel looks the most likely to score.",
        "engagement": 17,
    },
    {
        "ts": 205,
        "type": "poll",
        "source": "engagement_tool",
        "text": "Poll: Who scores next? Patel leads on 61% from 244 votes.",
        "engagement": 244,
    },
    {
        "ts": 225,
        "type": "transcript",
        "source": "commentary",
        "text": "Another replay shows Patel finding space at the near post again.",
    },
    {
        "ts": 265,
        "type": "transcript",
        "source": "commentary",
        "text": "Corner coming now and Patel stays high at the far post.",
    },
    {
        "ts": 272,
        "type": "event",
        "source": "match_feed",
        "text": "Live feed: goal for City, Patel scores from the corner.",
        "impact": 2.6,
    },
    {
        "ts": 276,
        "type": "comment",
        "source": "youtube_chat",
        "text": "PATELLLLL from the set piece.",
        "engagement": 33,
    },
    {
        "ts": 288,
        "type": "comment",
        "source": "youtube_chat",
        "text": "What a delivery, that corner routine was class.",
        "engagement": 21,
    },
    {
        "ts": 305,
        "type": "event",
        "source": "match_feed",
        "text": "Live feed: VAR confirms Patel's goal stands.",
        "impact": 1.8,
    },
    {
        "ts": 320,
        "type": "transcript",
        "source": "commentary",
        "text": "The chat has flipped from referee anger to celebrating Patel's goal.",
    },
    {
        "ts": 340,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Now everybody is talking about Patel after spending five minutes on the ref.",
        "engagement": 18,
    },
    {
        "ts": 380,
        "type": "comment",
        "source": "youtube_chat",
        "text": "Fair play, Patel kept getting into the right spots.",
        "engagement": 14,
    },
    {
        "ts": 410,
        "type": "poll",
        "source": "engagement_tool",
        "text": "Poll result: Patel led the next-scorer vote with 61% and then scored.",
        "engagement": 310,
    },
    {
        "ts": 425,
        "type": "transcript",
        "source": "commentary",
        "text": "The on-screen graphic shows the poll call and the replay of Patel's finish.",
    },
]

snapshot_times = [120, 240, 360, 480]

SOURCE_WEIGHTS = {
    "comment": 1.0,
    "transcript": 0.75,
    "event": 2.1,
    "poll": 2.6,
}

STOPWORDS = {
    "after",
    "against",
    "all",
    "already",
    "again",
    "and",
    "another",
    "area",
    "call",
    "chat",
    "coming",
    "crowd",
    "city",
    "dangerous",
    "far",
    "for",
    "feed",
    "first",
    "follow",
    "followup",
    "from",
    "free",
    "gets",
    "gives",
    "graphic",
    "has",
    "inside",
    "just",
    "late",
    "leads",
    "like",
    "live",
    "looks",
    "match",
    "minutes",
    "most",
    "next",
    "now",
    "onscreen",
    "play",
    "poll",
    "post",
    "replay",
    "result",
    "right",
    "say",
    "score",
    "scored",
    "scorer",
    "screen",
    "shows",
    "spending",
    "spots",
    "stands",
    "stays",
    "stops",
    "that",
    "the",
    "then",
    "they",
    "this",
    "talking",
    "votes",
    "was",
    "wide",
    "with",
}

CELEBRATION_WORDS = {
    "class",
    "celebrating",
    "fair play",
    "goal",
    "scored",
    "patelllll",
}

FRUSTRATION_WORDS = {
    "angry",
    "foul",
    "lost the plot",
    "never",
    "yellow",
}


def format_ts(seconds):
    minutes = seconds // 60
    remainder = seconds % 60
    return f"{minutes:02d}:{remainder:02d}"


def embed_texts(texts):
    if client:
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
            )
            vectors = np.array([row.embedding for row in response.data], dtype=np.float32)
            return normalize(vectors), "openai:text-embedding-3-small", 0.72
        except Exception:
            pass

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    return normalize(vectors), "local:tfidf", 0.18


def build_embedding_text(item):
    lower = item["text"].lower()
    hints = []

    if any(token in lower for token in ("lewis", "foul", "ref", "yellow", "mendes", "call")):
        hints.append("officiating referee foul on lewis")

    if any(
        token in lower
        for token in ("patel", "chance", "goal", "corner", "set piece", "next-scorer", "finish")
    ):
        hints.append("patel scoring threat goal from set piece")

    if item["type"] == "poll":
        hints.append("audience poll engagement signal")

    if not hints:
        return item["text"]

    return f"{item['text']}\n\nAttention hint: {' '.join(hints)}"


def tokenise(text):
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return [
        token
        for token in cleaned.split()
        if len(token) >= 3 and token not in STOPWORDS and not token.isdigit()
    ]


def build_topic_label(items):
    counts = Counter()
    for item in items:
        counts.update(tokenise(item["text"]))

    keywords = [word for word, _ in counts.most_common(3)]
    if not keywords:
        return "general live attention"

    return " / ".join(keywords)


def classify_mood(items):
    merged = " ".join(item["text"].lower() for item in items)

    celebration_hits = sum(merged.count(word) for word in CELEBRATION_WORDS)
    frustration_hits = sum(merged.count(word) for word in FRUSTRATION_WORDS)

    if celebration_hits >= frustration_hits + 1:
        return "celebration"
    if frustration_hits >= celebration_hits + 1:
        return "frustration"
    return "debate"


def item_attention_weight(item, now_s, window_s):
    age = max(now_s - item["ts"], 0)
    recency = 0.45 + (0.55 * max(0.0, 1.0 - (age / window_s)))
    base = SOURCE_WEIGHTS[item["type"]]
    impact = item.get("impact", 1.0)
    engagement = 1.0 + min(item.get("engagement", 0) / 180.0, 2.5)
    return base * impact * engagement * recency


def describe_source_mix(items):
    counts = Counter(item["type"] for item in items)
    parts = []

    for source_type in ("comment", "transcript", "event", "poll"):
        count = counts.get(source_type, 0)
        if count:
            parts.append(f"{source_type}={count}")

    return ", ".join(parts)


def explain_attention(items):
    counts = Counter(item["type"] for item in items)
    poll_votes = sum(item.get("engagement", 0) for item in items if item["type"] == "poll")

    parts = []
    if counts.get("event"):
        parts.append(f"{counts['event']} event feed updates")
    if counts.get("transcript"):
        parts.append(f"{counts['transcript']} commentary lines")
    if counts.get("comment"):
        parts.append(f"{counts['comment']} live chat reactions")
    if counts.get("poll"):
        parts.append(f"{counts['poll']} poll signals ({poll_votes} votes)")

    return "Built from " + ", ".join(parts) + "."


class AttentionClusterStore:
    def __init__(self, similarity_threshold):
        self.similarity_threshold = similarity_threshold
        self.clusters = []

    def add_item(self, item, vector):
        if not self.clusters:
            self.clusters.append(
                {
                    "items": [item],
                    "vectors": [vector],
                    "centroid": vector.copy(),
                }
            )
            return 0

        centroids = np.vstack([cluster["centroid"] for cluster in self.clusters])
        scores = cosine_similarity([vector], centroids)[0]
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= self.similarity_threshold:
            cluster = self.clusters[best_idx]
            cluster["items"].append(item)
            cluster["vectors"].append(vector)
            cluster["centroid"] = normalize(
                np.mean(np.vstack(cluster["vectors"]), axis=0, keepdims=True)
            )[0]
            return best_idx

        self.clusters.append(
            {
                "items": [item],
                "vectors": [vector],
                "centroid": vector.copy(),
            }
        )
        return len(self.clusters) - 1

    def snapshot(self, now_s, window_s=300, top_n=3):
        rows = []

        for cluster_id, cluster in enumerate(self.clusters):
            items = [
                item
                for item in cluster["items"]
                if (now_s - window_s) <= item["ts"] <= now_s
            ]
            if len(items) < 2:
                continue

            base_score = sum(item_attention_weight(item, now_s, window_s) for item in items)
            if base_score <= 0:
                continue

            unique_types = len({item["type"] for item in items})
            cross_source_bonus = 1.0 + ((unique_types - 1) * 0.15)
            recent_comments = sum(
                1
                for item in items
                if item["type"] == "comment" and (now_s - item["ts"]) <= 90
            )
            burst_bonus = 1.0 + min(recent_comments * 0.05, 0.25)
            score = base_score * cross_source_bonus * burst_bonus

            evidence = sorted(
                items,
                key=lambda item: item_attention_weight(item, now_s, window_s),
                reverse=True,
            )[:3]

            rows.append(
                {
                    "cluster_id": cluster_id,
                    "title": build_topic_label(items),
                    "attention_score": round(score, 2),
                    "mood": classify_mood(items),
                    "source_mix": describe_source_mix(items),
                    "reason": explain_attention(items),
                    "evidence": [item["text"] for item in evidence],
                }
            )

        rows.sort(key=lambda row: row["attention_score"], reverse=True)
        rows = rows[:top_n]

        total_score = sum(row["attention_score"] for row in rows) or 1.0
        for row in rows:
            row["share"] = round((row["attention_score"] / total_score) * 100, 1)

        return rows


def print_snapshot(now_s, rows):
    print("\n" + "=" * 90)
    print(f"ATTENTION SNAPSHOT AT {format_ts(now_s)} (LOOKBACK: LAST 05:00)")
    print("=" * 90)

    if not rows:
        print("No stable attention clusters yet.")
        return

    for rank, row in enumerate(rows, start=1):
        print(f"\n#{rank} {row['title']} [{row['mood']}]")
        print(
            f"Attention score: {row['attention_score']}    "
            f"Share of attention: {row['share']}%"
        )
        print("Sources:", row["source_mix"])
        print(row["reason"])
        print("Evidence:")
        for item in row["evidence"]:
            print(" -", item)


def print_replay(store, checkpoints, window_s=300):
    print("\n" + "=" * 90)
    print("RETROSPECTIVE ATTENTION REPLAY")
    print("=" * 90)

    previous_scores = {}
    spikes = []

    for checkpoint in checkpoints:
        rows = store.snapshot(checkpoint, window_s=window_s, top_n=5)
        if not rows:
            continue

        leader = rows[0]
        print(
            f"{format_ts(checkpoint)} -> {leader['title']} "
            f"({leader['share']}% of attention, mood={leader['mood']})"
        )

        current_scores = {}
        for row in rows:
            current_scores[row["cluster_id"]] = row["attention_score"]
            delta = row["attention_score"] - previous_scores.get(row["cluster_id"], 0.0)
            spikes.append(
                {
                    "delta": round(delta, 2),
                    "ts": checkpoint,
                    "title": row["title"],
                    "evidence": row["evidence"][0],
                }
            )

        previous_scores = current_scores

    ranked_spikes = [
        spike for spike in sorted(spikes, key=lambda row: row["delta"], reverse=True) if spike["delta"] > 0
    ][:3]

    print("\nLargest attention jumps:")
    for spike in ranked_spikes:
        print(
            f" - {format_ts(spike['ts'])}: {spike['title']} "
            f"(+{spike['delta']}) because of '{spike['evidence']}'"
        )


def main():
    texts = [build_embedding_text(item) for item in live_stream]
    vectors, backend_name, similarity_threshold = embed_texts(texts)

    print(f"Embedding backend: {backend_name}")

    store = AttentionClusterStore(similarity_threshold=similarity_threshold)

    for item, vector in zip(live_stream, vectors):
        cluster_id = store.add_item(item, vector)
        print(
            f"[{format_ts(item['ts'])}] {item['type'].upper():<10} -> "
            f"cluster {cluster_id}: {item['text']}"
        )

    for checkpoint in snapshot_times:
        rows = store.snapshot(checkpoint, window_s=300)
        print_snapshot(checkpoint, rows)

    print_replay(store, snapshot_times, window_s=300)


if __name__ == "__main__":
    main()
