# youtube_live_moment_learned_retrieval.py

from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import json
import numpy as np

client = OpenAI()

# Seed moments use the same Roy/Rooney/Wrighty live-chat setting as
# youtube_live_moment_tracking.py.
seed_moments = [
    {
        "moment_id": "roy_banter",
        "title": "Roy's blunt jokes",
        "comments": [
            "Roy Keane, absolutely hilarious.",
            "Roy, absolutely class quick come backs",
        ],
    },
    {
        "moment_id": "rooney_reactions",
        "title": "Trying to understand Rooney",
        "comments": [
            "I need subtitles for Rooney lol",
            "As an Aussie I'm afraid I just cannot understand Wayne Rooney.",
        ],
    },
    {
        "moment_id": "show_meta",
        "title": "Podcast meta chat",
        "comments": [
            "This podcast really needs a sponsor",
            "Perfectly timed, for the drive home after work",
        ],
    },
    {
        "moment_id": "roy_takes",
        "title": "Roy's football opinions",
        "comments": [
            "Keano hates gk passing from back",
            "Wazza's views on the keeper incident is so refreshing saying he would've taken him off for less",
        ],
    },
]

incoming_comments = [
    "55:10 Hahaha The most Roy reply ever lol",
    "that zip on wrighty's jacket would drive me mad",
    "Wrighty SPOT ON about the FA Cup - it should all be on terrestrial TV",
    "Gary to Roy: Hang on, why do you think 1-1? Roy: Because I think they'll get 1 goal & the other team will score",
    "I agree with Roy about the illness, you're either okay or you're not",
]


def embed_texts(texts, model="text-embedding-3-small"):
    response = client.embeddings.create(model=model, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
    return normalize(vectors)


def parse_json_response(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def build_new_title(comment, max_words=6):
    words = comment.replace('"', "").split()
    preview = " ".join(words[:max_words])
    if len(words) > max_words:
        preview += "..."
    return preview or "New live moment"


class LearnedMomentRouter:
    def __init__(self, moments, shortlist_size=3, match_threshold=0.7):
        self.shortlist_size = shortlist_size
        self.match_threshold = match_threshold
        self.moments = []
        self._load_seed_moments(moments)

    def _load_seed_moments(self, moments):
        all_comments = []
        counts = []

        for moment in moments:
            comments = list(moment["comments"])
            counts.append(len(comments))
            all_comments.extend(comments)

        all_vectors = embed_texts(all_comments)
        start = 0

        for moment, count in zip(moments, counts):
            vectors = [vector for vector in all_vectors[start : start + count]]
            centroid = normalize(np.mean(np.vstack(vectors), axis=0, keepdims=True))[0]
            self.moments.append(
                {
                    "moment_id": moment["moment_id"],
                    "title": moment["title"],
                    "comments": list(moment["comments"]),
                    "vectors": vectors,
                    "centroid": centroid,
                }
            )
            start += count

    def shortlist(self, vector):
        centroids = np.vstack([moment["centroid"] for moment in self.moments])
        scores = cosine_similarity([vector], centroids)[0]
        ranked_indices = np.argsort(scores)[::-1][: self.shortlist_size]

        candidates = []
        for idx in ranked_indices:
            moment = self.moments[int(idx)]
            candidates.append(
                {
                    "moment_id": moment["moment_id"],
                    "title": moment["title"],
                    "embedding_score": round(float(scores[idx]), 3),
                    "comments": moment["comments"][:3],
                }
            )

        return candidates

    def rerank(self, comment, candidates):
        prompt = f"""
You are routing one live football fan comment into the right fan moment.

Embeddings found these candidate moments, but they can be misleading because
different moments may mention the same people. Your job is to make the final
retrieval decision.

Return ONLY valid JSON:
{{
  "selected_moment_id": "moment id or NEW_MOMENT",
  "match_score": 0.0,
  "reason": "one short sentence"
}}

Rules:
- Pick the best candidate only if the comment is really about that same moment.
- Use NEW_MOMENT if the comment is only loosely related or starts a fresh topic.
- Prefer exact meaning over name overlap.

New comment:
{comment}

Candidate moments:
{json.dumps(candidates, indent=2)}
""".strip()

        response = client.responses.create(
            model="gpt-5-mini",
            input=prompt,
        )

        parsed = parse_json_response(response.output_text)
        if parsed:
            return parsed

        best_candidate = candidates[0]
        fallback_id = best_candidate["moment_id"]
        fallback_score = best_candidate["embedding_score"]
        if fallback_score < self.match_threshold:
            fallback_id = "NEW_MOMENT"

        return {
            "selected_moment_id": fallback_id,
            "match_score": fallback_score,
            "reason": "Fallback to embedding score because the reranker did not return JSON.",
        }

    def add_to_existing_moment(self, moment_id, comment, vector):
        for moment in self.moments:
            if moment["moment_id"] == moment_id:
                moment["comments"].append(comment)
                moment["vectors"].append(vector)
                moment["centroid"] = normalize(
                    np.mean(np.vstack(moment["vectors"]), axis=0, keepdims=True)
                )[0]
                return moment

        return None

    def create_new_moment(self, comment, vector):
        moment_id = f"new_moment_{len(self.moments) + 1}"
        moment = {
            "moment_id": moment_id,
            "title": build_new_title(comment),
            "comments": [comment],
            "vectors": [vector],
            "centroid": vector.copy(),
        }
        self.moments.append(moment)
        return moment

    def route_comment(self, comment):
        vector = embed_texts([comment])[0]
        candidates = self.shortlist(vector)
        decision = self.rerank(comment, candidates)

        chosen_id = decision.get("selected_moment_id", "NEW_MOMENT")
        match_score = float(decision.get("match_score", 0.0))

        if chosen_id != "NEW_MOMENT" and match_score >= self.match_threshold:
            routed = self.add_to_existing_moment(chosen_id, comment, vector)
            action = "matched existing moment"
        else:
            routed = self.create_new_moment(comment, vector)
            action = "created new moment"

        return {
            "comment": comment,
            "candidates": candidates,
            "decision": decision,
            "action": action,
            "routed_moment_id": routed["moment_id"],
            "routed_title": routed["title"],
        }


def print_final_moments(moments):
    print("\n" + "=" * 80)
    print("FINAL FAN MOMENTS")
    print("=" * 80)

    for moment in moments:
        print(f"\n{moment['moment_id']} -> {moment['title']}")
        for comment in moment["comments"][:5]:
            print(" -", comment)


def main():
    router = LearnedMomentRouter(seed_moments, shortlist_size=2, match_threshold=0.72)

    for comment in incoming_comments:
        result = router.route_comment(comment)

        print("\n" + "-" * 80)
        print("NEW COMMENT:", result["comment"])
        print("Embedding shortlist:")
        for candidate in result["candidates"]:
            print(
                f" - {candidate['moment_id']}: "
                f"{candidate['title']} "
                f"(score={candidate['embedding_score']})"
            )

        print("Learned decision:", json.dumps(result["decision"], indent=2))
        print("Final route:", result["action"], "->", result["routed_moment_id"])

    print_final_moments(router.moments)


if __name__ == "__main__":
    main()
