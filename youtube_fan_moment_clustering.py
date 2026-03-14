# youtube_fan_moment_clustering.py
# pip install openai numpy scikit-learn

from openai import OpenAI
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import json

client = OpenAI()

comments = [
    "This podcast really needs a sponsor 😅",
    "Wazza is the big man in the room, he's had more pain recently than any of the others with his managerial career but he backs his old teammate to succeed. Good on you Wayne!",
    "Wrighty SPOT ON about the FA Cup - it should all be on terrestrial TV",
    "Ian saying the hungers gone from the horses 😂😂😂 he's a national treasure",
    "If he's well by then. 😆😆😆",
    "Scholsey on a 1 episode ban after the Carrick comment!!",
    "I love Keane and Waynes mentality not taking the softness and having edge.",
    "Gary to Roy: Hang on, why do you think 1-1? Roy: Because I think they'll get 1 goal & the other team will score 🤣",
    "Anthony Gordon is probably playing 'if he's well by then!' haha!",
    "With all quality players Spurs currently have and with few good signings, I honestly think they can finish top 6 next year. Play-offs will be tough though.",
    '“Sabotage” was diabolical from wazza 🤣',
    "Jordan Henderson catching strays 😂😂😂",
    "I don't understand how someone who's responsible for hiring a new manager looked at Tudor's CV and said 'He's the One'.",
    "Roy Keane, absolutely hilarious. 😂😂",
    "That Henderson shout from Keano was hilarious 😂",
    "I agree with Roy about the illness, you're either okay or you're not",
    "ROY, I'm saying nothing about Luke Shaw. I'm just here to enjoy the show 😅",
    "36:36 resputation lol",
    "Why ya thinkin' that Gary ... ? 🤣🤣",
    "Perfectly timed, for the drive home after work",
    "Keano has a real complex about keepers.",
    "Can't wait to be Spurs on FM27 - Patrick Bamford up top with Dwight Gayle getting in behind..",
    "55:10 Hahaha The most Roy reply ever lol",
    "Keane is still bang on as a leader. Always resonates with me personally.",
    "The media have made a concertive effort over the last 15 years to minimize the cup by constantly telling us the cup is worthless",
    "I grew up watching the FA cup and found it really enjoyable.",
    "Absolutely love Wazza and Keano",
    "Whys no one asking Roy about the saipan film 😅",
    "Roy Keane is such a legend man! Makes me laugh all the time! 🤣👏",
    "Easy to say putting kinsky in was wrong in hindsight. Vicarios recent performances have been poor",
    "Great start to my morning",
    "Anthony Gordon doesn't have a history of not turning up 🤨",
    "Keane has mastered whataboutery",
    "Wow an actual episode of The Overlap...for once.",
    "Wrightys take on horses is hilarious 😂",
    "Roy, absolutely class quick come backs 👏😄",
    "Morning guys! Lets have it",
    "Roy Keane on 🔥",
    "I love the bromance between Roy and Wright 😂",
    "Spurs are going down quicker than Bonnie Blue",
    "Bright and early this morning!",
    "The legends are back",
    "Roy and Ian duo 😂😂😂😂",
    "That time of the week again 🎉",
    "Morning all! ❤️ Let's go!",
    "Wrighty's jacket zipper's gone bad, right?",
    "that zip on wrighty's jacket would drive me mad 😆",
    "Good morning all",
    "Roy and Rooney spot on",
    "Henderson the karaoke king lol",
    "7am one, love it",
    "Wazza's views on the keeper incident is so refreshing saying he would've taken him off for less",
    "Romney's face here has amazing meme potential lmao",
    "As an Aussie I'm afraid I just cannot understand Wayne Rooney. The subtitles help...but not much 🙄😆",
    "Gary was alluding for a reason roy came up with a one a piece prediction.",
    "Roy was on one today not in the mood lol",
    "Keano hates gk passing from back 😭",
    "What an episode 😂😂😂",
    "I need subtitles for Rooney lol",
    "YES! ROONEY!!! 🔥",
    "If someone's there because they good around the place, take them, but don't sacrifice someone else's place for it"
]


def get_embeddings(texts, model="text-embedding-3-large"):
    response = client.embeddings.create(
        model=model,
        input=texts
    )
    return np.array([item.embedding for item in response.data], dtype=np.float32)


def cluster_comments(vectors, distance_threshold=0.42):
    """
    Agglomerative clustering with cosine distance.
    Lower threshold => more/smaller clusters
    Higher threshold => fewer/bigger clusters
    """
    vectors = normalize(vectors)

    clusterer = AgglomerativeClustering(
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
        n_clusters=None
    )

    labels = clusterer.fit_predict(vectors)
    return labels, vectors


def build_clusters(comments, vectors, labels):
    clusters = {}

    for idx, (comment, label) in enumerate(zip(comments, labels)):
        clusters.setdefault(int(label), {"comments": [], "indices": []})
        clusters[int(label)]["comments"].append(comment)
        clusters[int(label)]["indices"].append(idx)

    # centroid / coherence
    for label, data in clusters.items():
        cluster_vectors = vectors[data["indices"]]
        centroid = cluster_vectors.mean(axis=0, keepdims=True)
        sims = cosine_similarity(cluster_vectors, centroid).flatten()

        data["size"] = len(data["comments"])
        data["centroid"] = centroid
        data["avg_similarity"] = float(np.mean(sims))
        data["confidence"] = float(np.clip(np.mean(sims), 0, 1))
        data["interest"] = float(np.mean(sims) * len(data["comments"]) * 10)
        data["engagement"] = float(len(data["comments"]))

    return clusters


def name_cluster_with_llm(cluster_comments):
    prompt = f"""
You are analysing football fan comments from one video/podcast discussion.

Your task is to convert a cluster of similar comments into a structured "fan moment".

Return ONLY valid JSON with this exact shape:
{{
  "title": "short sharp question or headline",
  "summary": "1-2 sentence plain-English summary of what fans are reacting to",
  "why_it_mattered": "1 sentence explaining why this drew attention",
  "tone": "one or two words like praise, banter, scepticism, criticism, humour, debate, nostalgia",
  "entities": ["entity1", "entity2", "entity3"]
}}

Rules:
- Focus on the underlying moment, not the comments individually
- Make the title sound like a ranked fan moment card
- Keep entities short
- No markdown
- No extra text

Comments:
{json.dumps(cluster_comments, ensure_ascii=False, indent=2)}
""".strip()

    response = client.responses.create(
        model="gpt-5.4",
        input=prompt
    )

    text = response.output_text.strip()

    try:
        return json.loads(text)
    except Exception:
        return {
            "title": "Fan discussion moment",
            "summary": "Fans repeatedly reacted to a similar talking point in this part of the discussion.",
            "why_it_mattered": "This cluster reflects a recurring point of fan attention.",
            "tone": "discussion",
            "entities": []
        }


def representative_comments(cluster_comments, cluster_vectors, centroid, top_n=4):
    sims = cosine_similarity(cluster_vectors, centroid).flatten()
    ranked = sorted(zip(cluster_comments, sims), key=lambda x: x[1], reverse=True)
    return [x[0] for x in ranked[:top_n]]


def main():
    print("Creating embeddings...")
    vectors = get_embeddings(comments)

    print("Clustering comments...")
    labels, norm_vectors = cluster_comments(vectors, distance_threshold=0.42)

    clusters = build_clusters(comments, norm_vectors, labels)

    fan_moments = []

    print("Naming clusters as fan moments...")
    for cluster_id, data in clusters.items():
        # ignore tiny clusters unless you want everything
        if data["size"] < 2:
            continue

        cluster_vectors = norm_vectors[data["indices"]]
        top_comments = representative_comments(
            data["comments"],
            cluster_vectors,
            data["centroid"],
            top_n=5
        )

        llm_summary = name_cluster_with_llm(top_comments)

        moment = {
            "cluster_id": cluster_id,
            "title": llm_summary["title"],
            "summary": llm_summary["summary"],
            "why_it_mattered": llm_summary["why_it_mattered"],
            "tone": llm_summary["tone"],
            "entities": llm_summary["entities"],
            "engagement": round(data["engagement"], 2),
            "interest": round(data["interest"], 2),
            "confidence": round(data["confidence"], 2),
            "size": data["size"],
            "evidence_comments": top_comments
        }
        fan_moments.append(moment)

    # rank by size + coherence
    fan_moments.sort(
        key=lambda x: (x["engagement"] * 0.7) + (x["confidence"] * 10 * 0.3),
        reverse=True
    )

    print("\n" + "=" * 90)
    print("RANKED FAN MOMENTS")
    print("=" * 90)

    for i, moment in enumerate(fan_moments, start=1):
        print(f"\n#{i}  {moment['title']}  [{moment['tone']}]")
        print(moment["summary"])
        print(moment["why_it_mattered"])
        print(
            f"Engagement: {moment['engagement']}    "
            f"Interest: {moment['interest']}    "
            f"Confidence: {moment['confidence']}"
        )
        print("Entities:", ", ".join(moment["entities"]) if moment["entities"] else "None")
        print("Evidence:")
        for c in moment["evidence_comments"]:
            print(f" - {c}")

    print("\n" + "=" * 90)
    print("CLUSTER DRILL-DOWN")
    print("=" * 90)

    for i, moment in enumerate(fan_moments, start=1):
        print(f"\nCluster #{i}: {moment['title']}")
        print(f"Size: {moment['size']}")
        print(f"Tone: {moment['tone']}")
        print(f"Summary: {moment['summary']}")
        print("Comments:")
        for c in moment["evidence_comments"]:
            print(f" - {c}")


if __name__ == "__main__":
    main()
