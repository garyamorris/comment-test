# youtube_live_narrative_workflow.py
# pip install openai numpy scikit-learn

import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# This demo deliberately goes beyond plain RAG:
# 1. retrieve only the most relevant narrative hypotheses
# 2. build a compact reasoning packet with dominant and competing stories
# 3. generate multiple candidate outputs
# 4. critique the candidates for groundedness, causal clarity, and receipt power
# 5. select the best one

client = OpenAI(timeout=5.0, max_retries=0) if OpenAI and os.getenv("OPENAI_API_KEY") else None

full_match_package = {
    "match": {
        "fixture": "Riverside vs Northbridge",
        "competition": "Demo Cup",
        "minute": 80,
        "score": "1-0",
    },
    "events": [
        {
            "ts": "06:00",
            "text": "Santos is sent off and Northbridge go down to 10 men.",
        },
        {
            "ts": "21:00",
            "text": "Costa makes another close-range save.",
        },
        {
            "ts": "34:00",
            "text": "Riverside have now had 71 percent possession and keep pinning Northbridge back.",
        },
        {
            "ts": "67:00",
            "text": "Riverside send on a second striker and go even more aggressive.",
        },
        {
            "ts": "80:00",
            "text": "Patel scores and Riverside lead 1-0.",
        },
    ],
    "attention_history": [
        "07:10 The dismissal instantly becomes the match story with 78% share.",
        "22:00 Costa is turning it into a survival story with 66% share.",
        "35:00 Pressure-versus-resistance becomes the live debate with 61% share.",
        "81:00 The goal gets read back through earlier predictions with 74% share.",
    ],
    "poll_history": [
        "08:00 72% say going down to 10 men will define the match.",
        "53:00 58% say Northbridge can still hold out with 10 men.",
    ],
}

narrative_hypotheses = [
    {
        "hypothesis_id": "red_card_decides_match",
        "title": "The dismissal becomes the hinge point",
        "claim": "Playing with 10 men becomes the main causal frame for the result.",
        "belief": 0.82,
        "status": "resolved_supported",
        "question": "Will the red card become the reason people explain the match outcome?",
        "top_support": [
            {
                "summary": "Will going down to 10 men define the match?",
                "delta": 0.35,
            },
            {
                "summary": "Patel scores in the 80th minute and Riverside finally lead 1-0.",
                "delta": 0.33,
            },
        ],
        "top_challenges": [
            {
                "summary": "Costa makes another close-range save and keeps Northbridge level.",
                "delta": 0.11,
            }
        ],
        "resolution": {
            "text": "The goal lets everyone explain the match through the sixth-minute dismissal.",
        },
        "receipt_line": "72% of you said going down to 10 men would define the match. Looks like you were right.",
    },
    {
        "hypothesis_id": "northbridge_holdout",
        "title": "Northbridge can still survive this",
        "claim": "Keeper heroics and a deep block can turn this into a hold-out story despite the dismissal.",
        "belief": 0.21,
        "status": "resolved_failed",
        "question": "Can Northbridge keep the underdog survival story alive?",
        "top_support": [
            {
                "summary": "Can Northbridge still hold out with 10 men?",
                "delta": 0.27,
            },
            {
                "summary": "Costa makes another close-range save and keeps Northbridge level.",
                "delta": 0.12,
            },
        ],
        "top_challenges": [
            {
                "summary": "Patel scores in the 80th minute and Riverside finally lead 1-0.",
                "delta": 0.41,
            }
        ],
        "resolution": {
            "text": "The hold-out story collapses when the late goal finally arrives.",
        },
        "receipt_line": "58% of you said Northbridge could still hold out with 10 men. That one held for a while, but it flipped late.",
    },
    {
        "hypothesis_id": "pressure_turns_into_payoff",
        "title": "Pressure is building toward a late payoff",
        "claim": "Riverside pressure becomes its own story and eventually cashes out in a late goal.",
        "belief": 0.79,
        "status": "resolved_supported",
        "question": "Does the match start reading like pressure-versus-resistance rather than just red-card fallout?",
        "top_support": [
            {
                "summary": "Riverside have now had 71 percent possession and keep pinning Northbridge back.",
                "delta": 0.16,
            },
            {
                "summary": "Patel scores in the 80th minute and Riverside finally lead 1-0.",
                "delta": 0.34,
            },
        ],
        "top_challenges": [
            {
                "summary": "Costa makes another close-range save and keeps Northbridge level.",
                "delta": 0.11,
            }
        ],
        "resolution": {
            "text": "The late winner makes the sustained pressure feel like a narrative payoff rather than random variance.",
        },
        "receipt_line": None,
    },
]

workflow_tasks = [
    {
        "task_id": "host_react",
        "query": "What should the host say right after Patel scores in the 80th minute?",
        "goal": "live_reaction",
    },
    {
        "task_id": "receipt_alert",
        "query": "Write a receipt-based alert after the goal using an earlier audience prediction.",
        "goal": "receipt",
    },
    {
        "task_id": "post_match_recap",
        "query": "Summarise the match narrative in two sentences with cause and payoff.",
        "goal": "recap",
    },
]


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


def build_hypothesis_document(hypothesis):
    supports = " ".join(item["summary"] for item in hypothesis["top_support"])
    challenges = " ".join(item["summary"] for item in hypothesis["top_challenges"])
    return (
        f"{hypothesis['title']}. "
        f"Claim: {hypothesis['claim']} "
        f"Question: {hypothesis['question']} "
        f"Status: {hypothesis['status']} "
        f"Belief: {hypothesis['belief']} "
        f"Support: {supports} "
        f"Challenges: {challenges} "
        f"Resolution: {hypothesis['resolution']['text']} "
        f"Receipt: {hypothesis['receipt_line'] or 'none'}"
    )


def embed_texts(texts):
    if client:
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
            )
            vectors = np.array([row.embedding for row in response.data], dtype=np.float32)
            return normalize(vectors), "openai:text-embedding-3-small"
        except Exception:
            pass

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    return normalize(vectors), "local:tfidf"


def rerank_score(task, hypothesis, base_score):
    score = float(base_score)
    lower_query = task["query"].lower()

    score += hypothesis["belief"] * 0.12

    if task["goal"] == "receipt" and hypothesis["receipt_line"]:
        score += 0.18

    if task["goal"] == "live_reaction" and "goal" in build_hypothesis_document(hypothesis).lower():
        score += 0.08

    if task["goal"] == "recap" and hypothesis["status"] == "resolved_supported":
        score += 0.06

    if "10 men" in lower_query and "10 men" in build_hypothesis_document(hypothesis).lower():
        score += 0.05

    return round(score, 4)


def retrieve_hypotheses(task, top_k=3):
    docs = [build_hypothesis_document(h) for h in narrative_hypotheses]
    vectors, backend_name = embed_texts(docs + [task["query"]])
    doc_vectors = vectors[:-1]
    query_vector = vectors[-1]
    scores = cosine_similarity([query_vector], doc_vectors)[0]

    ranked = []
    for idx, hypothesis in enumerate(narrative_hypotheses):
        ranked.append(
            {
                "hypothesis": hypothesis,
                "score": rerank_score(task, hypothesis, scores[idx]),
            }
        )

    ranked.sort(key=lambda row: row["score"], reverse=True)
    return ranked[:top_k], backend_name


def build_reasoning_packet(task, ranked_rows):
    dominant = ranked_rows[0]["hypothesis"]
    competing = ranked_rows[1]["hypothesis"] if len(ranked_rows) > 1 else None
    receipt = next(
        (row["hypothesis"] for row in ranked_rows if row["hypothesis"]["receipt_line"]),
        None,
    )

    return {
        "task": task["query"],
        "goal": task["goal"],
        "dominant_hypothesis": {
            "id": dominant["hypothesis_id"],
            "title": dominant["title"],
            "claim": dominant["claim"],
            "belief": dominant["belief"],
            "resolution": dominant["resolution"]["text"],
            "support": dominant["top_support"][:2],
        },
        "competing_hypothesis": None
        if not competing
        else {
            "id": competing["hypothesis_id"],
            "title": competing["title"],
            "claim": competing["claim"],
            "belief": competing["belief"],
            "resolution": competing["resolution"]["text"],
            "challenge_point": competing["top_challenges"][:1],
        },
        "receipt_memory": None
        if not receipt
        else {
            "id": receipt["hypothesis_id"],
            "title": receipt["title"],
            "receipt_line": receipt["receipt_line"],
        },
        "current_match_state": full_match_package["match"],
    }


def fallback_candidates(task, packet):
    dominant = packet["dominant_hypothesis"]
    competing = packet["competing_hypothesis"]
    receipt = packet["receipt_memory"]

    if task["goal"] == "live_reaction":
        return [
            {
                "candidate_id": "dominant_story",
                "strategy": "lead_with_dominant_hypothesis",
                "text": (
                    f"{dominant['resolution']} That is the cleanest live explanation because "
                    f"{dominant['title'].lower()} is the strongest frame in the match."
                ),
            },
            {
                "candidate_id": "receipt_story",
                "strategy": "lead_with_receipt",
                "text": (
                    f"{receipt['receipt_line']} The goal has just turned that early prediction into live proof."
                    if receipt
                    else f"{dominant['resolution']} The crowd had been leaning this way for a while."
                ),
            },
            {
                "candidate_id": "balanced_story",
                "strategy": "show_main_story_and_counterstory",
                "text": (
                    f"{dominant['resolution']} The match had also been carrying "
                    f"{competing['title'].lower()}, so the goal feels like both payoff and verdict."
                    if competing
                    else dominant["resolution"]
                ),
            },
        ]

    if task["goal"] == "receipt":
        return [
            {
                "candidate_id": "dominant_story",
                "strategy": "lead_with_dominant_hypothesis",
                "text": dominant["resolution"],
            },
            {
                "candidate_id": "receipt_story",
                "strategy": "lead_with_receipt",
                "text": (
                    f"{receipt['receipt_line']} The late goal turned that prediction into the cleanest explanation of the result."
                    if receipt
                    else f"{dominant['resolution']} The crowd had already been pointing in that direction."
                ),
            },
            {
                "candidate_id": "balanced_story",
                "strategy": "show_main_story_and_counterstory",
                "text": (
                    f"{receipt['receipt_line']} The counter-story was {competing['title'].lower()}, "
                    f"but Patel's goal closed it."
                    if receipt and competing
                    else dominant["resolution"]
                ),
            },
        ]

    return [
        {
            "candidate_id": "dominant_story",
            "strategy": "lead_with_dominant_hypothesis",
            "text": (
                "Riverside kept building pressure and finally cashed it out when Patel scored in the 80th minute. "
                "Because Northbridge had been down to 10 men since the sixth minute, the winner also made the dismissal feel decisive."
            ),
        },
        {
            "candidate_id": "receipt_story",
            "strategy": "lead_with_receipt",
            "text": (
                f"{receipt['receipt_line']} The winning goal then paid that prediction off and turned the match into a clean cause-and-payoff story."
                if receipt
                else dominant["resolution"]
            ),
        },
        {
            "candidate_id": "balanced_story",
            "strategy": "show_main_story_and_counterstory",
            "text": (
                f"The match lived between {dominant['title'].lower()} and {competing['title'].lower()}. "
                f"Patel's late goal settled it in favor of the structural story rather than the survival story."
                if competing
                else dominant["resolution"]
            ),
        },
    ]


def llm_candidates(task, packet):
    prompt = f"""
You are a football narrative reasoning assistant.

Create exactly 3 candidate answers for the task.
Each answer should use a different strategy:
1. dominant story
2. receipt-based story
3. balanced story with the main counter-story acknowledged

Return ONLY valid JSON:
{{
  "candidates": [
    {{
      "candidate_id": "short id",
      "strategy": "strategy name",
      "text": "candidate answer"
    }}
  ]
}}

Task:
{task['query']}

Reasoning packet:
{json.dumps(packet, ensure_ascii=False, indent=2)}
""".strip()

    try:
        response = client.responses.create(
            model="gpt-5-mini",
            input=prompt,
        )
        parsed = parse_json_response(response.output_text)
        if parsed and parsed.get("candidates"):
            return parsed["candidates"]
    except Exception:
        pass

    return None


def generate_candidates(task, packet):
    if client:
        candidates = llm_candidates(task, packet)
        if candidates:
            return candidates

    return fallback_candidates(task, packet)


def heuristic_critique(task, packet, candidates):
    critiqued = []
    dominant_title = packet["dominant_hypothesis"]["title"].lower()
    receipt_line = packet["receipt_memory"]["receipt_line"].lower() if packet["receipt_memory"] else ""

    for candidate in candidates:
        text_lower = candidate["text"].lower()
        groundedness = 1.0 if dominant_title.split()[0] in text_lower else 0.7
        causal_clarity = 1.0 if any(token in text_lower for token in ("because", "so", "pays off", "define", "story")) else 0.7
        receipt_power = 1.0 if receipt_line and receipt_line[:20] in text_lower else 0.3
        balance = 1.0 if any(
            phrase in text_lower
            for phrase in ("counter-story", "but", "both payoff and verdict", "also been carrying")
        ) else 0.6

        if task["goal"] == "receipt":
            total = (
                groundedness * 0.3
                + causal_clarity * 0.25
                + receipt_power * 0.35
                + balance * 0.1
            )
        elif task["goal"] == "recap":
            total = (
                groundedness * 0.3
                + causal_clarity * 0.4
                + balance * 0.25
                + receipt_power * 0.05
            )
        else:
            total = (
                groundedness * 0.35
                + causal_clarity * 0.35
                + receipt_power * 0.05
                + balance * 0.25
            )

        critiqued.append(
            {
                "candidate_id": candidate["candidate_id"],
                "strategy": candidate["strategy"],
                "text": candidate["text"],
                "scores": {
                    "groundedness": round(groundedness, 2),
                    "causal_clarity": round(causal_clarity, 2),
                    "receipt_power": round(receipt_power, 2),
                    "balance": round(balance, 2),
                },
                "total": round(total, 3),
            }
        )

    critiqued.sort(key=lambda row: row["total"], reverse=True)
    return critiqued


def llm_critique(task, packet, candidates):
    prompt = f"""
You are a strict narrative critic.

Score the candidates against:
- groundedness
- causal_clarity
- receipt_power
- balance

Then pick the best candidate for the task.

Return ONLY valid JSON:
{{
  "scores": [
    {{
      "candidate_id": "id",
      "groundedness": 0.0,
      "causal_clarity": 0.0,
      "receipt_power": 0.0,
      "balance": 0.0,
      "total": 0.0
    }}
  ],
  "selected_candidate_id": "id"
}}

Task:
{task['query']}

Reasoning packet:
{json.dumps(packet, ensure_ascii=False, indent=2)}

Candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}
""".strip()

    try:
        response = client.responses.create(
            model="gpt-5-mini",
            input=prompt,
        )
        parsed = parse_json_response(response.output_text)
        if parsed and parsed.get("scores") and parsed.get("selected_candidate_id"):
            scored = []
            scores_by_id = {row["candidate_id"]: row for row in parsed["scores"]}
            for candidate in candidates:
                row = scores_by_id.get(candidate["candidate_id"])
                if not row:
                    continue
                scored.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "strategy": candidate["strategy"],
                        "text": candidate["text"],
                        "scores": {
                            "groundedness": row["groundedness"],
                            "causal_clarity": row["causal_clarity"],
                            "receipt_power": row["receipt_power"],
                            "balance": row["balance"],
                        },
                        "total": row["total"],
                    }
                )
            scored.sort(key=lambda row: row["total"], reverse=True)
            return scored
    except Exception:
        pass

    return None


def critique_candidates(task, packet, candidates):
    if client:
        scored = llm_critique(task, packet, candidates)
        if scored:
            return scored

    return heuristic_critique(task, packet, candidates)


def full_context_size(task):
    full_context = json.dumps(
        {
            "task": task,
            "match_package": full_match_package,
            "narrative_hypotheses": narrative_hypotheses,
        },
        ensure_ascii=False,
    )
    return len(full_context)


def packet_context_size(task, packet):
    compact = json.dumps(
        {
            "task": task,
            "reasoning_packet": packet,
        },
        ensure_ascii=False,
    )
    return len(compact)


def print_run(task, ranked_rows, backend_name, packet, scored_candidates):
    full_size = full_context_size(task)
    packet_size = packet_context_size(task, packet)
    reduction = round(100.0 * (1.0 - (packet_size / full_size)), 1)
    winner = scored_candidates[0]

    print("\n" + "=" * 90)
    print(f"TASK: {task['task_id']} [{backend_name}]")
    print("=" * 90)
    print("Query:", task["query"])
    print(
        f"Context size: full package={full_size} chars    "
        f"reasoning packet={packet_size} chars    reduction={reduction}%"
    )

    print("\nRetrieved hypotheses:")
    for row in ranked_rows:
        hypothesis = row["hypothesis"]
        print(
            f" - {hypothesis['hypothesis_id']} "
            f"(score={row['score']}, belief={hypothesis['belief']}) -> {hypothesis['title']}"
        )

    print("\nReasoning packet:")
    print(json.dumps(packet, indent=2))

    print("\nCandidate critique:")
    for candidate in scored_candidates:
        print(
            f" - {candidate['candidate_id']} [{candidate['strategy']}] "
            f"total={candidate['total']} scores={candidate['scores']}"
        )

    print("\nSelected output:")
    print(winner["text"])


def main():
    for task in workflow_tasks:
        ranked_rows, backend_name = retrieve_hypotheses(task, top_k=3)
        packet = build_reasoning_packet(task, ranked_rows)
        candidates = generate_candidates(task, packet)
        scored_candidates = critique_candidates(task, packet, candidates)
        print_run(task, ranked_rows, backend_name, packet, scored_candidates)


if __name__ == "__main__":
    main()
