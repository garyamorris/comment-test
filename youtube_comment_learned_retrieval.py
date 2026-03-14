# youtube_comment_learned_retrieval.py

from openai import OpenAI
import math

client = OpenAI()

# Simulated live chat comments
comments = [
    "Referee is a joke, that was never a penalty",
    "What a goal from Saka, incredible finish",
    "VAR checking again, this game is ridiculous",
    "Ref has completely lost control of this match",
    "Great pressing from Arsenal tonight",
    "How is that a yellow card??",
    "This referee is ruining the game",
    "Beautiful passing move there",
    "VAR overturning decisions again",
]

query = "Why are fans angry about the referee?"

# --- cosine similarity helper ---
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot / (norm_a * norm_b)

# --- STEP 1: embed comments and query ---
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=comments + [query]
)

vectors = [d.embedding for d in response.data]

comment_vectors = vectors[:-1]
query_vector = vectors[-1]

# --- STEP 2: basic embedding retrieval ---
scores = []

for comment, vec in zip(comments, comment_vectors):
    score = cosine_similarity(query_vector, vec)
    scores.append((comment, score))

scores.sort(key=lambda x: x[1], reverse=True)

top_candidates = [c[0] for c in scores[:5]]

print("\nTop candidates from embeddings:\n")

for c in top_candidates:
    print("-", c)

# --- STEP 3: learned reranking with LLM ---
ranking_prompt = f"""
A user asked: "{query}"

These are live fan comments retrieved from embeddings:

{top_candidates}

Select only the comments that explain WHY fans are angry at the referee.
Return the best explanations.
"""

reranked = client.responses.create(
    model="gpt-5-mini",
    input=ranking_prompt
)

print("\nLLM Reranked explanation:\n")
print(reranked.output_text)
