# youtube_live_attention_workflow.py
# pip install openai numpy scikit-learn

import json
import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


client = OpenAI() if OpenAI and os.getenv("OPENAI_API_KEY") else None

attention_snapshots = [
    {
        "label": "Early officiating spike",
        "as_of": "02:00",
        "window": "last 5 minutes",
        "active_poll": {
            "question": "Was the foul on Lewis a fair call?",
            "result": "81% say no",
            "votes": 186,
        },
        "top_topics": [
            {
                "title": "Referee foul on Lewis",
                "attention_score": 23.72,
                "share": 100.0,
                "mood": "frustration",
                "summary": (
                    "Chat, commentary, the match feed, and the poll are all locked on the "
                    "opening foul and the yellow-card sequence that followed."
                ),
                "source_mix": "comment=3, transcript=2, event=2, poll=1",
                "evidence": [
                    "Poll: Was the foul on Lewis a fair call? 81% say no from 186 votes.",
                    "Live feed: foul awarded against Lewis and Riverside get a free kick.",
                    "Ref has lost the plot already.",
                ],
            }
        ],
        "recent_spikes": [
            {
                "time": "01:20",
                "title": "Lewis foul flashpoint",
                "delta": 23.72,
                "driver": "replay + foul event + 186-vote poll",
            }
        ],
    },
    {
        "label": "Patel takes over",
        "as_of": "06:00",
        "window": "last 5 minutes",
        "active_poll": {
            "question": "Who scores next?",
            "result": "Patel led on 61% from 244 votes and then scored",
            "votes": 244,
        },
        "top_topics": [
            {
                "title": "Patel scoring threat turns into a goal",
                "attention_score": 31.29,
                "share": 75.1,
                "mood": "celebration",
                "summary": (
                    "The missed chance, next-scorer poll, corner goal, and VAR confirmation "
                    "have fused into one dominant live-attention thread."
                ),
                "source_mix": "comment=4, transcript=3, event=3, poll=1",
                "evidence": [
                    "Live feed: goal for City, Patel scores from the corner.",
                    "Poll: Who scores next? Patel leads on 61% from 244 votes.",
                    "What a delivery, that corner routine was class.",
                ],
            },
            {
                "title": "Referee anger is now a callback",
                "attention_score": 10.39,
                "share": 24.9,
                "mood": "frustration",
                "summary": (
                    "Fans still reference the earlier foul, but mostly as contrast now that "
                    "the stream has shifted to Patel and the goal."
                ),
                "source_mix": "comment=3, transcript=1, event=1, poll=1",
                "evidence": [
                    "Poll: Was the foul on Lewis a fair call? 81% say no from 186 votes.",
                    "Now everybody is talking about Patel after spending five minutes on the ref.",
                ],
            },
        ],
        "recent_spikes": [
            {
                "time": "04:00",
                "title": "Patel threat builds",
                "delta": 19.06,
                "driver": "big chance + chat agreement + next-scorer poll",
            },
            {
                "time": "06:00",
                "title": "Patel goal surge",
                "delta": 12.23,
                "driver": "goal event + VAR confirmation + replay",
            },
        ],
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


def infer_topic_kind(snapshot):
    merged = " ".join(
        [topic["title"] + " " + " ".join(topic["evidence"]) for topic in snapshot["top_topics"]]
    ).lower()

    if any(token in merged for token in ("ref", "foul", "yellow", "lewis", "official")):
        if snapshot["top_topics"][0]["mood"] == "frustration":
            return "officiating"

    if any(token in merged for token in ("patel", "goal", "corner", "score", "delivery")):
        return "scoring"

    return "general"


def build_attention_brief(snapshot):
    topics = []
    for topic in snapshot["top_topics"][:2]:
        topics.append(
            {
                "title": topic["title"],
                "share": topic["share"],
                "mood": topic["mood"],
                "summary": topic["summary"],
                "source_mix": topic["source_mix"],
                "evidence": topic["evidence"][:2],
            }
        )

    return {
        "label": snapshot["label"],
        "as_of": snapshot["as_of"],
        "window": snapshot["window"],
        "active_poll": snapshot["active_poll"],
        "top_topics": topics,
        "recent_spikes": snapshot["recent_spikes"][:2],
    }


def build_fallback_outputs(snapshot):
    kind = infer_topic_kind(snapshot)
    top_topic = snapshot["top_topics"][0]

    if kind == "officiating":
        return {
            "host_brief": (
                "Lead with the Lewis foul because that is where the audience attention still sits. "
                "Use the poll and the replay as proof points, then ask whether the booking escalated "
                "the mood more than the original call."
            ),
            "next_poll": {
                "question": "Did the referee get the Lewis foul sequence wrong overall?",
                "options": ["Yes", "No", "Need another replay"],
            },
            "push_alert": (
                "Attention is concentrated on the Lewis foul flashpoint, with the live poll heavily "
                "against the referee's decision."
            ),
            "replay_note": (
                "The first major spike came from cross-source alignment: replay, foul event, angry chat, "
                "and a fast-moving poll all pointed at the same controversy."
            ),
        }

    if kind == "scoring":
        return {
            "host_brief": (
                "Stay on Patel's movement and the delivery because the audience has clearly moved from "
                "debate into celebration. Tie the goal back to the earlier chance and to the next-scorer "
                "poll so the storyline feels earned."
            ),
            "next_poll": {
                "question": "What mattered more on Patel's goal?",
                "options": ["Patel's movement", "The cross", "Poor defending"],
            },
            "push_alert": (
                "Patel has taken over the stream: the chance, poll lead, corner goal, and confirmation "
                "replay are all reinforcing the same attention spike."
            ),
            "replay_note": (
                "The later spike was bigger because prediction became payoff: fans had already signalled "
                "Patel in the poll, then the goal and VAR confirmation landed on top of that."
            ),
        }

    return {
        "host_brief": (
            f"Lead with {top_topic['title']} because it owns {top_topic['share']}% of the current attention."
        ),
        "next_poll": {
            "question": f"Should the stream stay on {top_topic['title']} next?",
            "options": ["Yes", "No", "Briefly"],
        },
        "push_alert": top_topic["summary"],
        "replay_note": "The main attention topic stayed ahead of everything else in the current window.",
    }


# If OPENAI_API_KEY is set, this demo makes one LLM call per snapshot refresh.
def generate_outputs(snapshot):
    brief = build_attention_brief(snapshot)

    if client:
        prompt = f"""
You are a live audience-attention workflow assistant.

Use the attention snapshot below as the steering context for downstream actions.

Return ONLY valid JSON in this exact shape:
{{
  "host_brief": "2-3 sentence live producer brief",
  "next_poll": {{
    "question": "poll question",
    "options": ["option 1", "option 2", "option 3"]
  }},
  "push_alert": "one-sentence audience alert",
  "replay_note": "one-sentence retrospective insight"
}}

Rules:
- Follow the attention model, not the raw event log
- Mention the strongest attention driver when useful
- Keep the poll distinct from the currently active poll
- No markdown
- No extra text

Attention snapshot:
{json.dumps(brief, ensure_ascii=False, indent=2)}
""".strip()

        try:
            response = client.responses.create(
                model="gpt-5-mini",
                input=prompt,
            )
            parsed = parse_json_response(response.output_text)
            if parsed:
                return parsed
        except Exception:
            pass

    return build_fallback_outputs(snapshot)


def print_attention_brief(snapshot):
    brief = build_attention_brief(snapshot)
    print("\n" + "=" * 90)
    print(f"ATTENTION-CONTEXT WORKFLOW: {brief['label']} AT {brief['as_of']}")
    print("=" * 90)
    print(
        f"Window: {brief['window']}    "
        f"Active poll: {brief['active_poll']['question']} "
        f"({brief['active_poll']['result']}, {brief['active_poll']['votes']} votes)"
    )

    print("\nTop attention topics:")
    for topic in brief["top_topics"]:
        print(
            f" - {topic['title']} [{topic['mood']}] "
            f"share={topic['share']}% sources={topic['source_mix']}"
        )
        print("   " + topic["summary"])

    print("\nRecent spikes:")
    for spike in brief["recent_spikes"]:
        print(f" - {spike['time']}: {spike['title']} (+{spike['delta']}) via {spike['driver']}")


def print_outputs(outputs):
    print("\nWorkflow outputs:")
    print("Host brief:", outputs["host_brief"])
    print("Next poll:", outputs["next_poll"]["question"])
    print("Options:", ", ".join(outputs["next_poll"]["options"]))
    print("Push alert:", outputs["push_alert"])
    print("Replay note:", outputs["replay_note"])


def main():
    for snapshot in attention_snapshots:
        print_attention_brief(snapshot)
        outputs = generate_outputs(snapshot)
        print_outputs(outputs)


if __name__ == "__main__":
    main()
