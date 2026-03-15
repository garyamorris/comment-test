# youtube_live_narrative_tracking.py
# pip install openai numpy scikit-learn

from copy import deepcopy
import json


# This phase-3 demo moves beyond simple retrieval or fixed rules.
# It treats match storytelling as a live reasoning problem:
# 1. propose competing narrative hypotheses
# 2. update belief in each hypothesis from events, attention, and polls
# 3. keep support and counterevidence, not just one winning storyline
# 4. resolve the story when later events pay off or falsify earlier crowd beliefs

timeline = [
    {
        "ts": 6 * 60,
        "type": "event",
        "event_type": "red_card",
        "team": "Northbridge",
        "actor": "Santos",
        "text": "Santos is sent off in the sixth minute and Northbridge go down to 10 men.",
        "tags": ["red_card", "northbridge_down_to_10", "numbers_advantage"],
    },
    {
        "ts": 7 * 60 + 10,
        "type": "attention",
        "title": "The dismissal instantly becomes the match story",
        "share": 78.0,
        "mood": "debate",
        "summary": (
            "Chat and commentary stop treating this as a normal start and begin asking whether "
            "the extra player will define the result."
        ),
        "tags": ["red_card", "northbridge_down_to_10", "numbers_advantage"],
    },
    {
        "ts": 8 * 60,
        "type": "poll",
        "question": "Will going down to 10 men define the match?",
        "winning_option": "Yes",
        "winning_share": 72,
        "votes": 620,
        "prediction_type": "red_card_will_matter",
        "receipt_clause": "going down to 10 men would define the match",
        "tags": ["red_card", "northbridge_down_to_10", "numbers_advantage", "crowd_prediction"],
    },
    {
        "ts": 21 * 60,
        "type": "event",
        "event_type": "keeper_save",
        "team": "Northbridge",
        "actor": "Costa",
        "text": "Costa makes another close-range save and keeps Northbridge level.",
        "tags": ["keeper_heroics", "northbridge_resistance", "hold_out"],
    },
    {
        "ts": 22 * 60,
        "type": "attention",
        "title": "Costa is turning it into a survival story",
        "share": 66.0,
        "mood": "tension",
        "summary": (
            "The audience starts splitting between two stories: the red card will tell eventually, "
            "or Costa can drag Northbridge to something improbable."
        ),
        "tags": ["keeper_heroics", "northbridge_resistance", "hold_out"],
    },
    {
        "ts": 34 * 60,
        "type": "event",
        "event_type": "territory_warning",
        "team": "Riverside",
        "text": "Riverside have now had 71 percent possession and keep pinning Northbridge back.",
        "tags": ["riverside_pressure", "pressure_building", "numbers_advantage"],
    },
    {
        "ts": 35 * 60,
        "type": "attention",
        "title": "Pressure-versus-resistance becomes the live debate",
        "share": 61.0,
        "mood": "tension",
        "summary": (
            "Fans are no longer just debating the red card itself. They are debating whether "
            "the pressure is building toward an inevitable payoff."
        ),
        "tags": ["riverside_pressure", "pressure_building", "northbridge_resistance"],
    },
    {
        "ts": 53 * 60,
        "type": "poll",
        "question": "Can Northbridge still hold out with 10 men?",
        "winning_option": "Yes",
        "winning_share": 58,
        "votes": 910,
        "prediction_type": "hold_out",
        "receipt_clause": "Northbridge could still hold out with 10 men",
        "tags": ["northbridge_resistance", "hold_out", "crowd_prediction"],
    },
    {
        "ts": 67 * 60,
        "type": "event",
        "event_type": "attacking_sub",
        "team": "Riverside",
        "actor": "Mason",
        "text": "Riverside send on a second striker and go even more aggressive.",
        "tags": ["riverside_pressure", "pressure_building", "aggressive_tilt"],
    },
    {
        "ts": 80 * 60,
        "type": "event",
        "event_type": "goal",
        "team": "Riverside",
        "actor": "Patel",
        "score": "1-0",
        "text": "Patel scores in the 80th minute and Riverside finally lead 1-0.",
        "tags": ["goal", "riverside_lead", "pressure_payoff", "receipt_moment"],
    },
    {
        "ts": 81 * 60,
        "type": "attention",
        "title": "The goal gets read back through earlier predictions",
        "share": 74.0,
        "mood": "receipt",
        "summary": (
            "Fans instantly connect the goal to the red card, the long pressure spell, and "
            "their own earlier poll answers."
        ),
        "tags": ["goal", "receipt_moment", "crowd_prediction", "pressure_payoff"],
    },
    {
        "ts": 90 * 60,
        "type": "event",
        "event_type": "full_time",
        "text": "Full time: Riverside win 1-0.",
        "tags": ["full_time", "riverside_win", "receipt_moment"],
    },
]

checkpoints = [8 * 60, 35 * 60, 53 * 60, 81 * 60, 90 * 60]

HYPOTHESIS_TEMPLATES = [
    {
        "id": "red_card_decides_match",
        "title": "The dismissal becomes the hinge point",
        "claim": "Playing with 10 men will become the main causal frame for the result.",
        "question": "Will the red card become the reason people explain the match outcome?",
        "open_on": {"red_card"},
        "base_belief": 0.56,
        "support_tags": {"red_card", "northbridge_down_to_10", "numbers_advantage", "receipt_moment"},
        "challenge_tags": {"northbridge_resistance", "hold_out"},
        "receipt_prediction_types": {"red_card_will_matter"},
    },
    {
        "id": "northbridge_holdout",
        "title": "Northbridge can still survive this",
        "claim": "Keeper heroics and a deep block can turn this into a hold-out story despite the dismissal.",
        "question": "Can Northbridge keep the underdog survival story alive?",
        "open_on": {"red_card", "keeper_save"},
        "base_belief": 0.42,
        "support_tags": {"keeper_heroics", "northbridge_resistance", "hold_out"},
        "challenge_tags": {"riverside_pressure", "pressure_building", "pressure_payoff", "riverside_lead"},
        "receipt_prediction_types": {"hold_out"},
    },
    {
        "id": "pressure_turns_into_payoff",
        "title": "Pressure is building toward a late payoff",
        "claim": "Riverside pressure will become its own story and eventually cash out in a late goal.",
        "question": "Does the match start reading like pressure-versus-resistance rather than just red card fallout?",
        "open_on": {"territory_warning", "attacking_sub", "keeper_save"},
        "base_belief": 0.38,
        "support_tags": {"riverside_pressure", "pressure_building", "aggressive_tilt", "pressure_payoff", "goal"},
        "challenge_tags": {"hold_out", "keeper_heroics"},
        "receipt_prediction_types": set(),
    },
]

TYPE_WEIGHTS = {
    "event": 1.0,
    "attention": 0.75,
    "poll": 0.9,
}


def format_ts(seconds):
    minutes = seconds // 60
    remainder = seconds % 60
    return f"{minutes:02d}:{remainder:02d}"


def clamp(value, low=0.05, high=0.95):
    return max(low, min(high, value))


def item_summary(item):
    return item.get("text") or item.get("title") or item.get("question")


def signal_strength(item):
    strength = TYPE_WEIGHTS[item["type"]]

    if item["type"] == "attention":
        strength *= 1.0 + (item["share"] / 200.0)

    if item["type"] == "poll":
        strength *= 1.0 + min(item["votes"] / 1500.0, 0.45)
        strength *= 0.8 + (item["winning_share"] / 100.0)

    if item["type"] == "event" and item.get("event_type") in {"goal", "red_card"}:
        strength += 0.25

    return strength


def open_hypothesis(template, item):
    hypothesis = deepcopy(template)
    hypothesis["status"] = "active"
    hypothesis["opened_at"] = item["ts"]
    hypothesis["belief"] = template["base_belief"]
    hypothesis["belief_history"] = [
        {
            "ts": item["ts"],
            "belief": round(template["base_belief"], 2),
            "reason": "hypothesis opened",
        }
    ]
    hypothesis["supporting_evidence"] = []
    hypothesis["challenging_evidence"] = []
    hypothesis["receipt_candidates"] = []
    hypothesis["resolution"] = None
    hypothesis["receipt_line"] = None
    return hypothesis


def build_receipt_line(hypothesis, supported):
    if not hypothesis["receipt_candidates"]:
        return None

    poll = sorted(
        hypothesis["receipt_candidates"],
        key=lambda item: (item["winning_share"], item["votes"]),
        reverse=True,
    )[0]

    if supported:
        suffix = "Looks like you were right."
    else:
        suffix = "That one held for a while, but it flipped late."

    return f"{poll['winning_share']}% of you said {poll['receipt_clause']}. {suffix}"


def evidence_delta(hypothesis, item):
    tags = set(item.get("tags", []))
    strength = signal_strength(item)

    support_hits = len(tags & hypothesis["support_tags"])
    challenge_hits = len(tags & hypothesis["challenge_tags"])

    support_delta = support_hits * 0.07 * strength
    challenge_delta = challenge_hits * 0.06 * strength

    if item["type"] == "poll" and item["prediction_type"] in hypothesis["receipt_prediction_types"]:
        support_delta += 0.08 + (item["winning_share"] / 500.0)

    if hypothesis["id"] == "red_card_decides_match" and item.get("event_type") == "goal":
        support_delta += 0.24

    if hypothesis["id"] == "northbridge_holdout" and item.get("event_type") == "goal":
        challenge_delta += 0.34

    if hypothesis["id"] == "pressure_turns_into_payoff" and item.get("event_type") == "goal":
        support_delta += 0.28

    return round(support_delta, 3), round(challenge_delta, 3)


def resolve_hypothesis(hypothesis, item):
    if hypothesis["status"] != "active" or item["type"] != "event":
        return None

    if item["event_type"] == "goal":
        if hypothesis["id"] == "red_card_decides_match":
            return {
                "supported": True,
                "text": "The goal lets everyone explain the match through the sixth-minute dismissal.",
            }

        if hypothesis["id"] == "northbridge_holdout":
            return {
                "supported": False,
                "text": "The hold-out story collapses when the late goal finally arrives.",
            }

        if hypothesis["id"] == "pressure_turns_into_payoff":
            return {
                "supported": True,
                "text": "The late winner makes the sustained pressure feel like a narrative payoff rather than random variance.",
            }

    if item["event_type"] == "full_time" and hypothesis["status"] == "active":
        return {
            "supported": hypothesis["belief"] >= 0.5,
            "text": "The match ends with this hypothesis still carrying the strongest explanatory weight available.",
        }

    return None


class NarrativeHypothesisTracker:
    def __init__(self):
        self.hypotheses = []

    def has_hypothesis(self, hypothesis_id):
        return any(h["id"] == hypothesis_id for h in self.hypotheses)

    def maybe_open_hypotheses(self, item):
        trigger = item.get("event_type")
        if not trigger:
            return

        for template in HYPOTHESIS_TEMPLATES:
            if trigger in template["open_on"] and not self.has_hypothesis(template["id"]):
                hypothesis = open_hypothesis(template, item)
                self.hypotheses.append(hypothesis)
                print(f"[{format_ts(item['ts'])}] OPEN HYPOTHESIS -> {hypothesis['title']}")

    def update_hypothesis(self, hypothesis, item):
        if hypothesis["status"] != "active":
            if item["type"] == "attention" and "receipt_moment" in item.get("tags", []):
                support_delta, _ = evidence_delta(hypothesis, item)
                if support_delta > 0:
                    hypothesis["supporting_evidence"].append(
                        {
                            "ts": item["ts"],
                            "summary": item_summary(item),
                            "delta": support_delta,
                        }
                    )
            return

        support_delta, challenge_delta = evidence_delta(hypothesis, item)
        old_belief = hypothesis["belief"]
        new_belief = clamp(old_belief + support_delta - challenge_delta)

        if support_delta > 0:
            hypothesis["supporting_evidence"].append(
                {
                    "ts": item["ts"],
                    "summary": item_summary(item),
                    "delta": support_delta,
                }
            )
            print(
                f"[{format_ts(item['ts'])}] SUPPORT -> {hypothesis['id']} "
                f"+{support_delta:.2f} from '{item_summary(item)}'"
            )

        if challenge_delta > 0:
            hypothesis["challenging_evidence"].append(
                {
                    "ts": item["ts"],
                    "summary": item_summary(item),
                    "delta": challenge_delta,
                }
            )
            print(
                f"[{format_ts(item['ts'])}] CHALLENGE -> {hypothesis['id']} "
                f"-{challenge_delta:.2f} from '{item_summary(item)}'"
            )

        if item["type"] == "poll" and item["prediction_type"] in hypothesis["receipt_prediction_types"]:
            hypothesis["receipt_candidates"].append(
                {
                    "ts": item["ts"],
                    "question": item["question"],
                    "winning_share": item["winning_share"],
                    "winning_option": item["winning_option"],
                    "votes": item["votes"],
                    "receipt_clause": item["receipt_clause"],
                }
            )

        if round(new_belief, 3) != round(old_belief, 3):
            hypothesis["belief"] = new_belief
            hypothesis["belief_history"].append(
                {
                    "ts": item["ts"],
                    "belief": round(new_belief, 2),
                    "reason": item_summary(item),
                }
            )

    def maybe_resolve_hypotheses(self, item):
        for hypothesis in self.hypotheses:
            resolution = resolve_hypothesis(hypothesis, item)
            if not resolution:
                continue

            hypothesis["status"] = "resolved_supported" if resolution["supported"] else "resolved_failed"
            hypothesis["resolution"] = {
                "ts": item["ts"],
                "text": resolution["text"],
            }
            hypothesis["receipt_line"] = build_receipt_line(hypothesis, resolution["supported"])

            print(f"[{format_ts(item['ts'])}] RESOLVE -> {hypothesis['title']}")
            print("  " + resolution["text"])
            if hypothesis["receipt_line"]:
                print("  Receipt:", hypothesis["receipt_line"])

    def ingest(self, item):
        self.maybe_open_hypotheses(item)
        for hypothesis in self.hypotheses:
            self.update_hypothesis(hypothesis, item)
        self.maybe_resolve_hypotheses(item)

    def ranked_board(self):
        rows = []
        for hypothesis in self.hypotheses:
            best_support = None
            best_challenge = None

            if hypothesis["supporting_evidence"]:
                best_support = sorted(
                    hypothesis["supporting_evidence"],
                    key=lambda row: row["delta"],
                    reverse=True,
                )[0]

            if hypothesis["challenging_evidence"]:
                best_challenge = sorted(
                    hypothesis["challenging_evidence"],
                    key=lambda row: row["delta"],
                    reverse=True,
                )[0]

            rows.append(
                {
                    "id": hypothesis["id"],
                    "title": hypothesis["title"],
                    "claim": hypothesis["claim"],
                    "belief": round(hypothesis["belief"], 2),
                    "status": hypothesis["status"],
                    "best_support": best_support,
                    "best_challenge": best_challenge,
                    "receipt_line": hypothesis["receipt_line"],
                }
            )

        rows.sort(key=lambda row: row["belief"], reverse=True)
        return rows

    def export_memory(self):
        memory = []
        for hypothesis in self.hypotheses:
            memory.append(
                {
                    "hypothesis_id": hypothesis["id"],
                    "title": hypothesis["title"],
                    "claim": hypothesis["claim"],
                    "question": hypothesis["question"],
                    "status": hypothesis["status"],
                    "belief": round(hypothesis["belief"], 2),
                    "belief_history": hypothesis["belief_history"],
                    "top_support": sorted(
                        hypothesis["supporting_evidence"],
                        key=lambda row: row["delta"],
                        reverse=True,
                    )[:3],
                    "top_challenges": sorted(
                        hypothesis["challenging_evidence"],
                        key=lambda row: row["delta"],
                        reverse=True,
                    )[:2],
                    "resolution": hypothesis["resolution"],
                    "receipt_line": hypothesis["receipt_line"],
                }
            )
        return memory


def print_board(tracker, checkpoint):
    print("\n" + "=" * 90)
    print(f"NARRATIVE HYPOTHESIS BOARD AT {format_ts(checkpoint)}")
    print("=" * 90)

    rows = tracker.ranked_board()
    for rank, row in enumerate(rows, start=1):
        print(f"\n#{rank} {row['title']} [{row['status']}]")
        print(f"Belief: {row['belief']}    Claim: {row['claim']}")
        if row["best_support"]:
            print(
                "Best support:",
                f"{row['best_support']['summary']} (+{row['best_support']['delta']})",
            )
        if row["best_challenge"]:
            print(
                "Best challenge:",
                f"{row['best_challenge']['summary']} (-{row['best_challenge']['delta']})",
            )
        if row["receipt_line"]:
            print("Receipt:", row["receipt_line"])


def main():
    tracker = NarrativeHypothesisTracker()

    for item in timeline:
        print(f"[{format_ts(item['ts'])}] {item['type'].upper():<10} -> {item_summary(item)}")
        tracker.ingest(item)

        if item["ts"] in checkpoints:
            print_board(tracker, item["ts"])

    print("\n" + "=" * 90)
    print("COMPACT NARRATIVE MEMORY")
    print("=" * 90)
    print(json.dumps(tracker.export_memory(), indent=2))


if __name__ == "__main__":
    main()
