def compute_friction(sentiment, past_interactions=0, unresolved_issues=0):
    sentiment_score = sentiment.get("score", 0.0)

    friction_value = (
        0.5 * (-sentiment_score) +
        0.3 * min(past_interactions / 5, 1.0) +
        0.2 * min(unresolved_issues / 3, 1.0)
    )

    friction_value = round(min(max(friction_value, 0.0), 1.0), 2)

    level = "low"
    if friction_value >= 0.7:
        level = "high"
    elif friction_value >= 0.4:
        level = "medium"

    reasons = []
    if sentiment_score < -0.3:
        reasons.append("negative sentiment")
    if past_interactions > 2:
        reasons.append("repeated contact")
    if unresolved_issues > 0:
        reasons.append("unresolved issues")

    return {
        "score": friction_value,
        "level": level,
        "reasons": reasons
    }
