from collections import Counter
from typing import Dict, List, Optional


def build_analytics_snapshot(
    intent: Dict,
    facts: List[Dict],
    actions: List[Dict],          
    friction: Optional[Dict] = None,
    history: Optional[List[Dict]] = None
) -> Dict:
    """
    Generates analytics snapshot for backend dashboards:
    - Top trending issues
    - Most unresolved issues
    - Most suggested actions
    """

    history = history or []

   
    issue_counter = Counter()

    for h in history:
        if isinstance(h.get("intent"), dict):
            issue_counter[h["intent"].get("intent")] += 1

    if intent and "intent" in intent:
        issue_counter[intent["intent"]] += 1

    
    unresolved_counter = Counter()

    for h in history:
        if h.get("friction", {}).get("level") == "high":
            unresolved_counter[h["intent"].get("intent")] += 1

    if friction and friction.get("level") == "high":
        unresolved_counter[intent.get("intent")] += 1

   
    action_counter = Counter(
        a.get("action_type")
        for a in actions
        if isinstance(a, dict)
    )

    
    return {
        "top_trending_issues": [
            {"issue": k, "count": v}
            for k, v in issue_counter.most_common(5)
            if k
        ],
        "most_unresolved_issues": [
            {"issue": k, "count": v}
            for k, v in unresolved_counter.most_common(5)
            if k
        ],
        "most_suggested_actions": [
            {"action": k, "count": v}
            for k, v in action_counter.most_common(5)
            if k
        ],
    }
