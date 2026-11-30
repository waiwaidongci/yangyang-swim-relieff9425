"""Handoff criterion for 游泳接力交棒复盘取景."""


RULE = {"metric": 'holdout_balanced_accuracy', "operator": '>=', "threshold": 0.78,
        "success_action": 'release_relay_capture_fields', "fallback_action": 'repeat_relay_sync_capture'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
