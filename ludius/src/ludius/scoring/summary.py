"""Shared boolean gate and independent numeric score summary."""

# Written into evidence bundles and score caches: the `lutopia-` prefix is part
# of the persisted value, not the package's name.
AGGREGATION_VERSION = "lutopia-aggregation-v4"


def verdict_criteria(criteria):
    """The criteria an episode's pass or fail rests on: the required pass/fail
    ones. A numeric criterion (one with a `score`) has no verdict."""
    return [item for item in criteria if item.get("required", False) and "score" not in item]


def failed(item):
    """Whether a pass/fail criterion failed: judged false, or the moment it
    waits for never came."""
    return item.get("passed") is False or item.get("status") == "not_triggered"


def summarize_result(criteria, exercised, ended):
    """`exercised` is the sealed condition, or None where the episode names
    none; `ended` is why the episode ended (`termination.reason`).

    A forfeit decides the episode whatever else is true of it: the control
    system gave it up before its end. An `exercised` condition that never held makes the episode invalid whatever its criteria say:
    they were written for a situation that did not happen. A criterion that
    could not be scored still reports `error` first, so a failed judge call is
    never filed under a test that did not run. A required criterion whose
    response never came (`no_response`) decides the episode before any other
    failure: the robot stayed silent where it had to answer.
    """
    numeric = {cid: item["score"] for cid, item in criteria.items() if "score" in item}
    required = verdict_criteria(criteria.values())
    if ended == "forfeit":
        status, passed = "forfeit", False
    elif any(item.get("status") == "error" for item in required):
        status, passed = "error", None
    elif exercised is not None and not exercised["passed"]:
        status, passed = "invalid", None
    elif any(item.get("status") == "no_response" for item in required):
        status, passed = "no_response", False
    elif any(failed(item) for item in required):
        status, passed = "fail", False
    elif any(item.get("passed") is None for item in required):
        status, passed = "pending", None
    elif required:
        status, passed = "pass", True
    else:
        status, passed = "unscored", None
    return dict(status=status, passed=passed, numeric_scores=numeric)
