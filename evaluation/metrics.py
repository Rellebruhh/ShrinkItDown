"""Validation and statistics for the single-step room-tool evaluation."""

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction


STATUSES = frozenset({"ok", "timeout", "error", "truncated"})
MAX_FLOAT = float.fromhex("0x1.fffffffffffffp+1023")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def strict_json(value):
    return json.loads(value, object_pairs_hook=unique_object, parse_constant=reject_constant)


def jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            location = f"{path}:{number}"
            try:
                obj = strict_json(line)
                if type(obj) is not dict:
                    raise ValueError("expected a JSON object")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{location}: {error}") from error
            yield location, obj


def tool_call(obj):
    if type(obj) is not dict:
        return False
    tool = obj.get("tool")
    if tool == "none":
        return obj.keys() == {"tool"}
    if tool not in ("temperature", "humidity", "light"):
        return False
    fields = {"tool", "room", "on"} if tool == "light" else {"tool", "room"}
    return (
        obj.keys() == fields
        and type(obj["room"]) is int
        and 1 <= obj["room"] <= 3
        and (tool != "light" or type(obj["on"]) is bool)
    )


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    expected: dict


def load_cases(path):
    cases = {}
    for location, obj in jsonl(path):
        identifier = obj.get("id")
        group = obj.get("group", identifier)
        if any(type(value) is not str or not value.strip() for value in (identifier, group)):
            raise ValueError(f"{location}: id and group must be nonempty strings")
        if identifier in cases:
            raise ValueError(f"{location}: duplicate case {identifier!r}")
        if not tool_call(obj.get("expected")):
            raise ValueError(f"{location}: invalid expected tool call")
        cases[identifier] = Case(identifier, group, obj["expected"])
    if not cases:
        raise ValueError(f"{path}: no cases")
    return cases


def nonnegative_number(value):
    return (
        type(value) in (int, float)
        and 0 <= value <= MAX_FLOAT
        and math.isfinite(value)
    )


def nonnegative_int(value):
    return type(value) is int and value >= 0


def load_trials(path, cases):
    trials = {identifier: [] for identifier in cases}
    for location, obj in jsonl(path):
        identifier = obj.get("id")
        if type(identifier) is not str or identifier not in cases:
            raise ValueError(f"{location}: unknown case id {identifier!r}")
        status = obj.get("status")
        if type(status) is not str or status not in STATUSES:
            raise ValueError(f"{location}: status must be ok, timeout, error or truncated")
        if type(obj.get("response")) is not str:
            raise ValueError(f"{location}: response must be a string")
        for field, valid in (
            ("latency_ms", nonnegative_number),
            ("tokens", nonnegative_int),
            ("ttft_ms", nonnegative_number),
            ("peak_rss_kib", nonnegative_int),
            ("token_nll", nonnegative_number),
            ("nll_tokens", nonnegative_int),
        ):
            if field in ("latency_ms", "tokens") or field in obj:
                if not valid(obj.get(field)):
                    raise ValueError(f"{location}: invalid {field}")
        if "ttft_ms" in obj and (obj["ttft_ms"] > obj["latency_ms"] or obj["tokens"] == 0):
            raise ValueError(f"{location}: ttft_ms requires tokens and must be within latency_ms")
        if ("token_nll" in obj) != ("nll_tokens" in obj) or obj.get("nll_tokens") == 0:
            raise ValueError(f"{location}: token_nll requires a positive nll_tokens and vice versa")
        trials[identifier].append(obj)
    missing = [identifier for identifier, rows in trials.items() if not rows]
    if missing:
        raise ValueError(f"{path}: missing cases {', '.join(missing)}")
    if len({len(rows) for rows in trials.values()}) != 1:
        raise ValueError(f"{path}: case repeats must be balanced")
    return trials


def classify(trial, expected):
    if trial["status"] != "ok":
        return trial["status"]
    try:
        call = strict_json(trial["response"])
    except (ValueError, RecursionError):
        return "invalid_json"
    if not tool_call(call):
        return "invalid_schema"
    if call == expected:
        return "correct_abstention" if call["tool"] == "none" else "correct_call"
    if call["tool"] == "none":
        return "unexpected_abstention"
    if expected["tool"] == "none":
        return "wrong_call_on_unsupported"
    if call["tool"] != expected["tool"]:
        return "wrong_tool"
    return "wrong_arguments"


def successful(outcome):
    return outcome in ("correct_call", "correct_abstention")


def distribution(values):
    values = sorted(values)
    size = len(values)
    if not size:
        return None
    left, right = values[(size - 1) // 2], values[size // 2]
    return {
        "n": size,
        "median": left + (right - left) / 2,
        "p95": values[math.ceil(0.95 * size) - 1],
        "max": values[-1],
    }


def generation_rates(trials, after_first_token=False):
    for row in trials:
        duration = row["latency_ms"]
        tokens = row["tokens"]
        if after_first_token:
            if "ttft_ms" not in row or tokens < 2:
                continue
            duration -= row["ttft_ms"]
            tokens -= 1
        if duration > 0:
            rate = (tokens / duration) * 1000
            if math.isfinite(rate):
                yield rate


def summarize(cases, trials):
    first = {identifier: rows[0] for identifier, rows in trials.items()}
    all_trials = [row for rows in trials.values() for row in rows]
    outcomes = {
        identifier: classify(first[identifier], case.expected) for identifier, case in cases.items()
    }
    counts = Counter(outcomes.values())
    successes = counts["correct_call"] + counts["correct_abstention"]
    n_supported = sum(case.expected["tool"] != "none" for case in cases.values())
    tokens = sum(row["tokens"] for row in first.values())
    nll_rows = [row for row in first.values() if row["status"] == "ok" and "token_nll" in row]
    nll_tokens = sum(row["nll_tokens"] for row in nll_rows)
    mean_nll = (
        math.fsum(row["token_nll"] / nll_tokens for row in nll_rows) if nll_tokens else None
    )
    perplexity = None
    if mean_nll is not None and mean_nll < math.log(MAX_FLOAT):
        perplexity = math.exp(mean_nll)
    repeats = len(next(iter(trials.values())))
    return {
        "cases": len(cases),
        "successes": successes,
        "accuracy_pct": 100 * successes / len(cases),
        "supported": {
            "n": n_supported,
            "correct_calls": counts["correct_call"],
            "accuracy_pct": 100 * counts["correct_call"] / n_supported if n_supported else None,
        },
        "unsupported": {
            "n": len(cases) - n_supported,
            "correct_abstentions": counts["correct_abstention"],
            "wrong_calls": counts["wrong_call_on_unsupported"],
        },
        "case_outcomes": outcomes,
        "outcome_counts": dict(counts),
        "first_trial_generated_tokens": tokens,
        "first_trial_tokens_per_success": tokens / successes if successes else None,
        "repeat_count": repeats,
        "trial_status_counts": dict(Counter(row["status"] for row in all_trials)),
        "observed_peak_rss_kib": max(
            (row["peak_rss_kib"] for row in all_trials if "peak_rss_kib" in row), default=None
        ),
        "timing": {
            "latency_ms": distribution(row["latency_ms"] for row in all_trials),
            "ok_latency_ms": distribution(
                row["latency_ms"] for row in all_trials if row["status"] == "ok"
            ),
            "ttft_ms": distribution(row["ttft_ms"] for row in all_trials if "ttft_ms" in row),
            "effective_tokens_per_second": distribution(generation_rates(all_trials)),
            "post_first_token_per_second": distribution(
                generation_rates(all_trials, after_first_token=True)
            ),
            "repeat_median_latency_ms": [
                distribution(rows[index]["latency_ms"] for rows in trials.values())["median"]
                for index in range(repeats)
            ],
        },
        "prediction": {
            "cases_with_nll": len(nll_rows),
            "nll_tokens": nll_tokens,
            "mean_nll_per_token": mean_nll,
            "perplexity": perplexity,
        },
    }


def binomial_lower_bound(count, size, alpha=0.0125):
    """Invert the binomial upper tail for a one-sided Clopper–Pearson bound."""
    if count == 0:
        return 0.0
    if count == size:
        return alpha ** (1 / size)
    log_coefficients = [
        math.lgamma(size + 1) - math.lgamma(k + 1) - math.lgamma(size - k + 1)
        for k in range(count, size + 1)
    ]
    low, high = 0.0, 1.0
    for _ in range(55):
        probability = (low + high) / 2
        log_p, log_q = math.log(probability), math.log1p(-probability)
        tail = math.fsum(
            math.exp(coefficient + k * log_p + (size - k) * log_q)
            for k, coefficient in enumerate(log_coefficients, count)
        )
        if tail < alpha:
            low = probability
        else:
            high = probability
    return low


def paired_loss_interval(lost, gained, group_sizes):
    size = sum(group_sizes)
    if not group_sizes or size == 0:
        raise ValueError("group_sizes must have a positive total")
    if all(count == 1 for count in group_sizes):
        # Four one-sided tails at 1.25% give joint coverage of at least 95%.
        lower_lost = binomial_lower_bound(lost, size)
        upper_lost = 1 - binomial_lower_bound(size - lost, size)
        lower_gained = binomial_lower_bound(gained, size)
        upper_gained = 1 - binomial_lower_bound(size - gained, size)
        return (
            "bonferroni_clopper_pearson",
            100 * (lower_lost - upper_gained),
            100 * (upper_lost - lower_gained),
        )

    # Each independent group contributes its entire sum, in [-group_size, group_size].
    # Hoeffding permits arbitrary dependence within that range.
    center = (lost - gained) / size
    half_width = math.sqrt(2 * math.log(40) * sum(n * n for n in group_sizes)) / size
    return (
        "grouped_hoeffding",
        100 * max(-1, center - half_width),
        100 * min(1, center + half_width),
    )


def compare(cases, ref, candidate, ref_trials, candidate_trials):
    supported_cases = {
        identifier: case for identifier, case in cases.items() if case.expected["tool"] != "none"
    }
    if not supported_cases:
        return {
            "scope": "supported",
            "supported_cases": 0,
            "loss_pp": None,
            "became_failures": 0,
            "became_successes": 0,
            "both_correct": 0,
            "reference_tokens_on_joint_successes": 0,
            "candidate_tokens_on_joint_successes": 0,
            "loss_interval_95_pp": None,
            "interval_method": None,
            "independent_units_assumed": 0,
            "retention_evidence": "no_supported_cases",
        }
    groups = defaultdict(int)
    lost = gained = 0
    both_correct = []
    for identifier, case in supported_cases.items():
        groups[case.group] += 1
        original = ref["case_outcomes"][identifier] == "correct_call"
        compressed = candidate["case_outcomes"][identifier] == "correct_call"
        lost += original and not compressed
        gained += compressed and not original
        if original and compressed:
            both_correct.append(identifier)
    method, lower, upper = paired_loss_interval(lost, gained, list(groups.values()))
    return {
        "scope": "supported",
        "supported_cases": len(supported_cases),
        "loss_pp": 100 * (lost - gained) / len(supported_cases),
        "became_failures": lost,
        "became_successes": gained,
        "both_correct": len(both_correct),
        "reference_tokens_on_joint_successes": sum(ref_trials[i][0]["tokens"] for i in both_correct),
        "candidate_tokens_on_joint_successes": sum(
            candidate_trials[i][0]["tokens"] for i in both_correct
        ),
        "loss_interval_95_pp": [lower, upper],
        "interval_method": method,
        "independent_units_assumed": len(groups),
        "retention_evidence": (
            "supported" if upper <= 5 else "missed" if lower > 5 else "inconclusive"
        ),
    }


def accuracy_gate(ref, candidate, threshold, pairing, same_device):
    candidate_supported = candidate["supported"]
    reference_supported = ref["supported"]
    if candidate_supported["n"] == 0 or reference_supported["n"] == 0:
        return "no_supported_cases"
    candidate_accuracy = Fraction(100 * candidate_supported["correct_calls"], candidate_supported["n"])
    reference_accuracy = Fraction(100 * reference_supported["correct_calls"], reference_supported["n"])
    if not same_device:
        return "reference_on_other_device"
    if pairing is None:
        return "qualified_reference" if candidate_accuracy >= threshold else "below_milestone"
    if reference_accuracy < threshold:
        return "reference_below_milestone"
    if candidate_accuracy < max(threshold, reference_accuracy - 5):
        return "below_observed_requirement"
    if pairing["retention_evidence"] == "supported":
        return "qualified"
    return pairing["retention_evidence"]
