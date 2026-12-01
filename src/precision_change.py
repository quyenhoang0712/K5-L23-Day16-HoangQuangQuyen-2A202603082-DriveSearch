"""Paired precision changes with consistent assignments for shared uncertain images."""

from itertools import product


def change_from_counts(k, old_positives, new_positives, only_a, only_b, shared):
    changes, ratios = [], []
    for old, new, both in product((0, only_a), (0, only_b), (0, shared)):
        baseline, variant = old_positives + old + both, new_positives + new + both
        changes.append(100 * (variant - baseline) / k)
        if baseline:
            ratios.append(100 * (variant - baseline) / baseline)
    # A percentage relative to an ambiguous baseline that can be zero is undefined over the full range.
    stable_denominator = old_positives > 0
    return {
        "delta_pp_min": round(min(changes), 4),
        "delta_pp_max": round(max(changes), 4),
        "relative_pct_min": round(min(ratios), 4) if stable_denominator else None,
        "relative_pct_max": round(max(ratios), 4) if stable_denominator else None,
    }
