from __future__ import annotations


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def decimal_position(reading: str) -> int | None:
    if "." not in reading:
        return None
    return reading.index(".")


def summarize_pairs(expected: list[str], predicted: list[str]) -> dict[str, float | int]:
    if not expected:
        raise ValueError("Cannot compute metrics for an empty split")
    exact = sum(a == b for a, b in zip(expected, predicted))
    chars = sum(edit_distance(a, b) for a, b in zip(expected, predicted))
    char_total = sum(max(1, len(a)) for a in expected)
    decimal_exact = sum(decimal_position(a) == decimal_position(b) for a, b in zip(expected, predicted))
    same_digits = [(a, b) for a, b in zip(expected, predicted)
                   if a.replace(".", "") == b.replace(".", "")]
    decimal_conditional = sum(decimal_position(a) == decimal_position(b) for a, b in same_digits)
    return {
        "samples": len(expected),
        "character_accuracy": max(0.0, 1.0 - chars / char_total),
        "exact_reading_accuracy": exact / len(expected),
        "decimal_placement_accuracy": decimal_exact / len(expected),
        "decimal_placement_accuracy_when_digits_match": (
            decimal_conditional / len(same_digits) if same_digits else 0.0
        ),
    }
