"""
ByteTrack-style association vs plain IoU tracking on the synthetic street (peoplecount.simulate), 20 scenes.

    uv run python scripts/benchmark_tracker.py
"""

from peoplecount.simulate import evaluate, make
from peoplecount.tracker import ByteTracker

SEEDS = range(20)
PEOPLE = 30


def total(**kwargs) -> dict[str, int]:
    sums = {"count_error": 0, "id_switches": 0, "tracks_created": 0, "true_crossings": 0}
    for seed in SEEDS:
        score = evaluate(make(seed, people=PEOPLE), ByteTracker(**kwargs))
        for key in sums:
            sums[key] += getattr(score, key)
    return sums


if __name__ == "__main__":
    byte, plain = total(), total(second_stage=False)
    print(f"{len(SEEDS)} scenes, {len(SEEDS) * PEOPLE} people, {byte['true_crossings']} true line crossings\n")
    print("| Tracker | Counting error | ID switches | Track IDs created |")
    print("|---|---|---|---|")
    for name, r in (("ByteTrack-style (default)", byte), ("Plain IoU (`--plain-iou`)", plain)):
        print(f"| {name} | {r['count_error']} | {r['id_switches']} | {r['tracks_created']} |")
