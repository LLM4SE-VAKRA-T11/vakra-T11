"""Builds the question lists in subsets/ (one uuid per line). Seeded, so it always gives the same lists.

heldout: about 100 questions, whole domains only. Don't look at these while developing.
dev:     everything else.
dev50:   50 dev questions, spread over domains and chain lengths, databases downloaded.
smoke3:  3 easy-to-run dev questions, to check a setup.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from t11.paths import ROOT, TRAIN

# Not downloaded by default (11 GB for 9 questions), so they can't be in a runnable subset.
BIG = {"bike_share_1", "codebase_comments", "coinmarketcap"}
SEED = 11
HELDOUT = 100


def main() -> None:
    hops, by_domain = {}, defaultdict(list)
    for f in sorted((TRAIN / "output").glob("*.json")):
        for item in json.loads(f.read_text()):
            by_domain[f.stem].append(item["uuid"])
            hops[item["uuid"]] = len(item["output"][-1]["sequence"]["tool_call"])
    total = len(hops)
    share = {h: n / total for h, n in Counter(hops.values()).items()}

    # Held-out: try many random sets of domains, keep the one closest to 100 questions with the
    # same mix of chain lengths as the whole set.
    rng = random.Random(SEED)
    names = sorted(set(by_domain) - BIG)
    best, best_cost = None, 1e9
    for _ in range(20000):
        picked, ids = [], []
        for d in rng.sample(names, len(names)):
            if len(ids) >= HELDOUT - 5:
                break
            if len(ids) + len(by_domain[d]) <= HELDOUT + 5:
                picked.append(d)
                ids += by_domain[d]
        mix = Counter(hops[u] for u in ids)
        cost = abs(len(ids) - HELDOUT) / 5 + sum(abs(mix[h] / len(ids) - s) * 20 for h, s in share.items()) \
            - 0.3 * len(picked)              # prefer more domains
        if cost < best_cost:
            best, best_cost = sorted(picked), cost
    heldout = [u for d in best for u in by_domain[d]]
    dev_domains = [d for d in sorted(by_domain) if d not in best]
    dev = [u for d in dev_domains for u in by_domain[d]]

    # dev50: go round the domains taking one question each time, so no domain dominates.
    pools = {d: rng.sample(by_domain[d], len(by_domain[d])) for d in dev_domains if d not in BIG}
    dev50: list[str] = []
    while len(dev50) < 50:
        for d in sorted(pools):
            if pools[d] and len(dev50) < 50:
                dev50.append(pools[d].pop())

    small = [d for d in ("trains", "disney", "restaurant", "computer_student", "cars", "university") if d in pools]
    smoke3 = [by_domain[d][0] for d in small[:3]]

    for name, ids in {"heldout": heldout, "dev": dev, "dev50": dev50, "smoke3": smoke3}.items():
        (ROOT / "subsets" / f"{name}.txt").write_text("\n".join(ids) + "\n")
        print(f"{name:8} {len(ids):4} questions, chain lengths {dict(sorted(Counter(hops[u] for u in ids).items()))}")
    print("held-out domains:", ", ".join(best))


if __name__ == "__main__":
    main()
