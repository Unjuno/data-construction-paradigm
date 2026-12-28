"""Exact information for deterministic observations under uniform finite states."""
from collections import Counter
from math import log2

def audit(world, graph, names):
    counts = Counter()
    for state in range(world.size):
        values = graph.observe(state)
        counts[tuple(values[n] for n in names)] += 1
    entropy = -sum((c/world.size)*log2(c/world.size) for c in counts.values())
    return {"information_bits": entropy,
            "conditional_entropy_bits": world.bits - entropy,
            "distinct_observations": len(counts),
            "max_fiber_size": max(counts.values())}
