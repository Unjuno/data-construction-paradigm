"""Initial information audit; not a learning experiment."""
import json
from dcp.worlds import World
from dcp.modalities import ObservationGraph, Derived, parity_bank
from dcp.evaluation import audit

def main():
    world = World()
    direct = parity_bank()
    results = {}
    for k in (4, 8, 12, 16):
        base = direct[:k]
        derived = [Derived(f"derived_{i}", (base[i % k].name,), lambda x: x)
                   for i in range(16-k)]
        graph = ObservationGraph(base + derived)
        results[str(k)] = audit(world, graph, [n.name for n in graph.nodes])
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
