"""Matched-information partition audit; no learning claims."""
import json
import random
from dcp.worlds import World
from dcp.modalities import Direct, Derived, ObservationGraph
from dcp.evaluation import audit

def groups(bits, width):
    return [tuple(range(i, min(i+width, bits))) for i in range(0,bits,width)]

def pack(state, positions):
    return sum(((state >> p) & 1) << j for j,p in enumerate(positions))

def make_graph(bits, mode, seed=0):
    if mode == "packed":
        return ObservationGraph([Direct("packed", lambda w: w)])
    positions = list(range(bits))
    if mode == "random":
        random.Random(seed).shuffle(positions)
    chunks = [tuple(positions[i:i+4]) for i in range(0,bits,4)]
    if mode == "derived":
        return ObservationGraph([Direct("source", lambda w: w)] +
            [Derived(f"chunk_{i}", ("source",), lambda w,p=p: pack(w,p))
             for i,p in enumerate(chunks)])
    if mode == "xor":
        # Invertible Gray-code transform, followed by a fixed partition.
        return ObservationGraph([Direct(f"chunk_{i}", lambda w,p=p: pack(w ^ (w >> 1),p))
                                 for i,p in enumerate(chunks)])
    if mode not in ("contiguous","random"):
        raise ValueError(mode)
    return ObservationGraph([Direct(f"chunk_{i}", lambda w,p=p: pack(w,p))
                             for i,p in enumerate(chunks)])

def main():
    world = World()
    results = {}
    for mode in ("packed","contiguous","random","derived","xor"):
        graph = make_graph(world.bits, mode)
        names = [n.name for n in graph.nodes if n.name != "source"]
        result = audit(world, graph, names)
        assert result["max_fiber_size"] == 1, mode
        result["visible_modalities"] = len(names)
        results[mode] = result
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
