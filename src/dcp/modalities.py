"""Explicit observation provenance; derived operators receive observations only."""
from dataclasses import dataclass
from typing import Callable

@dataclass(frozen=True)
class Direct:
    name: str
    operator: Callable[[int], int]

@dataclass(frozen=True)
class Derived:
    name: str
    parents: tuple[str, ...]
    operator: Callable[..., int]

class ObservationGraph:
    def __init__(self, nodes):
        self.nodes = tuple(nodes)
        seen = set()
        for node in self.nodes:
            if node.name in seen:
                raise ValueError("duplicate name")
            if isinstance(node, Derived) and not set(node.parents) <= seen:
                raise ValueError("parents must precede derived node")
            seen.add(node.name)

    def observe(self, state):
        values = {}
        for node in self.nodes:
            if isinstance(node, Direct):
                values[node.name] = node.operator(state)
            else:
                values[node.name] = node.operator(*(values[p] for p in node.parents))
        return values

def parity(mask):
    if mask <= 0:
        raise ValueError("mask must be positive")
    return lambda state: (state & mask).bit_count() % 2

def parity_bank(bits=16, count=64):
    if not 1 <= count < (1 << bits):
        raise ValueError("invalid count")
    masks = [1 << i for i in range(bits)]
    masks += [m for m in range(1, 1 << bits) if m & (m - 1)]
    return [Direct(f"direct_{i}", parity(m)) for i, m in enumerate(masks[:count])]
