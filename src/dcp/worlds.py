"""Finite deterministic worlds with explicit, configurable transition laws."""
from dataclasses import dataclass

@dataclass(frozen=True)
class World:
    bits: int = 16
    multiplier: int = 5
    increment: int = 1

    def __post_init__(self):
        if not 1 <= self.bits <= 20:
            raise ValueError("bits must be in [1, 20]")

    @property
    def size(self):
        return 1 << self.bits

    def step(self, state):
        if not 0 <= state < self.size:
            raise ValueError("state outside world")
        return (self.multiplier * state + self.increment) % self.size

    def trajectory(self, initial, steps):
        if steps < 0 or not 0 <= initial < self.size:
            raise ValueError("invalid trajectory")
        yield initial
        for _ in range(steps):
            initial = self.step(initial)
            yield initial
