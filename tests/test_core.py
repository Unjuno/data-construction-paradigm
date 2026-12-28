import unittest
from dcp.worlds import World
from dcp.modalities import Direct, Derived, ObservationGraph, parity, parity_bank
from dcp.evaluation import audit

class CoreTests(unittest.TestCase):
    def test_trajectory(self):
        self.assertEqual(list(World(4, 1, 1).trajectory(15, 2)), [15, 0, 1])

    def test_information(self):
        world = World(4)
        graph = ObservationGraph([Direct("a", parity(1)), Direct("b", parity(2)),
                                  Derived("copy", ("a",), lambda a: a)])
        self.assertEqual(audit(world, graph, ["a"])["information_bits"], 1)
        self.assertEqual(audit(world, graph, ["a", "copy"])["information_bits"], 1)
        self.assertEqual(audit(world, graph, ["a", "b"])["information_bits"], 2)

    def test_full_observation(self):
        graph = ObservationGraph(parity_bank(4, 4))
        self.assertEqual(audit(World(4), graph, [n.name for n in graph.nodes])["max_fiber_size"], 1)

    def test_invalid_provenance(self):
        with self.assertRaises(ValueError):
            ObservationGraph([Derived("a", ("missing",), lambda x: x)])

if __name__ == "__main__":
    unittest.main()
