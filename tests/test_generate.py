import unittest
from lfm3_mlx.generate import Request, _schedule, generate


class TestSchedule(unittest.TestCase):
    def test_refill_and_stops(self):
        trace = []

        def tick(tokens, pos, draws):
            trace.append((tokens, pos.copy()))
            return [x + 1 for x in tokens]

        requests = [Request((1, 2, 3), 2), Request((7,), 5, eos=(8,)),
                    Request((4,), 4, stops=('56',))]
        results = list(_schedule(requests, 2, tick, lambda ids: ''.join(map(str, ids))))
        self.assertEqual(results, [(1, [8], 'stop'), (2, [5, 6], 'stop'), (0, [4, 5], 'length')])
        self.assertEqual(trace, [([1, 7], [0, 0]), ([2, 4], [1, 0]),
                                 ([3, 5], [2, 1]), ([4, 0], [3, 0])])

    def test_seed_is_per_request(self):
        requests = [Request((7,) * n, 4, seed=n) for n in range(1, 6)]

        def collect(width):
            return {i: ids for i, ids, _ in _schedule(requests, width, lambda t, p, u: u, None)}

        self.assertEqual(collect(1), collect(3))
        self.assertNotEqual(collect(1)[0], collect(1)[1])

    def test_validate_before_import(self):
        self.assertEqual(list(generate(None, [], width=1)), [])
        for kwargs in ({'width': 0}, {'width': 1, 'top_p': 0}, {'width': 1, 'temp': -1}):
            with self.assertRaises(ValueError):
                list(generate(None, [], **kwargs))
