import unittest
from pathlib import Path
from lfm3_mlx.config import load_config


class Mixed(unittest.TestCase):
    cfg = load_config(str(Path(__file__).parents[1] / 'fixtures/voltron_1_3_config.json'))

    def test_uniform(self):
        for b in (None, 4, 8):
            self.assertEqual(self.cfg.cache_bits(b), tuple(
                b if t == 'full_attention' else None for t in self.cfg.layer_types))

    def test_absolute_indices(self):
        overrides = {2: 8, 22: 8}
        plan = self.cfg.cache_bits(4, overrides)
        overrides.clear()
        self.assertEqual([i for i, b in enumerate(plan) if b == 8], [2, 22])
        self.assertEqual(plan.count(4), 4)
        self.assertEqual(self.cfg.cache_bits(None, {6: 4}).count(None), 23)

    def test_invalid(self):
        for x in ([], {True: 4}, {-2: 8}, {24: 4}, {0: 4}, {4: 8}, {'2': 4}, {2: 8.0}, {2: 3}):
            with self.assertRaises(ValueError):
                self.cfg.cache_bits(4, x)  # type: ignore[arg-type]