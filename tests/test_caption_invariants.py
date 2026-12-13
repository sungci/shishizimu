"""Exercise generated traces on every unittest discovery run."""

import unittest

from tests import caption_properties, history_properties


class CaptionInvariants(unittest.TestCase):
    def test_generated_histories(self):
        for suite in (caption_properties, history_properties):
            results = suite.evaluate()
            self.assertTrue(results)
            for name, stats in results.items():
                with self.subTest(property=name):
                    self.assertGreater(stats["tested"], 0)
                    self.assertEqual(stats["failures"], 0, stats["examples"])
