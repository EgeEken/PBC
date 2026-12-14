import unittest
from experimental_matching import match_rate


class MatchingTests(unittest.TestCase):
    def run_search(self, codec, target, rate):
        calls = []

        def encode(q):
            calls.append(q)
            return bytes(round(rate(q)*1000)), .1

        result = match_rate(codec, target, 8000, encode)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), len(result["match_probes"]))
        return result, calls

    def test_pulse_ceiling(self):
        result, calls = self.run_search("PULSE", 1.2, lambda q: .1+.1*q)
        self.assertEqual(calls, [0, 7])
        self.assertEqual(result["q"], 7)
        self.assertEqual(result["match_status"], "highest_rate_endpoint")

    def test_pulse_adjacent(self):
        result, calls = self.run_search("PULSE", .67, lambda q: .1+.1*q)
        self.assertEqual(result["q"], 6)
        self.assertIn(5, calls)
        self.assertIn(6, calls)

    def test_vvc_beyond_benchmark(self):
        result, calls = self.run_search("VVC", 1.2, lambda q: .02*(64-q))
        self.assertEqual(result["q"], 4)
        self.assertIn(0, calls)
        self.assertEqual(result["match_status"], "matched")

    def test_vvc_floor(self):
        result, calls = self.run_search("VVC", .001, lambda q: .02*(64-q))
        self.assertEqual(calls, [63])
        self.assertEqual(result["match_status"], "lowest_rate_endpoint")

    def test_jpeg_ai_direct_and_correction(self):
        result, calls = self.run_search("JPEG_AI", 1.2, lambda q: .8*q/100)
        self.assertEqual(calls, [120, 150])
        self.assertEqual(result["match_status"], "matched")

    def test_jpeg_ai_bounds(self):
        result, calls = self.run_search("JPEG_AI", .002, lambda q: .05+q/100)
        self.assertEqual(calls, [1])
        self.assertEqual(result["match_status"], "nearest_tested")

    def test_refinement_failure_is_reported(self):
        def encode(q):
            if q != 0:
                raise RuntimeError("timeout")
            return bytes(100), .1
        result = match_rate("PULSE", .5, 8000, encode)
        self.assertEqual(result["q"], 0)
        self.assertEqual(result["match_status"], "probe_failed")
        self.assertIn("timeout", result["match_error"])

    def test_cancel(self):
        with self.assertRaises(InterruptedError):
            match_rate("PULSE", .5, 8000, lambda q: self.fail("encoded"), lambda: True)


if __name__ == "__main__":
    unittest.main()
