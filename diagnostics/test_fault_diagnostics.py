from __future__ import annotations
import random, unittest
from fault_diagnostics_v2 import BaselineCalibratedFaultDetector

class DetectorTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(17)
        self.rng = rng
        self.baseline = [
            {"vpv": rng.gauss(0.00010, 0.000025),
             "il": rng.gauss(0.0040, 0.0007),
             "vout": rng.gauss(0.0005, 0.00008)}
            for _ in range(500)
        ]
        self.detector = BaselineCalibratedFaultDetector(
            persistence_windows=3, clear_windows=5)
        self.detector.calibrate(self.baseline)

    def test_no_false_alarms_healthy(self):
        for i in range(1000):
            x = {"vpv": self.rng.gauss(0.00010, 0.000025),
                 "il": self.rng.gauss(0.0040, 0.0007),
                 "vout": self.rng.gauss(0.0005, 0.00008)}
            out = self.detector.update(x, i*0.001)
            self.assertEqual(out["active_faults"], [])

    def test_three_separate_faults(self):
        cases = [
            ("Cin_fault", {"vpv":0.0012,"il":0.004,"vout":0.0005}),
            ("L_degradation", {"vpv":0.0001,"il":0.060,"vout":0.0005}),
            ("Cout_fault", {"vpv":0.0001,"il":0.004,"vout":0.010}),
        ]
        for expected, signal in cases:
            d = BaselineCalibratedFaultDetector(persistence_windows=3)
            d.calibrate(self.baseline)
            result = None
            for k in range(3):
                result = d.update(signal, k*0.001)
            self.assertIn(expected, result["active_faults"])

    def test_simultaneous_faults_and_clear(self):
        d = BaselineCalibratedFaultDetector(persistence_windows=3, clear_windows=5)
        d.calibrate(self.baseline)
        signal = {"vpv":0.0012,"il":0.060,"vout":0.010}
        for k in range(3):
            result = d.update(signal, k*0.001)
        self.assertEqual(set(result["active_faults"]),
                         {"Cin_fault","L_degradation","Cout_fault"})
        healthy = {"vpv":0.0001,"il":0.004,"vout":0.0005}
        for k in range(5):
            result = d.update(healthy, 0.1+k*0.001)
        self.assertEqual(result["active_faults"], [])

if __name__ == "__main__":
    unittest.main(verbosity=2)
