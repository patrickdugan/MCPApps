import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bridge

DEVICE = {"vendor":"1022", "device":"17F0", "status":"OK", "driver_version":"32.0.203.314"}

def receipt(live):
    row = {"status":"passed", "backend":"libhrx_requested" if live else "offline_packet_check"}
    if live:
        row.update(repeats=1, dispatch_wait_ns=[1000])
    return {"status":"passed", "device_execution_requested":live,
            "host":{"devices":[DEVICE]}, "device":DEVICE,
            "cases":[{"label":"3-1","result":row}]}

class Classification(unittest.TestCase):
    def test_offline(self):
        self.assertEqual(bridge.classify(receipt(False)), "offline_packet_pass")

    def test_native(self):
        self.assertEqual(bridge.classify(receipt(True)), "native_reported_parity")

    def test_no_promotion(self):
        for state, expected in [("started","incomplete"),("failed","failed")]:
            self.assertEqual(bridge.classify({"status":state,"device_execution_requested":True}), expected)

    def test_reject_contradictions(self):
        for live in (False, True):
            r = receipt(live)
            r["cases"][0]["result"]["backend"] = "libhrx_requested" if not live else "offline_packet_check"
            with self.assertRaises(ValueError):
                bridge.classify(r)
        r = receipt(True)
        r["cases"][0]["result"]["dispatch_wait_ns"] = [0]
        with self.assertRaises(ValueError):
            bridge.classify(r)
        r = receipt(True)
        r["host"] = {"devices":[]}
        with self.assertRaises(RuntimeError):
            bridge.classify(r)

    def test_empty_receipt(self):
        r = receipt(False)
        r["cases"] = []
        with self.assertRaises(ValueError):
            bridge.classify(r)
