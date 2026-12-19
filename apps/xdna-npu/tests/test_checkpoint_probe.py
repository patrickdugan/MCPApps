import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import checkpoint_probe as probe
import iron_tile64 as tile

class CheckpointTest(unittest.TestCase):
    def make_checkpoint(self,root):
        path = root/"model.safetensors"
        values = [float(i%17-8)/16 for i in range(128*128)]
        raw = struct.pack("<16384f",*values)
        header = json.dumps({"blocks.1.q.weight":{"dtype":"F32","shape":[128,128],
                             "data_offsets":[0,len(raw)]}},separators=(",",":")).encode()
        header += b" " * (-len(header)%8)
        payload = struct.pack("<Q",len(header))+header+raw
        path.write_bytes(payload)
        return path,hashlib.sha256(payload).hexdigest(),values

    def test_stream_slice_and_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,sha,values = self.make_checkpoint(root)
            w,shape = probe.extract(path,sha,"blocks.1.q.weight",64,64)
            self.assertEqual(shape,[128,128])
            self.assertEqual(w,[values[i*128+j] for i in range(64,128) for j in range(64,128)])
            report,packets = probe.prepare(path,sha,"blocks.1.q.weight",64,64)
            fixture = root/"fixture"
            probe.save_fixture(fixture,report,packets)
            self.assertEqual(probe.verify_fixture(fixture),report)
            self.assertEqual(report["metrics"]["saturated_outputs"],0)
            if os.environ.get("DG_TILE64_CPU_LIB"):
                run = tile.cpu_runner(os.environ["DG_TILE64_CPU_LIB"])
                self.assertEqual(run(list(struct.unpack("<4096b",packets["weights.bin"])),
                                     list(struct.unpack("<128i",packets["input.bin"]))),
                                 list(struct.unpack("<128i",packets["expected.bin"])))
            (fixture/"expected.bin").write_bytes(bytes(512))
            with self.assertRaises(ValueError):
                probe.verify_fixture(fixture)

    def test_reject_bad_sha_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,sha,_ = self.make_checkpoint(Path(tmp))
            for h,name,row,col in [("0"*64,"blocks.1.q.weight",0,0),
                                   (sha,"embed.weight",0,0),(sha,"blocks.1.q.weight",1,0),
                                   (sha,"blocks.1.q.weight",128,0)]:
                with self.assertRaises(ValueError):
                    probe.extract(path,h,name,row,col)

    def test_quantization_identity(self):
        w = [1.0 if i//64==i%64 else 0.0 for i in range(4096)]
        a = [1.0]*64
        q,x,e,m = probe.quantize(w,a)
        self.assertEqual(m["quantization_vs_fp32"]["rmse"],0)
        self.assertLess(m["end_to_end_partial_matvec_vs_fp32"]["rmse"],0.003)
        self.assertEqual(m["saturated_outputs"],0)
