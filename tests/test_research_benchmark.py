import hashlib
import io
import json
import threading
import unittest
from pathlib import Path
from email import policy
from email.parser import BytesParser

import numpy as np
from PIL import Image
from fastapi import HTTPException

import server
import pbc3_benchmark as benchmark
from pbc4_experimental import registry


def multipart(response):
    assert response.status_code == 200
    msg = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: "+response.headers["content-type"].encode()+b"\r\nMIME-Version: 1.0\r\n\r\n"+response.body)
    return {p.get_param("name",header="Content-Disposition"):p.get_payload(decode=True) for p in msg.iter_parts()}


class ResearchBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.event=threading.Event()
        y,x=np.indices((96,128))
        cls.rgb=np.stack([(x*3+y*2)%256,((x-y)**2)%256,(x*y)%256],axis=-1).astype(np.uint8)
        f=io.BytesIO()
        Image.fromarray(cls.rgb).save(f,format="PNG")
        cls.source=f.getvalue()

    def test_isolation_and_jobs(self):
        self.assertTrue(set(registry.POLICIES).isdisjoint(benchmark.CODECS))
        self.assertTrue(all(c not in registry.POLICIES for c,_,_ in server.benchmark_jobs()["jobs"]))
        with self.assertRaises(HTTPException):server.benchmark_jobs("PBC4A")
        with self.assertRaises(HTTPException):server.research_jobs("invalid")
        for extended in (False,True):
            jobs=server.research_jobs("PBC3,JPEG,"+",".join(registry.POLICIES),extended)["jobs"]
            actual=[v for c,v,_ in jobs if c==registry.CURRENT]
            self.assertEqual(actual,list(registry.PRESETS+(registry.EXTENDED if extended else ())))
            self.assertNotIn("extreme",actual)
        self.assertEqual(registry.targets(dict(compression=500,balanced=400,quality=700,high_quality=900))["balanced"],500)

    def test_roundtrip_and_reconstruction(self):
        prepared=server._research_prepare(self.event,self.source,list(registry.POLICIES))
        targets=prepared["targets"]
        self.assertEqual(set(targets),set(registry.PRESETS+registry.EXTENDED))
        self.assertTrue(all(n>=targets["compression"] for n in targets.values()))
        for codec in registry.POLICIES:
            with self.subTest(codec=codec):
                row=server._research_point(self.event,self.source,codec,"compression")
                self.assertEqual(row["target_bytes"],targets["compression"])
                self.assertLessEqual(row["bytes"],row["target_bytes"])
                self.assertGreater(row["encode_seconds"],0);self.assertGreater(row["decode_seconds"],0)
                parts=multipart(server._research_reconstruct(self.event,self.source,codec,"compression"))
                meta=json.loads(parts["metadata"])
                self.assertEqual(meta["stream_sha256"],row["stream_sha256"])
                self.assertEqual(meta["mse"],row["mse"])
                self.assertEqual(Image.open(io.BytesIO(parts["preview"])).size,(128,96))
        with self.assertRaises(HTTPException):server._research_point(self.event,self.source,registry.CURRENT,"extreme")
        a=server._research_point(self.event,self.source,"JPEG","q30")
        b=server._benchmark_point(self.event,self.source,"JPEG","q30")
        self.assertEqual(a["mse"],b["mse"]);self.assertEqual(a["bpp"],b["bpp"])

    def test_archive(self):
        catalog=server.research_catalog()
        self.assertEqual(catalog["current"],registry.CURRENT)
        for name in catalog["archive_images"]:
            d=server.research_archive(name)
            keys=[(r["codec"],r["variant"]) for r in d["rows"]]
            self.assertEqual(len(keys),len(set(keys)))
            self.assertTrue(all(r["variant"]!="extreme" for r in d["rows"]))
            self.assertTrue(all(r["rgb_sha256"] and r["stream_sha256"] for r in d["rows"]))
        for codec,variant in [(registry.CURRENT,"compression"),("PBC4_ROUTER","compression"),("PBC3","compression"),("JPEG","q20"),("AVIF","s6q80")]:
            parts=multipart(server._research_archive_reconstruct(self.event,"googlewiki.png",codec,variant))
            meta=json.loads(parts["metadata"]);self.assertTrue(meta["archive_pixels_verified"])
            self.assertEqual(hashlib.sha256(np.asarray(Image.open(io.BytesIO(parts["preview"])).convert("RGB")).tobytes()).hexdigest(),meta["rgb_sha256"])
        parts=multipart(server._research_archive_reconstruct(self.event,"monkey.png","JPEG","q20-fresh"))
        self.assertTrue(json.loads(parts["metadata"])["archive_pixels_verified"])


if __name__=="__main__":
    unittest.main()
