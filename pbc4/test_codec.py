import struct
import unittest

import numpy as np

from pbc4.codec import (HEADER, PACKET, decode, encode, forward_level,
                        inverse_level, packet_ends, pack, unpack)


class TestCodec(unittest.TestCase):
    def test_lifting(self):
        rng = np.random.default_rng(42)
        for h,w in ((1,1),(1,17),(17,1),(2,2),(4,7),(7,4),(31,33),(64,64)):
            orig = rng.integers(-1000,1001,(h,w),dtype=np.int32)
            x = orig.copy()
            forward_level(x,h,w)
            inverse_level(x,h,w)
            np.testing.assert_array_equal(x,orig)

    def test_entropy(self):
        rng = np.random.default_rng(83)
        for q in (np.zeros(1,np.int16),np.zeros(100_000,np.int16),
                  rng.integers(-127,128,3000,dtype=np.int16),
                  rng.integers(-32767,32768,1234,dtype=np.int16),
                  np.array([0,0,1,-1,32767,-32767,0],np.int16)):
            mode,data = pack(q)
            np.testing.assert_array_equal(unpack(mode,data,len(q)),q)

    def test_full_roundtrip(self):
        rng = np.random.default_rng(85)
        for h,w in ((1,1),(1,17),(17,1),(3,3),(15,18),(64,63),(129,257)):
            a = rng.integers(0,256,(h,w,3),dtype=np.uint8)
            for color in (False,True):
                for levels in (0,1,6):
                    data = encode(a,1,levels,color=color)
                    np.testing.assert_array_equal(decode(data),a)
                    self.assertEqual(encode(a,1,levels,color=color),data)

    def test_progressive(self):
        rng = np.random.default_rng(84)
        a = rng.integers(0,256,(73,81,3),dtype=np.uint8)
        data = encode(a,8,4)
        ends = list(packet_ends(data))
        self.assertGreater(len(ends),3)
        base = encode(a,8,4,base_only=True)
        self.assertEqual(base,data[:ends[2]])
        for end in ends[2:]:
            b = decode(data[:end])
            self.assertEqual(b.shape,a.shape)
        np.testing.assert_array_equal(decode(data[:ends[3]+1],prefix=True),decode(data[:ends[3]]))

    def test_bad_streams(self):
        a = np.arange(32*32*3,dtype=np.uint8).reshape((32,32,3))
        data = encode(a,1,3)
        _,w,h,l,c = HEADER.unpack_from(data)
        invalid = [b"",data[:5],data[:-1],data[:HEADER.size],
                   HEADER.pack(b"bad!",w,h,l,c)+data[HEADER.size:],
                   HEADER.pack(b"P4L1",2**31,2**31,6,c),
                   HEADER.pack(b"P4L1",w,h,9,c),
                   HEADER.pack(b"P4L1",w,h,l,3),
                   data[:HEADER.size]+PACKET.pack(0,0,0,1)+b"x",
                   data[:HEADER.size]+PACKET.pack(1,1,0,1)+b"x",
                   data[:HEADER.size]+PACKET.pack(0,1,7,1)+b"x"]
        for item in invalid:
            with self.assertRaises(ValueError):
                decode(item)


if __name__ == "__main__":
    unittest.main()
