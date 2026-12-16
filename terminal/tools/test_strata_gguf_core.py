"""tools/test_strata_gguf_core.py - strata_gguf_core (type tables, value packing, typed adders) against the format spec and, while strata_gguf.py
still has its own versions, against the current module as a black box.

    python -m unittest tools.test_strata_gguf_core -v

The black-box comparison calls the current strata_gguf.GGUFWriter (its _pack_val, its add_* methods) and compares answers and exceptions; once
strata_gguf imports the core names these comparisons hold trivially and can stay.
"""
import itertools
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import strata_gguf as SG  # noqa: E402
import strata_gguf_core as C  # noqa: E402

# FORMAT-SPEC Part II section 11 (the numbers a file holds)
SPEC_IDS = dict(F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, IQ2_XXS=16,
                IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23, I8=24, I16=25, I32=26, I64=27, F64=28, IQ1_M=29, BF16=30,
                TQ1_0=34, TQ2_0=35, MXFP4=39, NVFP4=40, Q1_0=41, Q2_0=42, PTQ1_0=143, TQ2_T=144, TQK6=145, TQK7=146, TQP5=147, TQP6=148, TQP7=149)
SPEC_VALUE_TYPES = dict(UINT8=0, INT8=1, UINT16=2, INT16=3, UINT32=4, INT32=5, FLOAT32=6, BOOL=7, STRING=8, ARRAY=9, UINT64=10, INT64=11, FLOAT64=12)
SPEC_SIZES = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8), "Q4_0": (32, 18),
              "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36), "Q2_K": (256, 84), "Q3_K": (256, 110),
              "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
              "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ1_S": (256, 50), "IQ1_M": (256, 56), "IQ4_NL": (32, 18),
              "IQ4_XS": (256, 136), "TQ1_0": (256, 54), "TQ2_0": (256, 66), "MXFP4": (32, 17), "NVFP4": (64, 36), "Q1_0": (128, 18), "Q2_0": (64, 18),
              "PTQ1_0": (128, 28), "TQ2_T": (128, 34), "TQK6": (128, 26), "TQK7": (128, 30), "TQP5": (128, 42), "TQP6": (128, 50), "TQP7": (128, 58)}


def outcome(fn, *a, **k):
    try:
        return ("ok", fn(*a, **k))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e).__name__, str(e))


class Tables(unittest.TestCase):
    def test_quantization_type_ids_are_the_spec(self):
        self.assertEqual({m.name: m.value for m in C.GGMLQuantizationType}, SPEC_IDS)
        self.assertEqual(len(C.GGMLQuantizationType), 42)

    def test_value_types_are_the_spec(self):
        self.assertEqual({m.name: m.value for m in C.GGUFValueType}, SPEC_VALUE_TYPES)

    def test_block_sizes_are_the_spec(self):
        self.assertEqual({t.name: v for t, v in C.GGML_QUANT_SIZES.items()}, SPEC_SIZES)
        self.assertEqual(set(C.GGML_QUANT_SIZES), set(C.GGMLQuantizationType))

    def test_same_as_the_current_module(self):
        self.assertEqual({m.name: m.value for m in C.GGMLQuantizationType}, {m.name: m.value for m in SG.GGMLQuantizationType})
        self.assertEqual({t.name: v for t, v in C.GGML_QUANT_SIZES.items()}, {t.name: v for t, v in SG.GGML_QUANT_SIZES.items()})
        self.assertEqual({m.name: m.value for m in C.GGUFValueType}, {m.name: m.value for m in SG.GGUFValueType})

    def test_get_type(self):
        vals = [True, False, 0, -5, 2 ** 40, 1.5, 0.0, "x", "", b"x", bytearray(b"x"), [1], [], (1,), None, {}, np.int64(1), np.float32(1.0), np.bool_(True), 1 + 2j]
        for v in vals:
            a = outcome(C.GGUFValueType.get_type, v)
            b = outcome(SG.GGUFValueType.get_type, v)
            # compare the type by name (the enums are different classes until strata_gguf imports the core)
            norm = lambda o: (o[0], o[1].name if o[0] == "ok" else o[1:])  # noqa: E731
            self.assertEqual(norm(a), norm(b), repr(v))
        self.assertIs(C.GGUFValueType.get_type(True), C.GGUFValueType.BOOL)
        self.assertIs(C.GGUFValueType.get_type(7), C.GGUFValueType.INT32)
        self.assertIs(C.GGUFValueType.get_type(7.0), C.GGUFValueType.FLOAT32)
        with self.assertRaises(ValueError) as cm:
            C.GGUFValueType.get_type((1, 2))
        self.assertEqual(str(cm.exception), "Unknown type: <class 'tuple'>")

    def test_shape_helpers(self):
        shapes = [(256,), (4, 256), (2, 3, 512), (32,), (64, 96), (7,), (4, 100), (128, 18), (2, 2, 36)]
        for qt in C.GGMLQuantizationType:
            sq = SG.GGMLQuantizationType[qt.name]
            for sh in shapes:
                a = outcome(C.quant_shape_to_byte_shape, sh, qt)
                b = outcome(SG.quant_shape_to_byte_shape, sh, sq)
                self.assertEqual(a[0], b[0], (qt.name, sh))
                if a[0] == "ok":
                    self.assertEqual(a[1], b[1], (qt.name, sh))
                else:
                    self.assertEqual(a[1], "ValueError")
                a = outcome(C.quant_shape_from_byte_shape, sh, qt)
                b = outcome(SG.quant_shape_from_byte_shape, sh, sq)
                self.assertEqual(a[0], b[0], (qt.name, sh))
                if a[0] == "ok":
                    self.assertEqual(a[1], b[1], (qt.name, sh))
                else:
                    self.assertEqual(a[1], "ValueError")
        q = C.GGMLQuantizationType.Q4_K
        self.assertEqual(C.quant_shape_to_byte_shape((3, 512), q), (3, 288))
        self.assertEqual(C.quant_shape_from_byte_shape((3, 288), q), (3, 512))
        with self.assertRaises(ValueError):
            C.quant_shape_to_byte_shape((3, 100), q)
        with self.assertRaises(ValueError):
            C.quant_shape_from_byte_shape((3, 100), q)


def writer(tmp):
    return SG.GGUFWriter(os.path.join(tmp, "w.gguf"), "llama")


def cases():
    T = C.GGUFValueType
    big = list(range(1000))
    yield from [
        (3, T.UINT8), (-3, T.INT8), (65535, T.UINT16), (-2, T.INT16), (4000000000, T.UINT32), (-7, T.INT32), (1.5, T.FLOAT32), (2 ** 63, T.UINT64),
        (-2 ** 62, T.INT64), (1.0 / 3.0, T.FLOAT64), (True, T.BOOL), (False, T.BOOL),
        ("héllo ✓", T.STRING), (b"raw\x00bytes", T.STRING), ("", T.STRING),
        ([1, 2, 3], T.ARRAY), ([1.5, 2.5], T.ARRAY), (["a", "bé", ""], T.ARRAY), ([True, False, True], T.ARRAY), ([[1, 2], [3]], T.ARRAY),
        ([["a"], ["b", "c"]], T.ARRAY), (b"abc", T.ARRAY), (big, T.ARRAY), ([b"x", "y"], T.ARRAY), ([[1.5], [2.5, 3.5]], T.ARRAY),
        ([], T.ARRAY), ([1, "a"], T.ARRAY), ([1, 2.0], T.ARRAY), ([True, 1], T.ARRAY), ((1, 2), T.ARRAY), ("abc", T.ARRAY), (5, T.ARRAY), (None, T.ARRAY),
        (np.arange(4), T.ARRAY), ([[1], 2], T.ARRAY), ([[]], T.ARRAY),
    ]
    for sub in (T.UINT8, T.INT32, T.UINT32, T.FLOAT32, T.INT64):
        yield [1, 2, 3], T.ARRAY, sub
        yield (1, 2, 3), T.ARRAY, sub
    yield ["a", "b"], T.ARRAY, T.STRING
    yield [1, "a"], T.ARRAY, T.INT32


class Packing(unittest.TestCase):
    def test_against_the_current_writer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            w = writer(tmp)
            n = 0
            for case in cases():
                val, vt, *rest = case
                sub = rest[0] if rest else None
                for add in (True, False):
                    cvt = C.GGUFValueType(int(vt))
                    csub = None if sub is None else C.GGUFValueType(int(sub))
                    a = outcome(C.pack_value, val, cvt, add, sub_type=csub)
                    b = outcome(w._pack_val, val, SG.GGUFValueType(int(vt)), add, sub_type=None if sub is None else SG.GGUFValueType(int(sub)))
                    self.assertEqual(a, b, (val if not isinstance(val, list) or len(val) < 10 else "big list", vt.name, add, sub))
                    n += 1
            w.close()
        self.assertGreater(n, 80)

    def test_unknown_value_type(self):
        with self.assertRaises(ValueError) as cm:
            C.pack_value(1, 99, False)
        self.assertEqual(str(cm.exception), "Invalid GGUF metadata value type or value")

    def test_documented_bytes(self):
        T = C.GGUFValueType
        self.assertEqual(C.pack_value(5, T.UINT32, True), struct.pack("<II", 4, 5))
        self.assertEqual(C.pack_value("ab", T.STRING, False), struct.pack("<Q", 2) + b"ab")
        self.assertEqual(C.pack_value([1, 2], T.ARRAY, False), struct.pack("<IQii", 5, 2, 1, 2))
        self.assertEqual(C.pack_value(b"\x01\x02", T.ARRAY, True), struct.pack("<IIQ", 9, 0, 2) + b"\x01\x02")
        self.assertEqual(C.pack_value([[1], [2, 3]], T.ARRAY, False),
                         struct.pack("<IQ", 9, 2) + struct.pack("<IQi", 5, 1, 1) + struct.pack("<IQii", 5, 2, 2, 3))
        for bad, msg in (([], "Invalid GGUF metadata array. Empty array"), (7, "Invalid GGUF metadata array, expecting sequence"),
                         ([1, "a"], "All items in a GGUF array should be of the same type")):
            with self.assertRaises(ValueError) as cm:
                C.pack_value(bad, T.ARRAY, False)
            self.assertEqual(str(cm.exception), msg)


class Recorder(C.GGUFValueAdders):
    def __init__(self):
        self.calls = []

    def add_key_value(self, key, val, vtype, sub_type=None):
        self.calls.append((key, val, int(vtype), None if sub_type is None else int(sub_type)))


class Adders(unittest.TestCase):
    def test_adders_against_the_current_writer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            w = writer(tmp)
            calls = []
            w.add_key_value = lambda key, val, vtype, sub_type=None: calls.append((key, val, int(vtype), None if sub_type is None else int(sub_type)))
            r = Recorder()
            seq = [("add_uint8", 3), ("add_int8", -3), ("add_uint16", 9), ("add_int16", -9), ("add_uint32", 7), ("add_int32", -7), ("add_float32", 1.5),
                   ("add_uint64", 2 ** 40), ("add_int64", -2 ** 40), ("add_float64", 0.25), ("add_bool", True), ("add_bool", False), ("add_string", "x"),
                   ("add_string", ""), ("add_array", [1, 2]), ("add_array", []), ("add_array", ()), ("add_array", b"ab"), ("add_array", [[1], [2]])]
            for name, val in seq:
                getattr(w, name)("k.%s" % name, val)
                getattr(r, name)("k.%s" % name, val)
            w.close()
            self.assertEqual(r.calls, calls)
            self.assertEqual(len(calls), 16)   # the empty string and the two empty arrays are not written

    def test_a_file_written_through_the_core_is_byte_identical(self):
        class CoreWriter(SG.GGUFWriter):
            """the current writer with its value packing and typed adders replaced by the core's"""
            def _pack_val(self, val, vtype, add_vtype, sub_type=None):
                return C.pack_value(val, C.GGUFValueType(int(vtype)), add_vtype, None if sub_type is None else C.GGUFValueType(int(sub_type)))

        for name in [n for n in dir(C.GGUFValueAdders) if n.startswith("add_")]:
            def make(fn):
                def m(self, key, val):
                    return fn(self, key, val)
                return m
            setattr(CoreWriter, name, make(getattr(C.GGUFValueAdders, name)))

        def write(cls, path):
            w = cls(path, "llama")
            w.add_string("general.name", "unit")
            w.add_uint32("general.alignment", 32)
            w.add_uint8("a.u8", 255)
            w.add_int16("a.i16", -300)
            w.add_float32("a.f32", 0.5)
            w.add_float64("a.f64", 1e-9)
            w.add_bool("a.b", True)
            w.add_uint64("a.u64", 2 ** 50)
            w.add_array("a.ints", [1, 2, 3])
            w.add_array("a.floats", [0.5, -1.5])
            w.add_array("a.strs", ["a", "bb", "ccc"])
            w.add_array("a.nested", [[1, 2], [3]])
            w.add_array("a.bytes", b"\x00\x01\x02")
            w.add_string("a.empty", "")
            w.add_array("a.none", [])
            w.add_tensor("t0", np.arange(64, dtype=np.float32).reshape(8, 8))
            w.add_tensor("t1", np.ones((4, 4), dtype=np.float16))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pa, pb = os.path.join(tmp, "a.gguf"), os.path.join(tmp, "b.gguf")
            write(SG.GGUFWriter, pa)
            write(CoreWriter, pb)
            a, b = Path(pa).read_bytes(), Path(pb).read_bytes()
            self.assertEqual(len(a), len(b))
            self.assertEqual(a, b)
            self.assertGreater(len(a), 500)


if __name__ == "__main__":
    unittest.main()
