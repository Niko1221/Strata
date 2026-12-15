"""The Gyro sizes read pictures.  (The GGUF with tensor types llama.cpp does not know, TQK6 / TQK7, opening for its header is checked in
tools/vision/own/test_gguf_geometry.cpp, section 1b; the llama.cpp based test program for it was removed with third_party/strata-llama.)"""

import unittest


class VisionGgufMetaTest(unittest.TestCase):
    def test_the_gyro_sizes_read_pictures(self):
        import setup
        for model in ("Gyro-S", "Gyro-M"):
            self.assertIs(setup.MODELS[model].get("vision"), True)
        self.assertIs(setup.FAMILIES["gyro"].get("vision"), True)


if __name__ == "__main__":
    unittest.main()
