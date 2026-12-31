import os
import tempfile
import unittest
import numpy as np
from kneeseg.io import save_volume, load_volume

class TestIO(unittest.TestCase):
    def test_mhd_io(self):
        data = np.random.randint(0, 1000, (10, 12, 14), dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'nested', 'test_image.mhd')
            meta = {'spacing': (1.5, 0.4, 0.4)} # (sz, sy, sx)
            save_volume(data, path, meta)
            loaded_data, spacing = load_volume(path, return_spacing=True)
            self.assertTrue(np.array_equal(data, loaded_data))
            np.testing.assert_array_almost_equal(spacing, (1.5, 0.4, 0.4))

    def test_hdr_io_anisotropic_roundtrip(self):
        # Verify (Z, Y, X) data and (sz, sy, sx) spacing round-trip consistently for .hdr/.img
        data = np.arange(8 * 10 * 12, dtype=np.int16).reshape((8, 10, 12))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'nested', 'test_oai.hdr')
            meta = {'spacing': (1.5, 0.4, 0.5), 'bit_num': 16}
            save_volume(data, path, meta)
            loaded_data, spacing = load_volume(path, return_spacing=True)
            self.assertEqual(loaded_data.shape, data.shape)
            self.assertTrue(np.array_equal(data, loaded_data))
            np.testing.assert_array_almost_equal(spacing, (1.5, 0.4, 0.5))

if __name__ == '__main__':
    unittest.main()
