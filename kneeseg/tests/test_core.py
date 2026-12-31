import unittest
import numpy as np
from kneeseg.bone_rf import BoneClassifier
from kneeseg.features import compute_rsid_features

class TestBoneRF(unittest.TestCase):
    def test_initialization(self):
        rf = BoneClassifier(n_estimators=10, max_depth=5)
        self.assertEqual(rf.clf.n_estimators, 10)
        self.assertEqual(rf.clf.max_depth, 5)

    def test_extract_bone_features_shape(self):
        rf = BoneClassifier()
        # Create dummy 10x10x10 image
        img = np.random.rand(10, 10, 10).astype(np.float32)
        features = rf.extract_bone_features(img)
        
        # Expected features:
        # 1. Intensity (1)
        # 2. Smooth sigma=2 (1)
        # 3. Smooth sigma=4 (1)
        # 4. Z coords (1)
        # 5. Y coords (1)
        # 6. X coords (1)
        # 7. RSID (num_shifts=20) -> 20
        # Total: 6 + 20 = 26
        # Wait, RSID computes 20 features?
        # compute_rsid_features(num_shifts=20) returns features[..., 20]
        
        self.assertEqual(features.shape[0], 1000) # flattened pixels
        self.assertEqual(features.shape[1], 26)

    def test_train_execution(self):
        # Quick train test
        rf = BoneClassifier(n_estimators=2, max_depth=2, n_jobs=1)
        img = np.zeros((10, 10, 10), dtype=np.float32)
        lbl = np.zeros((10, 10, 10), dtype=np.uint8)
        lbl[2:5, 2:5, 2:5] = 1 # Femur
        lbl[6:8, 2:5, 2:5] = 3 # Tibia
        
        # Train
        rf.train([img], [lbl], subsample=100)
        
        # Predict
        pred, prob = rf.predict(img)
        self.assertEqual(pred.shape, (10, 10, 10))
        self.assertEqual(prob.shape, (10, 10, 10, 3)) # Bg, Femur, Tibia

class TestFeatures(unittest.TestCase):
    def test_rsid_shape(self):
        img = np.random.rand(20, 20, 20).astype(np.float32)
        rsid = compute_rsid_features(img, num_shifts=5, max_shift=5)
        self.assertEqual(rsid.shape, (20, 20, 20, 5))

    def test_mask_handling(self):
        from kneeseg.features import compute_signed_distance_transforms, extract_features
        img = np.random.RandomState(0).rand(12, 12, 12).astype(np.float32)
        bone_masks = {
            'femur': np.zeros_like(img, dtype=np.uint8),
            'tibia': np.zeros_like(img, dtype=np.uint8),
        }
        bone_masks['femur'][2:5, 2:5, 2:5] = 1
        bone_masks['tibia'][7:10, 2:5, 2:5] = 1
        dts = compute_signed_distance_transforms(bone_masks)
        mask_3d = np.zeros(img.shape, dtype=bool)
        mask_3d[3:8, 3:8, 3:8] = True
        feats_3d = extract_features(img, dts, mask=mask_3d, r_shifts=5)
        feats_1d = extract_features(img, dts, mask=mask_3d.flatten(), r_shifts=5)
        self.assertEqual(feats_3d.shape, feats_1d.shape)
        self.assertEqual(feats_3d.shape[0], int(mask_3d.sum()))
        np.testing.assert_allclose(feats_3d, feats_1d, atol=1e-5)

    def test_registration_invalid_method_and_rw_masks(self):
        from kneeseg.registration import register_points
        from kneeseg.random_walker import cart_refinement_with_priors
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            register_points(pts, pts, method='unknown_method')

        img = np.zeros((10, 10, 10), dtype=np.float32)
        img[2:8, 2:8, 2:8] = 1.0
        probs = np.zeros((2, 10, 10, 10), dtype=np.float32)
        probs[0] = 0.95
        probs[0, 3:7, 3:7, 3:7] = 0.02
        probs[1, 3:7, 3:7, 3:7] = 0.98
        bone = np.zeros((10, 10, 10), dtype=np.uint8)
        bone[3:5, 3:7, 3:7] = 1
        refined = cart_refinement_with_priors(img, probs, masks={'femur': bone}, beta=130)
        self.assertEqual(refined.shape, img.shape)
        self.assertEqual(int(np.sum(refined[bone > 0])), 0)

if __name__ == '__main__':
    unittest.main()
