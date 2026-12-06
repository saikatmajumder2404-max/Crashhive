"""
Unit tests for CrashHive components.
"""
import os
import sys
import unittest
import numpy as np
from PIL import Image

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Config.settings import Settings
from Helper.pipelineModule.pipelineContext import PipelineContext
from Utils import visionUtils as vision_utils, fileUtils as file_utils
from Helper.verdictModule import verdictHelper as verdict_service
from Helper.detectionModule import yoloSamHelper as damage_service


class TestSettings(unittest.TestCase):
    def test_default_settings(self):
        s = Settings()
        self.assertEqual(s.vehicle, "truck")
        self.assertIn("windshield", s.parts)
        self.assertEqual(s.dtype, "bfloat16")
        self.assertGreater(s.cpu_threads, 0)

    def test_sedan_parts(self):
        s = Settings(vehicle="sedan")
        self.assertIn("hood", s.parts)
        self.assertIn("trunk lid", s.parts)


class TestVisionUtils(unittest.TestCase):
    def test_shrink_image(self):
        img = Image.new("RGB", (1000, 500))
        shrunk = vision_utils.shrink_image(img, 200)
        self.assertLessEqual(max(shrunk.size), 200)

    def test_compute_iou(self):
        box1 = (0, 0, 10, 10)
        box2 = (0, 0, 10, 10)
        self.assertAlmostEqual(vision_utils.compute_iou(box1, box2), 1.0)

        box3 = (10, 10, 20, 20)
        self.assertEqual(vision_utils.compute_iou(box1, box3), 0.0)

        box4 = (5, 0, 15, 10)
        # Inter = 5 * 10 = 50, Union = 100 + 100 - 50 = 150 -> 1/3
        self.assertAlmostEqual(vision_utils.compute_iou(box1, box4), 50 / 150)

    def test_match_part(self):
        parts = ["front bumper", "hood", "cab door"]
        self.assertEqual(vision_utils.match_part("front bumper", parts), "front bumper")
        self.assertEqual(vision_utils.match_part("bumper", parts), "front bumper")
        self.assertEqual(vision_utils.match_part("door", parts), "cab door")


class TestVerdictService(unittest.TestCase):
    def test_quorum_verdict_damaged(self):
        parts = ["cab door", "front bumper"]
        material = {"cab door": "paint", "front bumper": "paint"}
        labels = {"paint": ["intact", "scratched", "dented", "crumpled or deformed", "reflection, glare or dirt only"]}
        
        records = [
            {
                "view": 1, "part": "cab door", "margin": 0.5, "yolo": (0.3, 0.8, "dent"),
                "probs": [0.0, 0.0, 0.8, 0.2, 0.0], "final": "damage"
            },
            {
                "view": 2, "part": "front bumper", "margin": 0.8, "yolo": (0.0, 0.0, None),
                "probs": [0.9, 0.0, 0.0, 0.0, 0.1], "final": "intact"
            }
        ]
        
        verdicts = verdict_service.compute_quorum_verdicts(records, parts, material, labels)
        self.assertEqual(verdicts["cab door"]["status"], "DAMAGED")
        self.assertEqual(verdicts["cab door"]["type"], "dented")
        self.assertEqual(verdicts["front bumper"]["status"], "no damage flagged")


class TestDamageService(unittest.TestCase):
    def test_support(self):
        box = (10, 10, 50, 50)
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:50, 10:50] = True
        dmgs = [(1, 0.85, "dent", mask, [10, 10, 50, 50])]
        mat = "paint"
        expect = {"paint": {"dent", "scratch", "crack"}}

        frac, conf, cls, best_id = damage_service.support(box, dmgs, mat, expect)
        self.assertAlmostEqual(frac, 1.0)
        self.assertEqual(conf, 0.85)
        self.assertEqual(cls, "dent")
        self.assertEqual(best_id, 1)


class TestFileUtils(unittest.TestCase):
    def test_load_images_from_bytes(self):
        import io
        buf = io.BytesIO()
        Image.new("RGB", (2000, 1000)).save(buf, format="PNG")
        imgs, names = file_utils.load_images_from_bytes([("dir/car.png", buf.getvalue())])
        self.assertEqual(names, ["car.png"])
        self.assertEqual(len(imgs), 1)
        self.assertLessEqual(max(imgs[0].size), 1024)

    def test_load_images_from_bytes_invalid(self):
        with self.assertRaises(ValueError):
            file_utils.load_images_from_bytes([("bad.png", b"not-image")])


if __name__ == "__main__":
    unittest.main()
