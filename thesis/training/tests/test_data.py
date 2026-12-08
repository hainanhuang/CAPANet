import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
import torch

from thesis.training.data import (center_reference_manifest, center_references, discover_pairs,
                                 load_manifest, load_pair, sample_batch, write_manifest)


class PairedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.hr = self.root / "HR"
        self.lr = self.root / "LR"
        self.hr.mkdir()
        self.lr.mkdir()
        self._pair("a", 9)
        self._pair("b", 47)

    def tearDown(self):
        self.temp.cleanup()

    def _pair(self, name, offset):
        y, x = np.indices((5, 7))
        low = np.stack(((x+offset) % 256, (y*5+offset) % 256,
                        (x+y*7+offset) % 256), axis=-1).astype(np.uint8)
        high = low.repeat(2, 0).repeat(2, 1)
        Image.fromarray(low).save(self.lr / f"{name}x2.png")
        Image.fromarray(high).save(self.hr / f"{name}.png")

    def _manifest(self):
        rows = discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2", self.root)
        path = self.root / "pairs.csv"
        write_manifest(rows, path)
        return load_manifest(path), path

    def test_discovery_identity_and_relocation(self):
        manifest, path = self._manifest()
        self.assertEqual(len(manifest.records), 2)
        self.assertNotIn(b"\r", path.read_bytes())
        relocated = self.root / "relocated"
        relocated.mkdir()
        shutil.copytree(self.hr, relocated / "HR")
        shutil.copytree(self.lr, relocated / "LR")
        shutil.copy(path, relocated / "pairs.csv")
        other = load_manifest(relocated / "pairs.csv")
        self.assertEqual(manifest.sha256, other.sha256)
        self.assertNotEqual(manifest.records[0]["lr_path"], other.records[0]["lr_path"])
        with self.assertRaisesRegex(ValueError, "no val"):
            manifest.select("validation")

    def test_sampling_pair_alignment_and_global_rng_isolation(self):
        manifest, _ = self._manifest()
        global_before = torch.get_rng_state().clone()
        generator = torch.Generator().manual_seed(192)
        low, high, metadata = sample_batch(manifest.records, 32, 3, 2, generator)
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))
        self.assertEqual(low.shape, (32, 3, 3, 3))
        self.assertTrue(torch.equal(high, low.repeat_interleave(2, -2).repeat_interleave(2, -1)))
        self.assertEqual({m["image_id"] for m in metadata}, {"a", "b"})
        self.assertTrue(any(m["hflip"] for m in metadata))
        self.assertGreater(len({m["rot90"] for m in metadata}), 1)

    def test_generator_resume_and_microbatch_partition(self):
        manifest, _ = self._manifest()
        full_generator = torch.Generator().manual_seed(834)
        split_generator = torch.Generator().manual_seed(834)
        full = sample_batch(manifest.records, 7, 4, 2, full_generator)
        left = sample_batch(manifest.records, 3, 4, 2, split_generator)
        state = split_generator.get_state()
        restored = torch.Generator().set_state(state)
        right = sample_batch(manifest.records, 4, 4, 2, restored)
        self.assertTrue(torch.equal(full[0], torch.cat([left[0], right[0]])))
        self.assertTrue(torch.equal(full[1], torch.cat([left[1], right[1]])))
        self.assertEqual(full[2], left[2]+right[2])
        self.assertTrue(torch.equal(full_generator.get_state(), restored.get_state()))

    def test_centers_train_only_sorted_unaugmented(self):
        manifest, _ = self._manifest()
        rows = list(reversed(manifest.records))
        refs = center_references(rows, 32, 3, 2)
        meta = center_reference_manifest(rows, 32, 3, 2)
        self.assertEqual(len(refs), 2)
        self.assertIn("fixture/a/", refs[0][0])
        low, _ = load_pair(manifest.records[0])
        self.assertTrue(torch.equal(refs[0][1], low[:, 1:4, 2:5].unsqueeze(0)))
        self.assertEqual((meta[0]["lr_top"], meta[0]["lr_left"]), (1, 2))
        with self.assertRaisesRegex(ValueError, "train-only"):
            center_references([dict(rows[0], split="val")], 1, 3, 2)

    def test_leakage_detects_reencoded_renamed_copy(self):
        manifest, _ = self._manifest()
        row = dict(manifest.records[0], image_id="renamed", split="val", dataset_id="other")
        copied = self.root / "reencoded.png"
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("description", "same pixels, different bytes")
        with Image.open(row["hr_path"]) as image:
            image.save(copied, pnginfo=metadata)
        row["hr_path"] = str(copied)
        row.pop("hr_sha256")
        path = self.root / "leak.csv"
        write_manifest(manifest.records + [row], path)
        with self.assertRaisesRegex(ValueError, "cross-split HR content"):
            load_manifest(path)

    def test_duplicate_identity_and_hash_mismatch(self):
        manifest, _ = self._manifest()
        path = self.root / "bad.csv"
        write_manifest(manifest.records + [manifest.records[0]], path)
        with self.assertRaisesRegex(ValueError, "duplicate pair"):
            load_manifest(path)
        write_manifest([dict(manifest.records[0], lr_sha256="0"*64)], path)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_manifest(path)
        measured = load_manifest(path, verify_hashes=False)
        self.assertEqual(measured.records[0]["lr_sha256"], manifest.records[0]["lr_sha256"])

    def test_bad_pair_mode_extra_missing_and_duplicate_stem(self):
        Image.fromarray(np.zeros((10, 13, 3), dtype=np.uint8)).save(self.hr / "a.png")
        with self.assertRaisesRegex(ValueError, "dimensions do not align"):
            discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2")
        self._pair("a", 9)
        Image.fromarray(np.zeros((5, 7), dtype=np.uint8)).save(self.lr / "ax2.png")
        with self.assertRaisesRegex(ValueError, "8-bit RGB"):
            discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2")
        self._pair("a", 9)
        shutil.copy(self.lr / "ax2.png", self.lr / "extra.png")
        with self.assertRaisesRegex(ValueError, "extra LR"):
            discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2")
        (self.lr / "extra.png").unlink()
        (self.lr / "bx2.png").unlink()
        with self.assertRaisesRegex(ValueError, "missing LR"):
            discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2")
        self._pair("b", 47)
        with Image.open(self.hr / "a.png") as image:
            image.save(self.hr / "a.bmp")
        with self.assertRaisesRegex(ValueError, "duplicate image stem"):
            discover_pairs(self.hr, self.lr, "fixture", "train", 2, "x2")

    def test_changed_file_and_invalid_sampler_requests(self):
        manifest, _ = self._manifest()
        generator = torch.Generator().manual_seed(4)
        with self.assertRaisesRegex(ValueError, "smaller than"):
            sample_batch(manifest.records, 1, 8, 2, generator)
        with self.assertRaisesRegex(ValueError, "requested scale"):
            sample_batch(manifest.records, 1, 3, 3, generator)
        with self.assertRaisesRegex(ValueError, "train-only"):
            sample_batch([dict(manifest.records[0], split="test")], 1, 3, 2, generator)
        self._pair("a", 93)
        with self.assertRaisesRegex(ValueError, "changed after"):
            load_pair(manifest.records[0])


if __name__ == "__main__":
    unittest.main()
