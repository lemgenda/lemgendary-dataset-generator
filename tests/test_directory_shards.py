"""Unit tests for directory_shards .data pack/unpack round-trip and safety."""

from __future__ import annotations

import tarfile
import tempfile
import unittest
from pathlib import Path

from utils.directory_shards import (
    MARKER_FILENAME,
    is_directory_shard_bundle,
    pack_directory_shards,
    unpack_directory_shards,
)


class TestDirectoryShards(unittest.TestCase):
    """Verify YOLO-style images/labels round-trip packing, unpacking, and traversal guard."""

    def test_pack_and_unpack_preserves_directory_tree(self) -> None:
        """Packing into .data shards and unpacking restores images/ and labels/ identically."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "LemGendizedYoloV8n"
            (src / "images" / "train").mkdir(parents=True)
            (src / "labels" / "train").mkdir(parents=True)
            (src / "images" / "val").mkdir(parents=True)
            (src / "labels" / "val").mkdir(parents=True)

            (src / "images" / "train" / "img1.jpg").write_bytes(b"JPEGDATA1" * 20)
            (src / "labels" / "train" / "img1.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
            (src / "images" / "val" / "img2.jpg").write_bytes(b"JPEGDATA2" * 20)
            (src / "labels" / "val" / "img2.txt").write_text(
                "1 0.3 0.4 0.1 0.1\n", encoding="utf-8"
            )

            packed = root / "packed"
            manifest = pack_directory_shards(src, packed, max_shard_bytes=200)
            self.assertTrue(is_directory_shard_bundle(packed))
            self.assertEqual(manifest["file_count"], 4)
            self.assertGreaterEqual(len(manifest["shards"]), 2)

            unpacked = root / "unpacked"
            res = unpack_directory_shards(packed, unpacked, remove_shards=True)
            self.assertEqual(res["unpacked_files"], 4)
            self.assertFalse((packed / MARKER_FILENAME).exists())
            self.assertEqual(
                (unpacked / "labels" / "train" / "img1.txt").read_text(encoding="utf-8"),
                "0 0.5 0.5 0.2 0.2\n",
            )
            self.assertEqual(
                (unpacked / "images" / "val" / "img2.jpg").read_bytes(),
                b"JPEGDATA2" * 20,
            )

    def test_rejects_path_traversal_member(self) -> None:
        """Malicious ../ archive members must raise ValueError."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bad_bundle"
            bundle.mkdir()
            bad_tar = bundle / "shard_0000.data"
            evil = root / "evil.txt"
            evil.write_text("bad", encoding="utf-8")
            with tarfile.open(bad_tar, "w") as tar:
                tar.add(evil, arcname="../escaped.txt")
            (bundle / MARKER_FILENAME).write_text(
                '{"directory_shards": true, "shards": ["shard_0000.data"]}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                unpack_directory_shards(bundle, root / "out")


if __name__ == "__main__":
    unittest.main()
