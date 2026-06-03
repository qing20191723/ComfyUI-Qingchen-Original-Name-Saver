from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = PACKAGE_DIR / "src" / "nodes.py"
INIT_PATH = PACKAGE_DIR / "__init__.py"


def load_module():
    spec = importlib.util.spec_from_file_location("original_name_saver_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class OriginalNameSaverTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_source_files(self, names: list[str]) -> Path:
        source = self.root / "source"
        source.mkdir()
        for name in names:
            (source / name).write_bytes(b"placeholder")
        return source

    def test_natural_sort_source_images(self):
        source = self.make_source_files(["10.jpg", "2.jpg", "1.jpg", "note.txt"])
        files = self.module.list_source_images(source)
        self.assertEqual([path.name for path in files], ["1.jpg", "2.jpg", "10.jpg"])

    def test_skip_first_interval_and_zero_based_index(self):
        pos = self.module.source_position_for_index(index=2, skip_first=1, interval=3, index_base="0-based")
        self.assertEqual(pos, 7)

    def test_one_based_index(self):
        pos = self.module.source_position_for_index(index=2, skip_first=0, interval=1, index_base="1-based")
        self.assertEqual(pos, 1)

    def test_suffix_collision_policy(self):
        output = self.root / "output"
        output.mkdir()
        (output / "photo.png").write_bytes(b"old")
        destination = self.module.next_destination(output, "photo", ".png", "suffix")
        self.assertEqual(destination.name, "photo_002.png")
        destination.write_bytes(b"old")
        destination = self.module.next_destination(output, "photo", ".png", "suffix")
        self.assertEqual(destination.name, "photo_003.png")

    def test_output_subfolder_rejects_path_traversal(self):
        with self.assertRaises(ValueError):
            self.module.safe_output_directory(self.root / "output", "../bad")
        with self.assertRaises(ValueError):
            self.module.safe_output_directory(self.root / "output", "ok/../bad")

    def test_output_subfolder_sanitizes_windows_invalid_chars(self):
        directory = self.module.safe_output_directory(self.root / "output", "job:one/CON")
        self.assertEqual(directory.parts[-2:], ("job_one", "CON_file"))

    def test_node_saves_using_original_name_and_suffix_on_rerun(self):
        source = self.make_source_files(["1.jpg", "2.jpg", "10.jpg"])
        output = self.root / "output"
        self.module.folder_paths = SimpleNamespace(get_output_directory=lambda: str(output))

        node = self.module.SaveImageAsOriginalName()
        image = np.zeros((1, 2, 2, 3), dtype=np.float32)

        result = node.save_images(
            image,
            source_folder=str(source),
            index=1,
            output_subfolder="named",
            output_format="png",
            collision_policy="suffix",
        )
        self.assertTrue((output / "named" / "2.png").exists())
        self.assertEqual(result["ui"]["images"][0]["filename"], "2.png")

        result = node.save_images(
            image,
            source_folder=str(source),
            index=1,
            output_subfolder="named",
            output_format="png",
            collision_policy="suffix",
        )
        self.assertTrue((output / "named" / "2_002.png").exists())
        self.assertEqual(result["ui"]["images"][0]["filename"], "2_002.png")

    def test_package_exports_node_mappings(self):
        spec = importlib.util.spec_from_file_location(
            "comfyui_original_name_saver_under_test",
            INIT_PATH,
            submodule_search_locations=[str(PACKAGE_DIR)],
        )
        package = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)

        self.assertIn("QingchenSaveImageAsOriginalName", package.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            package.NODE_DISPLAY_NAME_MAPPINGS["QingchenSaveImageAsOriginalName"],
            "清尘：按原图名保存图像",
        )

    def test_package_loads_with_comfyui_style_folder_name(self):
        spec = importlib.util.spec_from_file_location(
            "ComfyUI-Qingchen-Original-Name-Saver",
            INIT_PATH,
            submodule_search_locations=[str(PACKAGE_DIR)],
        )
        package = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)

        self.assertIn("QingchenSaveImageAsOriginalName", package.NODE_CLASS_MAPPINGS)


if __name__ == "__main__":
    unittest.main()
