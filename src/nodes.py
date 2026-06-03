from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

try:
    import folder_paths
except ImportError:  # 方便在 ComfyUI 外运行单元测试。
    folder_paths = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def natural_key(value: str) -> list[object]:
    parts = re.split(r"(\d+)", value.casefold())
    return [int(part) if part.isdigit() else part for part in parts]


def list_source_images(source_folder: str | Path) -> list[Path]:
    folder = Path(str(source_folder)).expanduser()
    if not folder.exists():
        raise FileNotFoundError(f"source_folder 不存在：{folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"source_folder 不是文件夹：{folder}")

    files = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda path: natural_key(path.name))
    if not files:
        raise FileNotFoundError(f"source_folder 中没有找到支持的图片文件：{folder}")
    return files


def normalized_loop_index(index: int, index_base: str) -> int:
    index = int(index)
    if index_base == "1-based":
        index -= 1
    if index < 0:
        raise ValueError(f"归一化后的索引必须 >= 0，当前为 {index}。")
    return index


def source_position_for_index(index: int, skip_first: int, interval: int, index_base: str) -> int:
    skip_first = int(skip_first)
    interval = int(interval)
    if skip_first < 0:
        raise ValueError("skip_first 必须 >= 0。")
    if interval < 1:
        raise ValueError("interval 必须 >= 1。")
    return skip_first + normalized_loop_index(index, index_base) * interval


def sanitize_filename_part(value: str, fallback: str = "image") -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("_", str(value)).strip().strip(".")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        cleaned = fallback
    if cleaned.upper() in WINDOWS_RESERVED_NAMES:
        cleaned = f"{cleaned}_file"
    return cleaned


def sanitized_subfolder_parts(output_subfolder: str) -> list[str]:
    raw = str(output_subfolder or "").strip().replace("\\", "/")
    if not raw:
        return []
    if raw.startswith("/") or raw.startswith("//") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("output_subfolder 必须是相对于 ComfyUI 输出目录的路径。")

    parts: list[str] = []
    for part in raw.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            raise ValueError("output_subfolder 不能包含 '..'。")
        cleaned = sanitize_filename_part(part, fallback="")
        if not cleaned:
            raise ValueError("output_subfolder 包含无效路径片段。")
        parts.append(cleaned)
    return parts


def output_root() -> Path:
    if folder_paths is not None and hasattr(folder_paths, "get_output_directory"):
        return Path(folder_paths.get_output_directory())
    return Path.cwd() / "output"


def safe_output_directory(root: Path, output_subfolder: str) -> Path:
    root = Path(root).resolve()
    target = root
    for part in sanitized_subfolder_parts(output_subfolder):
        target = target / part
    resolved = target.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("解析后的输出路径超出了 ComfyUI 输出目录。") from exc
    return resolved


def extension_for_format(output_format: str) -> str:
    fmt = str(output_format).strip().lower().lstrip(".")
    if fmt == "jpeg":
        return ".jpg"
    if fmt not in {"png", "jpg", "webp"}:
        raise ValueError(f"不支持的 output_format：{output_format}")
    return f".{fmt}"


def next_destination(directory: Path, stem: str, extension: str, collision_policy: str) -> Path:
    directory = Path(directory)
    stem = sanitize_filename_part(stem)
    candidate = directory / f"{stem}{extension}"

    if collision_policy == "overwrite":
        return candidate
    if collision_policy == "error":
        if candidate.exists():
            raise FileExistsError(f"输出文件已存在：{candidate}")
        return candidate
    if collision_policy != "suffix":
        raise ValueError(f"不支持的 collision_policy：{collision_policy}")

    if not candidate.exists():
        return candidate
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter:03d}{extension}"
        if not candidate.exists():
            return candidate
        counter += 1


def iter_image_batch(images: object) -> Iterable[object]:
    if hasattr(images, "shape") and len(images.shape) == 3:
        yield images
        return
    for image in images:
        yield image


def tensor_to_pil(image: object) -> Image.Image:
    if hasattr(image, "detach"):
        image = image.detach()
    if hasattr(image, "cpu"):
        image = image.cpu()
    if hasattr(image, "numpy"):
        array = image.numpy()
    else:
        array = np.asarray(image)

    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError(f"图片张量应为 [H,W,C] 形状，当前为 {array.shape}。")
    array = np.nan_to_num(array)
    if array.dtype != np.uint8:
        array = np.clip(array, 0.0, 1.0)
        array = (array * 255.0).round().astype(np.uint8)
    channels = array.shape[-1]
    if channels == 1:
        array = array[:, :, 0]
    elif channels not in {3, 4}:
        array = array[:, :, :3]
    return Image.fromarray(array)


def png_metadata(prompt: object | None, extra_pnginfo: dict | None) -> PngInfo | None:
    if prompt is None and not extra_pnginfo:
        return None
    metadata = PngInfo()
    if prompt is not None:
        metadata.add_text("prompt", json.dumps(prompt, ensure_ascii=False))
    if extra_pnginfo:
        for key, value in extra_pnginfo.items():
            metadata.add_text(str(key), json.dumps(value, ensure_ascii=False))
    return metadata


def save_pil_image(image: Image.Image, destination: Path, output_format: str, metadata: PngInfo | None) -> None:
    fmt = str(output_format).strip().lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt == "png":
        image.save(destination, pnginfo=metadata)
        return
    if fmt in {"jpeg", "webp"} and image.mode == "RGBA":
        image = image.convert("RGB")
    if fmt == "jpeg":
        image.save(destination, quality=95)
    else:
        image.save(destination, format=fmt.upper())


class SaveImageAsOriginalName:
    CATEGORY = "清尘工具/图像保存"
    FUNCTION = "save_images"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "source_folder": ("STRING", {"default": "", "multiline": False}),
                "index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "skip_first": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "interval": ("INT", {"default": 1, "min": 1, "max": 1000000, "step": 1}),
                "index_base": (["0-based", "1-based"], {"default": "0-based"}),
                "output_subfolder": ("STRING", {"default": "original_name_outputs", "multiline": False}),
                "output_format": (["png", "jpg", "jpeg", "webp"], {"default": "png"}),
                "collision_policy": (["suffix", "overwrite", "error"], {"default": "suffix"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    def save_images(
        self,
        images,
        source_folder: str,
        index: int,
        skip_first: int = 0,
        interval: int = 1,
        index_base: str = "0-based",
        output_subfolder: str = "original_name_outputs",
        output_format: str = "png",
        collision_policy: str = "suffix",
        prompt=None,
        extra_pnginfo=None,
    ):
        source_files = list_source_images(source_folder)
        root = output_root()
        directory = safe_output_directory(root, output_subfolder)
        directory.mkdir(parents=True, exist_ok=True)

        extension = extension_for_format(output_format)
        base_position = source_position_for_index(index, skip_first, interval, index_base)
        metadata = png_metadata(prompt, extra_pnginfo if isinstance(extra_pnginfo, dict) else None)
        results = []

        for batch_offset, image in enumerate(iter_image_batch(images)):
            source_position = base_position + batch_offset * int(interval)
            if source_position >= len(source_files):
                raise IndexError(
                    f"源图索引 {source_position} 超出范围："
                    f"{source_folder} 中只有 {len(source_files)} 张图片。"
                )

            source_file = source_files[source_position]
            destination = next_destination(directory, source_file.stem, extension, collision_policy)
            pil_image = tensor_to_pil(image)
            save_pil_image(pil_image, destination, output_format, metadata)

            subfolder = destination.parent.relative_to(Path(root).resolve()).as_posix()
            if subfolder == ".":
                subfolder = ""
            results.append(
                {
                    "filename": destination.name,
                    "subfolder": subfolder,
                    "type": "output",
                }
            )

        return {"ui": {"images": results}}
