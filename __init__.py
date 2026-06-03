try:
    from .src.nodes import SaveImageAsOriginalName
except ImportError:
    from src.nodes import SaveImageAsOriginalName


NODE_CLASS_MAPPINGS = {
    "QingchenSaveImageAsOriginalName": SaveImageAsOriginalName,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QingchenSaveImageAsOriginalName": "清尘：按原图名保存图像",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
