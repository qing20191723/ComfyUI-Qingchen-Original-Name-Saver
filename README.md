# ComfyUI-Qingchen-Original-Name-Saver

这是一个独立的 ComfyUI 自定义节点仓库，用于在批量循环出图时，让输出图按对应原图一对一命名。

适用场景：你用 Easy-Use 的 `For循环` 或类似批量加载节点逐张处理原图，最后希望输出文件从 `ComfyUI_00001_.png` 这类通用命名，变成 `DSC07194.png`、`1.png`、`2.png` 这类原图名命名。

## 仓库边界

本仓库只维护 `清尘：按原图名保存图像` 这个 ComfyUI 自定义节点。

原先临时放在这里的 ComfyUI 环境运维、工作流优化和节点补丁记录，已经迁移到私有仓库：

```text
qing20191723/ComfyUI-Qingchen-Ops-Knowledge
```

该私有仓库需要单独授权后才能访问。

## 下载与安装

### 方法一：下载 ZIP

1. 打开仓库页面：`https://github.com/qing20191723/ComfyUI-Qingchen-Original-Name-Saver`
2. 点击 `Code`。
3. 点击 `Download ZIP`。
4. 解压后，把解压出来的 `ComfyUI-Qingchen-Original-Name-Saver` 文件夹复制到：

```text
ComfyUI/custom_nodes/
```

最终路径应类似：

```text
ComfyUI/custom_nodes/ComfyUI-Qingchen-Original-Name-Saver/__init__.py
```

### 方法二：使用 Git 直接安装

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/qing20191723/ComfyUI-Qingchen-Original-Name-Saver.git
```

本节点不需要额外安装 Python 依赖；ComfyUI 自带环境通常已经包含所需的 `Pillow` 和 `numpy`。

复制完成后，重启 ComfyUI。节点会出现在：

```text
清尘工具 / 图像保存 / 清尘：按原图名保存图像
```

## 接线方法

用 `清尘：按原图名保存图像` 替换原来的 `SaveImage`。

| 输入项 | 填写或连接 |
| --- | --- |
| `images` | 最终要保存的图像，原来接到 `SaveImage.images` 的那根线 |
| `source_folder` | 原图文件夹路径，必须和批量加载原图的节点使用同一个文件夹 |
| `index` | 连接 Easy-Use `For循环-开始` 的 `索引` 输出 |
| `skip_first` | 和批量加载节点的跳过数量保持一致，默认 `0` |
| `interval` | 和批量加载节点的间隔保持一致，默认 `1` |
| `index_base` | Easy-Use 索引一般用 `0-based`；如果你的循环从 1 开始，则改为 `1-based` |
| `output_subfolder` | 输出到 ComfyUI `output` 下的哪个子文件夹 |
| `output_format` | 输出格式，默认 `png` |
| `collision_policy` | 重名处理，默认 `suffix`，即自动加 `_002`、`_003` |

## 命名规则

节点会读取 `source_folder` 中常见图片格式，并按自然顺序排序：

```text
1.jpg, 2.jpg, 10.jpg
```

映射规则：

```text
source_files[skip_first + normalized_index * interval]
```

例如：

| 循环索引 | 原图 | 输出 |
| --- | --- | --- |
| `0` | `1.jpg` | `1.png` |
| `1` | `2.jpg` | `2.png` |
| `2` | `10.jpg` | `10.png` |

如果输出文件已经存在，并且 `collision_policy=suffix`，节点不会覆盖旧图，而是保存为：

```text
DSC07194.png
DSC07194_002.png
DSC07194_003.png
```

`output_subfolder` 只能写相对路径，最终始终限制在 ComfyUI 的 `output` 目录内；绝对路径和 `..` 路径穿越会被拒绝。

## 测试

在本仓库根目录运行：

```powershell
python -m unittest discover -s .\tests
```
