# simple3D 推理

此目录保留 SdfNet 的 **small 模型推理代码**、`test/` 示例，以及一份最新的 small checkpoint。使用系统的 `python3` 环境运行，不需要 Blender。

## Scheduled

- Upload model to Hugging Face — Friday, 11 December 2026.

## Development

This is a vibe coding project. Most work used GPT-6 Sol (mild mode); hard debugging used GPT-6.2 Astra High.

## 文件

- `inferdepthnet.py`：命令行入口、批量扫描、网格过滤和导出。
- `model.py`：small 深度网络的推理结构。
- `geometry.py`：相机、深度反投影及 JPG 预览渲染。
- `checkpoints_depth_fullres/`：small 权重；`.pth` 已加入 `.gitignore`，克隆仓库时需单独复制。
- `test/`：示例输入和已有推理结果。下方示意图使用 epoch 144 权重生成，未减面。

## 环境

需要 Python 3，以及 `numpy`、`Pillow`、`torch`、`torchvision`、`transformers`、`timm`、`trimesh`、`scipy`、`scikit-image`、`numba` 和 `fast-simplification`。Depth Anything V2 Small 与 BiRefNet lite 的基础权重由 Transformers 在首次使用时读取或下载；本目录的 `.pth` 只包含训练得到的校正网络权重。

## 用法

在本目录执行：

```powershell
python3 inferdepthnet.py "test/dinosaur.png[glb;obj;stl]#test/strongman.png[glb]"
```

输入项用 `#` 分隔，既可以是图像文件，也可以是文件夹。文件夹会递归扫描。每项末尾可写 `[格式|减面百分比|bilateral]`，各项顺序不限；例如 `[obj;stl|70|nonbilateral]`。默认格式为 GLB，默认不减面，默认启用 bilateral。减面使用 QEM；`25` 与 `25%` 都表示减少约 25% 的三角面。`nonbilateral` 只关闭该输入项的双边平滑。

```powershell
python3 inferdepthnet.py "test" --epoch -1 --resolution -1
python3 inferdepthnet.py "test/dinosaur.png[glb]" --showmask -o output
python3 inferdepthnet.py "test" --no-skip-generated-files
```

- `--epoch -1`：默认选择 `checkpoints_depth_fullres/` 中编号最大的 small 权重；也可指定具体 epoch。
- `--resolution -1`：默认按原图最长边选择最接近的 256、512 或 1024；也可显式指定这三个尺寸。
- `--showmask`：额外保存 Mask PNG；默认不保存。
- `--skip-generated-files`：默认跳过本程序生成的 `.inferred.jpg` 和 `.inferred.mask.png`；`--no-skip-generated-files` 可关闭跳过。
- `-o output`：指定输出目录；默认写在输入图像旁边。

启动时会打印扫描文件数、合法图像数、按路径去重后的数量及后缀统计。不存在、非图像或无法读取的文件会跳过。单张图推理失败会打印 traceback 并继续处理下一张；有效前景点不足 3 个时会直接跳过。

## 示例图

恐龙输入图：

![恐龙输入](test/dinosaur.png)

恐龙推理预览（epoch 144，未减面）：

![恐龙推理预览](test/dinosaur.pretrained_small_epoch144.1024.brnet.bilateral.inferred.jpg)

strongman 输入图：

![strongman 输入](test/strongman.png)

strongman 推理预览（epoch 144，未减面）：

![strongman 推理预览](test/strongman.pretrained_small_epoch144.1024.brnet.bilateral.inferred.jpg)
