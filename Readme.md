# simple3D 推理 / Inference

本目录包含 SdfNet small 模型推理代码、`test/` 示例及 small checkpoint。使用 Python 3，无需 Blender。

This directory contains inference code for the SdfNet small model, examples in `test/`, and a small checkpoint. Use Python 3; Blender is not required.

## 模型 / Model

- 2026 年 12 月 11 日（星期五）上传模型到 Hugging Face。 / Upload the model to Hugging Face on Friday, 11 December 2026.
https://huggingface.co/Claude1997/Simple3D

## 开发 / Development

这是一个 vibe coding 项目。大部分工作使用 GPT-6 Sol（轻度推理），较难的调试使用 GPT-6.2 Astra High。

This is a vibe coding project. Most work used GPT-6 Sol (Low Reasoning); harder debugging used GPT-6.2 Astra High.

## 文件 / Files

- `inferdepthnet.py`：命令行和 JSON 入口、批量扫描、网格过滤与导出。 / CLI and JSON entry point, batch scanning, mesh filtering, and export.
- `model.py`：small 深度网络推理结构。 / Inference architecture for the small depth network.
- `geometry.py`：相机、深度反投影和 JPG 预览渲染。 / Camera geometry, depth back projection, and JPG preview rendering.
- `checkpoints_depth_fullres/`：small 权重；`.pth` 被 git 忽略，克隆后需单独获取。 / Small weights; `.pth` files are gitignored and must be obtained separately after cloning.
- `test/`：示例输入与推理结果。 / Sample inputs and inference results.

## 环境 / Requirements

需要 Python 3、`numpy`、`Pillow`、`torch`、`torchvision`、`transformers`、`timm`、`trimesh`、`scipy`、`scikit-image`、`numba`、`fast-simplification`。ONNX 模式还需要 `onnxruntime` 或相应 GPU 版本。Depth Anything V2 Small 和 BiRefNet lite 的基础权重首次使用时由 Transformers 读取或下载；本目录的 `.pth` 包含训练得到的校正网络权重。

Requires Python 3, `numpy`, `Pillow`, `torch`, `torchvision`, `transformers`, `timm`, `trimesh`, `scipy`, `scikit-image`, `numba`, and `fast-simplification`. ONNX mode also requires `onnxruntime` or its GPU variant. Transformers loads or downloads the base Depth Anything V2 Small and BiRefNet lite weights on first use; the local `.pth` contains trained correction weights.

## 命令行 / Command line

在本目录运行： / Run from this directory:

```powershell
python3 inferdepthnet.py "test/dinosaur.png[glb;obj;stl]#test/strongman.png[glb]"
python3 inferdepthnet.py "test" --epoch -1 --resolution -1
python3 inferdepthnet.py "test/dinosaur.png[glb]" --showmask -o output
python3 inferdepthnet.py "test" --no-skip-generated-files
```

输入项用 `#` 分隔，可为图像或文件夹；文件夹会递归扫描。每项末尾可附 `[格式|减面百分比|bilateral]`，顺序不限，例如 `[obj;stl|70|nonbilateral]`。默认导出 GLB、不减面、启用双边平滑。`25` 和 `25%` 均表示减少约 25% 的三角面。

Separate image or directory entries with `#`; directories are scanned recursively. An entry may end in `[formats|reduction percentage|bilateral]`, in any order, for example `[obj;stl|70|nonbilateral]`. Defaults are GLB output, no reduction, and bilateral smoothing. Both `25` and `25%` request roughly 25% fewer triangles.

- `--epoch -1`：选择编号最大的 small checkpoint；也可指定正整数 epoch。 / Select the highest numbered small checkpoint, or specify a positive epoch.
- `--resolution -1`：按图像最长边选择最接近的 256、512 或 1024；也可显式指定。 / Pick the closest of 256, 512, or 1024 from the input's longest side, or specify one.
- `--showmask`：保存 Mask PNG。 / Save a mask PNG.
- `--skip-generated-files`：默认跳过生成的预览与 mask；用 `--no-skip-generated-files` 关闭。 / Skip generated previews and masks by default; disable with `--no-skip-generated-files`.
- `-o output`：指定输出目录，默认写在输入图像旁。 / Set the output directory; by default, write beside each input image.
- `--onnx`：启用 ONNX，优先使用可用的 CUDA provider。 / Enable ONNX, preferring an available CUDA provider.
- `--onnxcpu`：启用 ONNX 并强制 CPU。 / Enable ONNX and force CPU.
- `--onnxcuda`：启用 ONNX，并要求 CUDA provider 可用。 / Enable ONNX and require an available CUDA provider.

三个 ONNX 开关最多启用一个。 / Enable at most one of the three ONNX switches.

## JSON 配置 / JSON configuration

位置参数也可填写 `.json` 文件名。JSON 顶层必须是对象；`pathstr` 是必填非空字符串，语法与上述图像/文件夹位置参数相同。其余字段可省略并采用默认值。布尔值使用 JSON 的 `true` 或 `false`。

The positional argument may also be a `.json` filename. Its top level must be an object. `pathstr` is required and must be a nonempty string using the same image/directory syntax as the positional CLI argument. Other fields are optional and use defaults when omitted. Write booleans as JSON `true` or `false`.

```json
{
  "pathstr": "test/dinosaur.png[glb;obj|25%]",
  "resolution": 512,
  "epoch": -1,
  "usingbrnet": true,
  "showmask": false,
  "onnx": false,
  "onnxcpu": false,
  "onnxcuda": false,
  "skip_generated_files": true,
  "output": null
}
```

```powershell
python3 inferdepthnet.py .\inferdepthnet.example.json
```

支持 `pathstr`、`resolution`、`epoch`、`usingbrnet`、`showmask`、`onnx`、`onnxcpu`、`onnxcuda`、`skip_generated_files` 和 `output`。`output` 为目录字符串或 `null`。三个 ONNX 字段最多一个为 `true`。JSON 无法读取、缺少 `pathstr`、类型错误或开关冲突时，程序报告参数错误并退出。

Supported fields are `pathstr`, `resolution`, `epoch`, `usingbrnet`, `showmask`, `onnx`, `onnxcpu`, `onnxcuda`, `skip_generated_files`, and `output`. Set `output` to a directory string or `null`. At most one ONNX field may be `true`. The program reports an argument error and exits for unreadable JSON, a missing `pathstr`, an invalid type, or conflicting switches.

启动后会打印扫描统计。不存在、非图像或无法读取的文件会跳过；单张图推理失败会打印 traceback 并继续下一张；有效前景点不足三个时会跳过该图。

After startup, the program prints scan statistics. It skips missing, non-image, or unreadable files. A per-image failure prints a traceback and processing continues; an image with fewer than three valid foreground points is skipped.

## 示例图 / Example images

恐龙输入 / Dinosaur input:

![Dinosaur input](test/dinosaur.png)

恐龙推理预览（epoch 144，未减面） / Dinosaur inference preview (epoch 144, no reduction):

![Dinosaur preview](test/dinosaur.pretrained_small_epoch144.1024.brnet.bilateral.inferred.jpg)

Strongman 输入 / Strongman input:

![Strongman input](test/strongman.png)

Strongman 推理预览（epoch 144，未减面） / Strongman inference preview (epoch 144, no reduction):

![Strongman preview](test/strongman.pretrained_small_epoch144.1024.brnet.bilateral.inferred.jpg)
