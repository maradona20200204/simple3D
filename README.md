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
python3 inferdepthnet.py "test/dinosaur.png[glb|nonwatertight]"
python3 inferdepthnet.py "test" --no-skip-generated-files
```

输入项用 `#` 分隔，可为图像或文件夹；文件夹会递归扫描。每项末尾可附 `[格式|减面百分比|bilateral|watertight]`，顺序不限，例如 `[obj;stl|70|nonbilateral|nonwatertight]`。Python 和 C++ 版默认导出 GLB、不减面、启用双边平滑，并用 Camera rays closing 生成封闭网格。写 `[nonwatertight]` 可跳过封闭化，保留开放的可见曲面。`25` 和 `25%` 均表示减少约 25% 的三角面。

Separate image or directory entries with `#`; directories are scanned recursively. An entry may end in `[formats|reduction percentage|bilateral|watertight]`, in any order, for example `[obj;stl|70|nonbilateral|nonwatertight]`. Both the Python and C++ versions default to GLB output, no reduction, bilateral smoothing, and a closed mesh made with Camera rays closing. Add `[nonwatertight]` to skip closure and retain the open visible surface. Both `25` and `25%` request roughly 25% fewer triangles.

封闭化生成的是几何背面，不是真实不可见面的重建；`watertight=True` 也不能保证没有自相交。 / Closure creates a geometric back surface, not a reconstruction of the true unseen surface; `watertight=True` does not guarantee freedom from self-intersections.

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
  "camera_ray_depth": 0.05,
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

支持 `pathstr`、`resolution`、`epoch`、`usingbrnet`、`showmask`、`onnx`、`onnxcpu`、`onnxcuda`、`skip_generated_files`、`camera_ray_depth` 和 `output`。`camera_ray_depth` 是背面平面到可见曲面最深点的距离与模型包围盒最大边长之比，默认 `0.05`，须为正数；`[nonwatertight]` 时不使用它。旧字段 `solidify_thickness` 已停用。`output` 为目录字符串或 `null`。三个 ONNX 字段最多一个为 `true`。JSON 无法读取、缺少 `pathstr`、类型错误或开关冲突时，程序报告参数错误并退出。

Supported fields are `pathstr`, `resolution`, `epoch`, `usingbrnet`, `showmask`, `onnx`, `onnxcpu`, `onnxcuda`, `skip_generated_files`, `camera_ray_depth`, and `output`. `camera_ray_depth` is the distance from the deepest visible point to the flat back plane, relative to the largest bounding-box extent. It defaults to `0.05`, must be positive, and is ignored with `[nonwatertight]`. The old `solidify_thickness` field is no longer accepted. Set `output` to a directory string or `null`. At most one ONNX field may be `true`. The program reports an argument error and exits for unreadable JSON, a missing `pathstr`, an invalid type, or conflicting switches.

启动后会打印扫描统计。不存在、非图像或无法读取的文件会跳过；单张图推理失败会打印 traceback 并继续下一张；有效前景点不足三个时会跳过该图。

After startup, the program prints scan statistics. It skips missing, non-image, or unreadable files. A per-image failure prints a traceback and processing continues; an image with fewer than three valid foreground points is skipped.

## 封闭曲面与自相交 / Closed surfaces and self-intersections

默认的 `[watertight]` 在 Python 和 C++ 中均使用 **Camera rays closing**：按三角面实际面积过滤小连通分量（阈值为最大分量面积的 `0.001`），拆开仅在顶点接触的面扇，平滑从相机看发生翻折的三角面；随后沿相机射线复制可见曲面到平面背面，连接所有边界边，并调整面朝向。它不再沿顶点法向执行 Solidify，因此能避免法向加厚在褶皱和深度突变处造成的大量正反面交叉。普通输入如 `test/dinosaur.png[glb]` 即启用封闭化；`[nonwatertight]` 保留开放网格。

Python and C++ use **Camera rays closing** by default. They remove small connected components by actual triangle area (threshold: `0.001` of the largest component), separate triangle fans touching only at a vertex, and smooth camera-view folds. They then copy the visible surface along camera rays to a flat back plane, stitch all boundary edges, and orient the faces. This replaces normal-offset Solidify, which caused many front/back crossings at creases and depth jumps. A plain entry such as `test/dinosaur.png[glb]` requests closure; `[nonwatertight]` retains the open mesh.

**仍可能自相交。** 投影折叠、互相遮挡的分量或封边附近的几何仍可能造成相交；封闭性检查只验证边的拓扑，不检验全部三角面的空间相交。需要严格无自交实体时，应对导出网格进行完整的自交检测和修复；如果需要原始可见曲面，可使用 `[nonwatertight]`。 / **Self-intersections remain possible.** Projection folds, overlapping components, and boundary walls can still intersect. The watertight check concerns edge topology, not all triangle intersections. For a strictly intersection-free solid, run a full mesh intersection check and repair after export; use `[nonwatertight]` to retain the original visible surface.

2026 年 12 月 11 日，对 `assets/test` 中 13 个 Camera rays closing GLB 各以固定种子随机抽取 5,000 个三角面，使用包围盒加速，从每个抽中面检查其与全网格中不共用顶点的候选面；下表的“穿越相交”是检出的三角面对数，“共面候选”单独列出，可能包含接触。 / On 11 December 2026, we sampled 5,000 triangles per GLB from the 13 Camera rays closing outputs in `assets/test`, using a fixed seed. A bounding-box index found candidate triangles elsewhere in each mesh that do not share vertices with the sampled face. Proper crossing pairs and coplanar candidates are reported separately; the latter may include mere contact.

| GLB | 穿越相交 / Proper crossings | 共面候选 / Coplanar candidates |
| --- | ---: | ---: |
| angle90 | 0 | 0 |
| d6c | 2 | 35 |
| dinosaur | 0 | 0 |
| girl | 3 | 5 |
| guy | 1 | 17 |
| im1 | 0 | 0 |
| im2 | 1 | 14 |
| im3 | 0 | 0 |
| im4 | 1 | 4 |
| im5 | 7 | 9 |
| im6 | 0 | 0 |
| strongman | 0 | 0 |
| tyre | 0 | 5 |

抽检发现 **6/13 个网格（46.2%）**至少有一对明确穿越相交，共 **15 对**；在 **940,442 对**通过包围盒筛选并实际测试的候选面中，占 **0.0016%**。另有 **89 对共面候选**。这些比例仅描述本次抽检：0 不代表全量无自交，候选面对比例也不是整个模型的自交概率。 / **6 of 13 meshes (46.2%)** had at least one proper crossing in this sample, totaling **15 pairs**. That is **0.0016%** of the **940,442 bounding-box candidate pairs actually tested**. There were also **89 coplanar candidates**. These are sample statistics: zero does not prove an intersection-free mesh, and the candidate-pair fraction is not a whole-mesh intersection probability.

## 1024×1024 速度与重建范围 / 1024×1024 speed and reconstruction scope

2026 年 12 月 11 日在单张 NVIDIA RTX 3090 上实测。把同一张 `tyre.jpg` 用双三次插值放大为 1024×1024 PNG，分别输入两个程序。simple3D 使用 `inferdepthnet.cpp` 编译的 Windows 程序、ONNX Runtime CUDA、epoch 144、BiRefNet、双边平滑，导出 GLB 和 JPG，未减面。TripoSG 按 `TripoSG/steps.txt` 的命令运行，使用默认 50 个推理步、seed 42、guidance 7、无面数限制，导出 GLB。这里的 1024×1024 是**输入图像尺寸**；两套模型仍使用各自的内部预处理和网络尺寸。

以下速度数字来自加入 Camera rays closing **之前**的版本，不包含当前默认封闭化的耗时。 / The speed figures below were measured **before** Camera rays closing was added and exclude the time for the current default closure step.

Measured on 11 December 2026 with one NVIDIA RTX 3090. The same `tyre.jpg` was bicubic-resized to a 1024×1024 PNG for both programs. simple3D used the Windows build of `inferdepthnet.cpp`, ONNX Runtime CUDA, epoch 144, BiRefNet, bilateral smoothing, GLB and JPG output, and no face reduction. TripoSG followed `TripoSG/steps.txt` with its defaults of 50 inference steps, seed 42, guidance 7, no face limit, and GLB output. **1024×1024 refers to the input image**; each model still applies its own internal preprocessing and network sizes.

| 程序 / Program | 单张冷启动命令总耗时 / Cold single-run wall time | 模型已加载后的第二张：推理阶段 / Second image: inference stage | 模型已加载后的第二张：读图至导出 / Second image: input to export |
| --- | ---: | ---: | ---: |
| simple3D C++ | 12.87 秒 / s | 0.93 秒 / s | 1.70 秒 / s |
| TripoSG | 37.27 秒 / s | 22.43 秒 / s | 22.85 秒 / s |

第二张轮胎图在同一进程内、先处理另一张 1024×1024 图片后计时；两套程序均复用已加载的模型。按完整重建计，simple3D 在这次非首张测试中约快 13.4 倍。simple3D 的“推理阶段”包括图像预处理与三段 ONNX 预测；TripoSG 的“推理阶段”是其图像条件生成管线，包含几何解码，因此这两列的阶段边界不完全相同。冷启动数字包括进程启动和模型加载，可能随缓存、磁盘和 GPU 状态变化。

The tyre was timed as the **second image in the same process**, after another 1024×1024 image, so both programs reused loaded models. For full reconstruction, simple3D was about 13.4× faster in this warm second-image test. The simple3D inference stage includes image preprocessing and three ONNX predictions; the TripoSG pipeline stage includes image-conditioned generation and geometry decoding, so these stage boundaries are not identical. Cold wall times include process startup and model loading and may vary with caches, storage, and GPU state.

**重建范围与质量：**simple3D 从单视角深度反投影生成**可见曲面**，不推断物体背面等不可见区域。TripoSG 具备生成**不可见曲面**的能力，通常可给出更完整、明显更逼真的几何形状；它的耗时和训练资源也高得多。完整性与视觉质量依具体图片而异，速度数字并不表示两者完成了同一种几何任务。

**Scope and quality:** simple3D back-projects single-view depth to reconstruct the **visible surface**; it does not infer unseen regions such as the back of an object. TripoSG can generate **unseen surfaces** and usually produces more complete, visibly more realistic geometry, at substantially higher inference and training cost. Completeness and visual quality depend on the image; the timing comparison does not imply identical geometric tasks.

**训练资源 / Training resources:** 本项目的 small 模型结果可由单张 RTX 3090 约三天**微调**得到（本项目训练记录）。[TripoSG 论文](https://arxiv.org/abs/2502.06608)报告其完整训练约使用 **160 张 A100、三周**。前者是微调，后者是完整训练，两组数字并非同口径训练基准。

The small-model result in this project can be obtained by about **three days of fine-tuning on one RTX 3090** (project training record). The [TripoSG paper](https://arxiv.org/abs/2502.06608) reports about **three weeks of full training on 160 A100 GPUs**. Fine-tuning and full training are different workloads, so these figures are not like-for-like training benchmarks.

## 示例图 / Example images

恐龙输入 / Dinosaur input:

![Dinosaur input](test/dinosaur.png)

恐龙推理预览（epoch 144，未减面） / Dinosaur inference preview (epoch 144, no reduction):

![Dinosaur preview](test/dinosaur_inferred.jpg)

Strongman 输入 / Strongman input:

![Strongman input](test/strongman.png)

Strongman 推理预览（epoch 144，未减面） / Strongman inference preview (epoch 144, no reduction):

![Strongman preview](test/strongman_inferred.jpg)

## 流程图 / Pipeline

![Chinese Pipeline](test/Chinese_introduction.jpg)

![English Pipeline](test/English_introduction.jpg)
