# FE-PS 独立复现环境报告

检查日期为 2026-12-09，项目根目录为 当前仓库根目录。本阶段使用现有 Python 和 PyTorch 环境完成依赖检查、目录准备、公开数据集下载和 GPU 验证。

## Python、PyTorch 与 GPU

| 项目 | 实测值 |
| --- | --- |
| 操作系统 | Windows 11，版本 10.0.26300 |
| Python | CPython 3.14.7，64 位（AMD64） |
| Python 解释器 | `%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe` |
| PyTorch | 2.13.0+cu132 |
| torchvision | 0.28.0+cu132 |
| PyTorch 构建使用的 CUDA | 13.2（`torch.version.cuda`） |
| NVIDIA 驱动 | 617.71 |
| 驱动报告的 CUDA 版本 | 13.4（`nvidia-smi`） |
| CUDA GPU | NVIDIA GeForce RTX 5060 Laptop GPU（`cuda:0`） |
| 显存 | 8 GB（`nvidia-smi` 显示 8,151 MiB，PyTorch 报告 8,518,041,600 字节） |
| CUDA 计算能力 | 12.0 |

## Python 依赖

| 库 | 版本 | 导入检查 |
| --- | --- | --- |
| torch | 2.13.0+cu132 | 通过 |
| torchvision | 0.28.0+cu132 | 通过 |
| numpy | 2.5.2 | 通过 |
| matplotlib | 3.11.2 | 通过 |
| pandas | 3.0.6 | 通过 |
| scipy | 1.18.1 | 本次安装，通过 |
| scikit-learn | 1.9.1 | 本次安装，通过 |
| Pillow | 12.3.0 | 通过 |
| tqdm | 4.70.1 | 本次安装，通过 |
| openpyxl | 3.1.5 | 通过 |
| ipykernel | 7.4.0 | 通过 |
| pytest | 9.2.0 | 本次安装，通过 |

- torchvision 的本地包元数据要求 `torch==2.13.0`，与当前 `2.13.0+cu132` 匹配。已实际验证数据集 API 以及 torchvision 的 CPU 和 CUDA 原生算子。
- 四个缺失辅助库使用 wheel 安装到该解释器的用户包目录。pip 预检复用了现有 NumPy 2.5.2，并选择了适用于 CPython 3.14 Windows x86-64 的 SciPy 和 scikit-learn wheel。[SciPy](https://pypi.org/project/scipy/1.18.1/) · [scikit-learn](https://pypi.org/project/scikit-learn/1.9.1/) · [tqdm](https://pypi.org/project/tqdm/4.70.1/) · [pytest](https://pypi.org/project/pytest/9.2.0/)
- 随辅助库安装的依赖包括 iniconfig 2.3.1、joblib 1.6.0、narwhals 2.31.0、pluggy 1.7.0 和 threadpoolctl 3.8.0。安装后 `pip check` 返回 `No broken requirements found.`，NumPy 与 PyTorch 的数组转换、SciPy 行列式和 scikit-learn 准确率函数均通过小规模验证。

## 目录与数据集

已验证 `data/`、`src/`、`scripts/`、`configs/`、`results/`、`figures/`、`metrics/`、`logs/` 和 `docs/` 共 9 个项目目录。

| 数据集 | 原始目录 | 训练集 | 测试集 | 图像尺寸 |
| --- | --- | ---: | ---: | --- |
| MNIST | `data/MNIST/raw` | 60,000 | 10,000 | 28 × 28 |
| Fashion-MNIST | `data/FashionMNIST/raw` | 60,000 | 10,000 | 28 × 28 |

两个数据集归档完整，训练和测试划分均可读，标签覆盖 0–9，像素类型为 `torch.uint8`，实测范围为 0–255。文件哈希、各类标签数量和样本预览见[数据集检查报告](dataset_report.md)。下载脚本为 [scripts/download_datasets.py](../scripts/download_datasets.py)。重新运行可校验现有文件并输出统计。

```powershell
& (Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe') 'scripts\download_datasets.py'
```

## GPU 测试

- `torch.cuda.is_available()` 返回 `True`。PyTorch 识别到 1 个 CUDA 设备，对应 RTX 5060 Laptop GPU。
- 分别在 `cpu` 和 `cuda:0` 上创建两个 2 × 2 的 `float32` 张量，检查输入设备及乘积设备。用 `[[1, 2], [3, 4]]` 乘以 `[[5, 6], [7, 8]]`，两个设备都得到 `[[19, 22], [43, 50]]`，与手算值完全一致。
- `torchvision.ops.nms` 在 CPU 和 CUDA 上均返回预期结果。验证规模限于小张量。

## 尚未解决的问题

当前依赖与数据集准备均通过验证。本次执行的 PowerShell 中，裸 `python` 命令优先解析到无法启动的 Microsoft Store 别名。上方的实际解释器路径已实测可用。pip 也提示 `tqdm.exe` 和 `pytest.exe` 的用户脚本目录未加入 PATH。如需调用二者，可用同一解释器执行 `-m tqdm` 或 `-m pytest`。

本报告记录环境检查当日的状态。之后的实验进度见[过程记录](reproduction_log.md)。

