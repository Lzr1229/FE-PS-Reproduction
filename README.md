# FE-PS 作者代码对照 · v2.0-author-comparison

本分支在 [v1.0-independent](https://github.com/Lzr1229/FE-PS-Reproduction/tree/v1.0-independent) 上新增对照实验。原始实现保留在 `src/`，对照脚本和数值结果都在 [comparison/](comparison/README.md)。从[预处理图解](comparison/preprocess.md)开始，或直接阅读[逐项证据和复跑命令](comparison/README.md)。

按模块学习或交接时，使用[代码讲解与交接导读](docs/code_walkthrough.md)。导读从预处理沿数据流讲到阵列仿真和识别，附源码入口、实例和实验依据。

| 对照项目 | 本次核验 |
| --- | --- |
| MNIST | 使用附件保存的测试输入，六条曲线的 300 个记录与作者历史文件吻合 |
| 四字母 | 36 个二值符号和 16 项理论电压吻合。[按像素扰动重组补图 27](comparison/fig27/README.md) 后，最高噪声档为 281/400，补图 28 约为 283/400。分组仍待原始记录确认 |
| Fashion-MNIST | GPU 按 16 张评估，软件和量化两列各 20 点与附件一致。阵列峰值 80.23%，末次 79.74% |

## 以下为独立复现阶段的记录

基于[论文原文](https://doi.org/10.1038/s41467-025-67103-x)、补充材料及公开测量表，独立实现三项铁电光伏传感器阵列实验。**v1.0-independent** 固定了 2026-12-11 的实现。三项实验已跑通，仍有未解释的差异。该版本未查看作者源码。

[实验过程与排查](docs/reproduction_log.md) · [结果与论文对照](docs/independent_reproduction.md) · [恢复与复跑](docs/restore.md) · [接手指南](AGENTS.md) · [待查问题](https://github.com/Lzr1229/FE-PS-Reproduction/issues)

## 三个最值得核对的结果

| 实验与比较条件 | 独立实现 | 论文参照 | 读数说明 |
| --- | ---: | ---: | --- |
| [MNIST 视觉适应](results/mnist_recognition/accuracy.csv)，第 980 批，状态 I、6 次脉冲 | 89.92% | 90.28% | 同一分类器在随机化输入上为 85.92%。早期曲线差距较大 |
| [S、C、N、U 四字母](results/letter_recognition/noise.csv)，噪声标准差 0.5 | 90.00% | 硬件约 71% | 用图 6e 公开权重单独重放为 81.25%。三者须分别报告 |
| [Fashion-MNIST](results/fashion_recognition/accuracy.csv)，16 状态阵列 | 峰值 75.59% | 80.2% | 峰值在第 11 轮。第 20 轮为 73.44%，保存的模型对应第 20 轮 |

本仓库的阵列结果来自数值仿真。软件分类器提供对照。复跑一致说明当前实现可以重复，论文曲线和硬件差异仍需独立解释。

## 第一次阅读

1. 从 [preprocess.py](src/preprocess.py) 和[四档亮度的逐像素示例](docs/reproduction_log.md)开始。MNIST 训练集只归一化。测试集保留笔画位置，每个前景像素独立抽取亮度。
2. 读 [feps_array.py](src/feps_array.py) 和[响应表](results/mnist_feps_array/response.csv)，按源单元格核对光照、脉冲、电压和二值输出。
3. 用 [mnist_recognition.py](src/mnist_recognition.py) 区分同一组分类器权重下的六种输入。再独立阅读[四字母](src/letter_recognition.py)和 [Fashion-MNIST](src/fashion_recognition.py) 两个实验。

![MNIST 归一化、前景掩码和随机亮度输入](figures/mnist_preprocessing.png)

## 复现实验需要什么

- Git 保存脚本、[五份配置](configs)、[实验记录](docs)、曲线、逐批统计、运行元数据及三个小型模型。查看这些材料只需仓库读取权限。
- [私有 Release](https://github.com/Lzr1229/FE-PS-Reproduction/releases/tag/v1.0-independent) 保存原始 ZIP 与 SHA-256 文件。ZIP 还包含原始数据、预处理数组、论文资料和实验必需的图表工作簿。详细过程记录在备份后补写，随 Git 标签保存。
- [环境报告](docs/environment_report.md)记录 Python 3.14.7 和现有 CUDA 版 PyTorch。[辅助依赖清单](requirements.txt)单列常用包，避免自动替换 GPU 环境。[数据报告](docs/dataset_report.md)提供原始文件校验依据。

首次复跑请按[恢复指南](docs/restore.md)使用新的输出位置。直接在检出的目录运行默认命令会遇到已有结果目录。项目暂未开放再分发，分享论文材料或转换为公开仓库前请核对权限。
