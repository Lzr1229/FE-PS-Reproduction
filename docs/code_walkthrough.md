# FE-PS 代码讲解与交接导读

2026-12-26 更新 · 适用于 [comparison/author-code](https://github.com/Lzr1229/FE-PS-Reproduction/tree/comparison/author-code)。两次实验快照分别见 [v1.0-independent](https://github.com/Lzr1229/FE-PS-Reproduction/tree/v1.0-independent) 和 [v2.0-author-comparison](https://github.com/Lzr1229/FE-PS-Reproduction/tree/v2.0-author-comparison)。

## 快速接手

**当前进度**　#1、#2、#4、#5 已有对照证据。#3 的新证据来自补图 27 的 2,000 张字母图。固定模型后，最高噪声档的自生成样本均值为 80.54%，按版面读图为 80.00%，按像素扰动重新配对为 70.25%，补图 28 的硬件曲线约为 70.75%。分组是事后推断。继续核验需取得原始样本编号、加噪图片和四路输出，先核实分组，再比较逐图读数。[复跑和证据范围](../comparison/fig27/README.md)

- **学习入口**。从第 1 节的预处理开始。第 2 节沿同一张图追踪阵列响应，第 3 节进入识别训练。四字母和 Fashion-MNIST 各自使用独立的输入、模型和评价指标。
- **实验进度**。MNIST 六种输入共 300 个历史准确率点吻合。四字母的 36 个二值权重和 16 项理论电压吻合。Fashion-MNIST 两列共 40 个评估点吻合，阵列峰值为 80.23%。四字母高噪声实验新增[输入分组核验](../comparison/fig27/README.md)。[对照实验报告](../comparison/README.md)
- **按需打开材料**。先读本页对应的小节，再按链接读代码和证据。查历史过程用独立版日志，复跑对照用作者附件报告。仅阅读代码和结果时，仓库文件已足够。[独立版过程记录](reproduction_log.md) · [对照复跑步骤](../comparison/README.md#4-复跑与交接)

| 完整讲解 | 可以顺着算的例子 |
| --- | --- |
| [1. preprocess.py](../comparison/preprocess.md) | 数字 7 的相同笔画位置为什么会有不同亮度 |
| [2. feps_array.py](code_walkthrough/feps_array.md) | 同一个像素在五种极化与脉冲条件下输出什么 |
| [3. mnist_recognition.py](code_walkthrough/mnist_recognition.md) | 同一套权重怎样给三种数字 7 输入打分 |
| [4. letter_recognition.py](code_walkthrough/letter_recognition.md) | 一个权重符号怎样让 N 端多出 4.8 V |
| [5. fashion_recognition.py](code_walkthrough/fashion_recognition.md) | 连续目标什么时候跨越量化档位 |
| [附录 · 数据下载和对照脚本](code_walkthrough/data_and_checks.md) | 文件校验、五个对照脚本及各自输出 |

```text
MNIST 官方图像
├─ 训练集 → preprocess.py → train.npz ───────────────────┐
└─ 测试集 → preprocess.py → test.npz（随机亮度）──────────┤
                                     └→ feps_array.py ─┤
                                        五组阵列输出     ↓
                                               mnist_recognition.py
四张 3×3 字母图 → letter_recognition.py → 权重、电压与噪声统计
Fashion-MNIST → fashion_recognition.py → 软件对照与 16 档阵列仿真
```

数据入口 `scripts/download_datasets.py` 下载和核验两套官方数据。`verify_files()` 对比下载归档的 MD5，再从归档解压一份数据流，与磁盘上的 IDX 用 SHA-256 比对。`verify_split()` 检查每套 60,000 张训练图、10,000 张测试图、28×28 和标签类型。这里的 IDX 是数据集的二进制格式，`data/` 保存原始输入，`results/` 保存派生数组、模型和统计。[下载脚本](../scripts/download_datasets.py#L25-L81) · [数据集报告](dataset_report.md)

## 1. preprocess.py｜一张图如何变成两种输入

阅读顺序是 `main() → load_settings() → prepare()`。`prepare()` 读取训练集和测试集，把处理结果分别写到 `train.npz`、`test.npz`。测试文件还保存布尔掩码，`metadata.json` 记录参数和软件版本。[入口函数](../src/preprocess.py#L129-L141) · [保存逻辑](../src/preprocess.py#L77-L124)

| 步骤 | 独立版 | 作者代码 |
| --- | --- | --- |
| 训练图像 | `normalize()` 将灰度除以 255，保留灰度变化 | `main_mlp.py` 的 `ThresholdToTensor` 取原始灰度 `> 128` 的位置为 1 |
| 测试前景 | 归一化后 `> 0.5`，对 8 位整数等价于 `>= 128` | `preprocessed_origin.py` 直接用原始灰度 `>= 128` |
| 测试亮度 | 只给前景抽样，NumPy PCG64 种子 42。亮度为 1、0.67、0.23、0.11 | 逐像素抽样后乘前景值，使用 Python random。亮度为 1、0.664、0.2322、0.1073，生成脚本未显式设置种子 |

在 `randomize_foreground()` 里，`choices` 保存四档亮度的下标。抽到 `1` 就取第二档。`randomized[foreground] = values[choices]` 按掩码把选出的亮度写回像素位置，背景保留为 0。训练中灰度 128 在独立版为约 0.502，在作者版为 0。测试时两边都保留它。实测 1 万张测试图的前景掩码完全一致，亮度分配不同。[归一化与布尔索引](../src/preprocess.py#L45-L63) · [训练和测试图片、作者行号与像素实例](../comparison/preprocess.md)

以测试集第 0 张数字 7 为例。从 0 起算，像素 `(8, 10)` 的原始灰度是 254，独立版抽到 0.23，作者存档抽到 0.2322。两边都属于前景，各自使用对应的亮度。第 2 节接着看这个像素的阵列输出。[样本图](../comparison/preprocess.png)

## 2. feps_array.py｜从亮度查到光伏电压

`read_figure_3g()` 从 Excel 的 Fig. 3g 读出各极化状态和光强的电压时间序列。`measure_peaks()` 找到按时间排列的脉冲峰，记录峰时、电压和源单元格。`simulate()` 用像素亮度找到对应光强，把指定脉冲的峰值电压与 3 V 比较，严格大于 3 V 输出 1。结果包含状态 I 的第 1、3、6 脉冲，以及状态 II、III 的第 6 脉冲。[读取与峰值](../src/feps_array.py#L70-L122) · [阵列模拟](../src/feps_array.py#L125-L150) · [配置](../configs/mnist_feps_array.toml)

例如独立版第 0 张图的像素 `(8, 10)` 抽到亮度 0.23，对应 34 mW/cm²。状态 I 第 1 次脉冲约 2.493 V，输出 0。第 3 次约 4.422 V，输出 1。第 1 节的 0.5 用于判断原图笔画，这一节的 3 V 用于判断阵列响应。[每档电压与源单元格](../results/mnist_feps_array/response.csv)

作者的三个 `preprocessed_Pulse=*.py` 脚本直接对亮度档位做判断，条件随状态和脉冲而变。对照脚本用附件同一份随机亮度图重建五组阵列输出，逐像素与附件吻合。[输出核验代码](../comparison/check_mnist_letters.py) · [输入与档位对照](../comparison/README.md#1-mnist-的第-20-批为什么差了-4911-个百分点)

## 3. mnist_recognition.py｜同一分类器怎么公平比较六种输入

`load_inputs()` 校验阵列来源的测试文件哈希和标签顺序，再将图像展平为 784 个像素。`train_readout()` 训练一个带偏置的 784→10 线性分类器，每批 20 张。`accuracy()` 用同一份模型权重和测试标签分别评估随机亮度图与五组阵列图。六条曲线显示输入变化带来的差异。[输入校验](../src/mnist_recognition.py#L58-L104) · [训练与评估](../src/mnist_recognition.py#L107-L146)

作者的 `main_mlp.py` 用二值训练图，从 0 开始计批并在第一次更新后记第一条测试准确率。因此论文图标为 20 的 20.21% 对应作者第 1 次更新。独立版第 20 次更新得到 69.32%。对齐二值训练、采样顺序与作者存档测试图后，`check_sampling.py` 重放了六条曲线的 300 个点。状态 I 六脉冲的图表末点另有取值差异，见逐点说明。[更新次数对齐](../comparison/mnist_alignment.csv) · [300 点重放](../comparison/sampling.csv) · [图表例外](../comparison/README.md#1-mnist-的第-20-批为什么差了-4911-个百分点)

## 4. letter_recognition.py｜从 4×9 权重到四个输出电压

`PATTERNS` 将 S、C、N、U 展平成四行、每行九个像素。`train()` 在四张干净图上做 15 次全批量更新，得到 4×9 连续权重。`run()` 以 −0.2 作阈值，得到 ±1 权重。`array_voltages()` 将像素强度转成光强和单像素电压，乘符号后按输出神经元求和。`evaluate_noise()` 在测试输入加入高斯噪声并截断至 [0,1]，各有噪声档位使用 400 张图。[训练与读出](../src/letter_recognition.py#L22-L95) · [二值化和对照](../src/letter_recognition.py#L122-L142)

作者 `ANN_classification.py` 用种子 42 的正态随机初始化和学习率 0.2。控制实验中，只对齐初始化就从 35/36 提升到 36/36 个符号一致，同时对齐学习率则复现连续权重。干净测试的 16 个理论电压吻合。噪声标准差 0.5 时，自生成样本的种子 42 得到 81.25%。改用补图 27 的近似像素，按扰动强度重组后，同一读出模型得到 70.25%，论文硬件曲线约为 70.75%。仍缺原始样本编号和硬件读数。[四组权重对照](../comparison/letters.csv) · [补图 27 的输入分组](../comparison/fig27/README.md)

## 5. fashion_recognition.py｜权重怎样落到 16 个档位

`calibration()` 从 Fig. 5f 提取 16 档电压。`fit()` 用相同的训练批次更新软件权重和阵列的连续目标。`program_states()` 把阵列的连续目标映射到最近的档位，阵列前向只使用该档位对应的数值。独立版训练 20 个完整轮次，每轮评估一次。[标定与输入](../src/fashion_recognition.py#L27-L59) · [离散状态与训练](../src/fashion_recognition.py#L62-L108)

作者 `main.py` 和 `quantify_net.py` 用归一化阈值 0.32、归一化 16 档权重、Xavier 正态阵列初始化和 SGD 动量 0.9。训练 2 个完整轮次，每轮评估 10 次。对齐训练并在 GPU 上按 16 张一批评估时，20 个软件点和 20 个阵列点全部与附件数值一致。阵列第 18 个评估点达 80.23%，末次为 79.74%。末次使用 8 档是本次对照仿真的统计。[量化和训练对照](../comparison/README.md#3-fashion-mnist-的-20-个点和-16-个状态) · [逐点评估与状态计数](../comparison/autograd_batch16.csv)

## 后续讲解如何接到这一页

每讲一个模块，在对应章节补上代码入口、输入与输出、一个可手算或能在 CSV 核对的例子、作者实现差异及证据。详细推导可以单独放文件并从这里链接。新实验的原始过程和复跑参数写到实验记录，交接时保留当前分支、所读章节和待核验的问题。[实验记录模板](experiment_template.md) · [Agent 接手说明](../AGENTS.md)

将下列一句交给有仓库读取权限的 agent 即可继续。

> 请在 FE-PS-Reproduction 的 comparison/author-code 分支阅读 docs/code_walkthrough.md。沿着上次所读的模块继续讲解，结合对应代码、一个实际数值和已有证据。以 v1.0-independent 为独立基线，以 v2.0-author-comparison 为对照实验快照。
