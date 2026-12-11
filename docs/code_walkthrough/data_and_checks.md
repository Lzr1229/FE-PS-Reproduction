# 附录 · 数据下载和对照验证脚本

本页帮助从仓库找到输入校验和判断证据。完整环境清单、下载哈希、恢复步骤与实验命令都各有记录。[返回导读](../code_walkthrough.md) · [环境](../environment_report.md) · [独立版恢复](../restore.md) · [对照版复跑](../../comparison/README.md#4-复跑与交接)

## 1. download_datasets.py 负责哪些事

`main()` 依次准备 MNIST 和 Fashion-MNIST。得到新数据时，`prepare_dataset()` 先在同一父目录的临时位置下载并验证，全部通过后才将目录移到正式路径。目标已存在时走核验分支。Fashion-MNIST 子类把发布者的 HTTPS 地址放到下载镜像列表前面。[下载入口](../../scripts/download_datasets.py#L84-L114) · [下载镜像](../../scripts/download_datasets.py#L17-L22)

`verify_files()` 对每个 gzip 归档核对 MD5，再把归档解压内容的 SHA-256 与已存在的 IDX 比较。这两层分别检查下载的归档和程序将要读取的原始文件。`verify_split()` 检查数量、维度、类型、标签范围和一张 PIL 灰度样本。`verify_dataset()` 会报告优先加载旧 `processed/*.pt` 缓存的情况，以保证检查的 IDX 就是当前数据来源。[文件与数组校验](../../scripts/download_datasets.py#L25-L81)

例如 MNIST 测试图像文件中的 10,000 张图给出 `10000×28×28 = 7,840,000` 字节的 uint8 像素，加上 16 字节 IDX 头，原始文件总计 7,840,016 字节。IDX 图像与标签分别存储，加载时按同一位置配对。Fashion-MNIST 测试每类 1,000 张。MNIST 测试的数字 7 有 1,028 张。各自类别编号的样本量应查本数据集的表。[文件哈希和类别统计](../dataset_report.md) · [数据预览](../../figures/dataset_samples.png)

## 2. comparison 中各脚本回答什么问题

这里的核验使用作者附件中的数值、表格或图片，并结合独立版代码做控制实验。作者脚本位置、公开下载地址、ZIP 校验值和各项结果的复跑方法见报告。[来源与复跑](../../comparison/README.md)

| 脚本 | 读法 | 生成的证据 |
| --- | --- | --- |
| [check_mnist_letters.py](../../comparison/check_mnist_letters.py) | 先逐列对论文 4e/4f 横轴和作者存档，再比较附带的二值图。后半部做 MNIST 初步训练对照和四字母的两种初始化 × 两种学习率 | [mnist_alignment.csv](../../comparison/mnist_alignment.csv)、[mnist_steps.csv](../../comparison/mnist_steps.csv)、[letters.csv](../../comparison/letters.csv) |
| [check_sampling.py](../../comparison/check_sampling.py) | 固定评估用的存档图像，从四组重放参数看抽样顺序和输入二值化的作用 | [sampling.csv](../../comparison/sampling.csv) |
| [check_noise.py](../../comparison/check_noise.py) | 四字母取 0 到 999 的种子，每个标准差固定同批样本，比较符号线性模型与低光插值电压模型 | [noise.csv](../../comparison/noise.csv) |
| [check_fashion.py](../../comparison/check_fashion.py) | 默认逐步改变输入、量化表、初始化和动量。目标文件名以 autograd 开头时用自动微分，含 batch16 时按 16 张评估 | [fashion.csv](../../comparison/fashion.csv)、[autograd.csv](../../comparison/autograd.csv)、[autograd_batch16.csv](../../comparison/autograd_batch16.csv) |
| [plot_preprocess.py](../../comparison/plot_preprocess.py) | 读取独立版 NPZ 与作者存档图片，逐像素比较前景掩码，绘制训练和测试样本 | [preprocess.png](../../comparison/preprocess.png) |

`mnist_alignment.csv` 的准确率是 0–1 的比例，`difference_pp` 的单位是百分点。`sampling.csv` 中 `delta_pp` 也是百分点。Fashion 对照文件的 `array_pct` 和 `software_pct` 已按 0–100 记录百分比，独立版 `accuracy.csv` 用 0–1 比例。在字母实验中，`results/letter_recognition/noise.csv` 是单种子基线，`comparison/noise.csv` 是多种子对照。[MNIST 对齐结果](../../comparison/mnist_alignment.csv) · [Fashion 百分比表](../../comparison/autograd_batch16.csv) · [独立版 Fashion 表](../../results/fashion_recognition/accuracy.csv)

## 3. 从证据回到代码

拿到一个数值时，先确认它是独立运行、作者存档、对作者存档输入的重放，还是论文硬件实测。再确认样本数、分支与标签、实际完成的更新次数、峰值或末次、准确率单位。需要复跑时按相应指南准备数据并指定新输出位置。对照脚本的保存方式会拒绝覆盖已有同名输出。[独立版报告](../independent_reproduction.md) · [对照版证据与限制](../../comparison/README.md)
