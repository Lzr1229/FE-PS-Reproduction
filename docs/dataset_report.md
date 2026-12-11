# FE-PS 数据集检查报告

检查日期为 2026-12-09。使用 Python 3.14.7 和 torchvision 0.28.0+cu132 读取官方训练与测试划分。

| 数据集 | 原始文件目录 | 训练图像 / 标签 | 测试图像 / 标签 | 单张尺寸 |
| --- | --- | ---: | ---: | --- |
| MNIST | `data/MNIST/raw` | 60,000 / 60,000 | 10,000 / 10,000 | 28 × 28 |
| Fashion-MNIST | `data/FashionMNIST/raw` | 60,000 / 60,000 | 10,000 / 10,000 | 28 × 28 |

## 像素和标签

四个数据划分的原始图像均为 8 位灰度，加载后的像素张量均为 `torch.uint8`，实测最小值为 0，最大值为 255。每个划分都包含标签 0–9，每张图像对应一个标签。IDX 标签以无符号 8 位整数存储，torchvision 加载的标签张量为 `torch.int64`。

| 标签 | MNIST 训练集 | MNIST 测试集 | Fashion-MNIST 训练集 | Fashion-MNIST 测试集 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5,923 | 980 | 6,000 | 1,000 |
| 1 | 6,742 | 1,135 | 6,000 | 1,000 |
| 2 | 5,958 | 1,032 | 6,000 | 1,000 |
| 3 | 6,131 | 1,010 | 6,000 | 1,000 |
| 4 | 5,842 | 982 | 6,000 | 1,000 |
| 5 | 5,421 | 892 | 6,000 | 1,000 |
| 6 | 5,918 | 958 | 6,000 | 1,000 |
| 7 | 6,265 | 1,028 | 6,000 | 1,000 |
| 8 | 5,851 | 974 | 6,000 | 1,000 |
| 9 | 5,949 | 1,009 | 6,000 | 1,000 |

## 文件完整性

两个数据集各有 4 个 gzip 归档和 4 个解压后的 IDX 文件。所有归档的 MD5 与 torchvision 随附的期望值一致，每个 IDX 文件的 SHA-256 与对应归档的解压内容一致。

| 数据集 | IDX 文件 | gzip 归档 MD5 | IDX 文件 SHA-256 |
| --- | --- | --- | --- |
| MNIST | `train-images-idx3-ubyte` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` | `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db` |
| MNIST | `train-labels-idx1-ubyte` | `d53e105ee54ea40749a09fcbcd1e9432` | `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5` |
| MNIST | `t10k-images-idx3-ubyte` | `9fb629c4189551a2d022fa330f9573f3` | `0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7` |
| MNIST | `t10k-labels-idx1-ubyte` | `ec29112dd5afa0611ce80d1b7f02629c` | `ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2` |
| Fashion-MNIST | `train-images-idx3-ubyte` | `8d4fb7e6c68d591d4c3dfef9ec88bf0d` | `c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888` |
| Fashion-MNIST | `train-labels-idx1-ubyte` | `25c81989df183df01b3e8a0aad5dffbe` | `bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9` |
| Fashion-MNIST | `t10k-images-idx3-ubyte` | `bef4ecab320f06d8554ea6380940ec79` | `5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b` |
| Fashion-MNIST | `t10k-labels-idx1-ubyte` | `bb300cfdad3c16e7a12a480ee83cd310` | `0402a96d92fd2663957122ceb108a494c5af83dab82d92729df917d7dec38c34` |

## 下载和样本验证

- [下载脚本](../scripts/download_datasets.py) 从脚本位置推导数据根目录。首次运行通过 `download=True` 下载到临时子目录，校验后将对应数据集目录移入正式位置。Fashion-MNIST 优先使用发布方 Zalando 的 HTTPS 归档。[MNIST 加载接口](https://docs.pytorch.org/vision/0.28/generated/torchvision.datasets.MNIST.html) · [Fashion-MNIST 加载接口](https://docs.pytorch.org/vision/0.28/generated/torchvision.datasets.FashionMNIST.html) · [Fashion-MNIST 发布页](https://github.com/zalandoresearch/fashion-mnist)
- 第二次运行直接读取并校验现有数据。16 个文件的路径、字节数与修改时间均与运行前一致。若已有数据缺文件或校验失败，脚本报告错误并保留现有目录。
- 四个划分的第 0 张图像均成功读取为 28 × 28 的 Pillow `L` 模式图像。训练集预览使用 MNIST 的数字 5 和 Fashion-MNIST 的短靴（标签 9）。显示范围为 0–255，采用最近邻放大。预览保存在 [figures/dataset_samples.png](../figures/dataset_samples.png)。

