# 从私有发布包恢复并复跑

适用于 `v1.0-independent`。只读代码、实验曲线和排查记录时，直接查看 Git 即可。复跑需要访问[同一版本的私有附件](https://github.com/Lzr1229/FE-PS-Reproduction/releases/tag/v1.0-independent)。有些 agent 只能读 Git 文件，取不到附件时应说明缺少哪些输入。

## 1. 取得已校验的快照

在已登录 GitHub CLI 且可读取本仓库的机器上，从 Git 仓库根目录执行以下 PowerShell 命令。使用从未创建过的目录名。下载后先检查仓库中记录的固定 SHA-256，再解压。也可以通过上方链接手工获取同名 ZIP 和校验文件。GitHub 自动生成的 Source code 压缩包只包含 Git 文件。

```powershell
$ErrorActionPreference = 'Stop'
$repo = 'Lzr1229/FE-PS-Reproduction'
$tag = 'v1.0-independent'
$name = 'FE-PS_independent_20261211_195732.zip'
$expected = 'd32801c52e7b558c36e121e12c08f025f2c113766ca973a67b1c167eba2a5006'
$run = (New-Item -ItemType Directory -Path './runs/replay-001').FullName
gh release download $tag --repo $repo --pattern "$name*" --dir $run
if ($LASTEXITCODE -ne 0) { throw 'Release download failed' }
$zip = Join-Path $run $name
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'ZIP mismatch' }
if (((Get-Content -LiteralPath "$zip.sha256" -Raw) -split '\s+')[0] -ne $expected) { throw 'Checksum mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath "$run/snapshot"
$project = Join-Path $run 'snapshot/program'
$book = '41467_2025_67103_MOESM5_ESM.xlsx'
if ((Get-FileHash -LiteralPath "$project/$book").Hash -ne '16f16ab216fa1f9986fbcc1074784febe119c0c9d389a44e791239ba0c099009') { throw 'Workbook mismatch' }
```

快照含 `program/`、两份论文 PDF 和 `MANIFEST.json`。其中 57 个原文件的散列可逐一复核。ZIP 保留初始报告中的本地路径，复跑请使用下面的相对路径。补写的过程记录、交接指南及通用路径版报告以 Git 为准。不要将该快照直接展开到工作仓库。

## 2. 从原始数据重新生成结果

下面的命令在新的 `fresh` 目录内使用当前检出版本的代码，复制完整快照中的数据与工作簿，保留原输出作对照。复核初始实现时先确认自己检出的是基准标签。若已在新分支修改代码，请记录具体提交。

Windows 下的解释器变量沿用基准机安装布局。其他机器把它指向已核对的解释器。环境版本见[环境报告](environment_report.md)和[辅助依赖](../requirements.txt)。原机无须安装依赖。遇到 Python 或 PyTorch 版本冲突先查明原因。

```powershell
$pythonPath = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
& $pythonPath -c "import sys, torch, torchvision; print(sys.version, torch.__version__, torchvision.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'Check Python environment' }
$work = (New-Item -ItemType Directory -Path "$run/fresh").FullName
Copy-Item -LiteralPath './src','./configs','./scripts' -Destination $work -Recurse
Copy-Item -LiteralPath "$project/data","$project/$book" -Destination $work -Recurse
foreach ($script in @('scripts/download_datasets.py','src/preprocess.py','src/feps_array.py','src/mnist_recognition.py','src/letter_recognition.py','src/fashion_recognition.py')) {
    & $pythonPath (Join-Path $work $script)
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
```

下载脚本会校验已有原始文件。若打算从发布方重新下载两个数据集，复制工作簿时省略 `"$project/data",` 即可。没有 ZIP 时也可从[论文页面](https://doi.org/10.1038/s41467-025-67103-x)取得 Source Data 工作簿并核对上面的哈希，保留文件原名。三个实验需要的工作簿均为 MOESM5，论文 PDF 无须传给程序。

## 3. 如何核对复跑

| 位置（相对 fresh/results） | 预期观测 | 第一次出现差异时检查 |
| --- | --- | --- |
| processed_data/mnist | 60,000 个训练标签，10,000 个测试标签。首张测试图为 7，前景 71 个像素 | 训练集是否仅做归一化，测试集阈值、PCG64 种子和像素顺序 |
| mnist_feps_array/response.csv | 5 种条件各有 4 个非零亮度和 1 个暗态，共 25 行数据 | 工作簿哈希、峰值所在单元格、严格大于 3 V 的比较方式 |
| mnist_recognition/accuracy.csv | 0 到 980 每 20 批记录一次。末次状态 I 六次脉冲为 0.8992 | 预处理输入哈希、样本顺序、批次定义与线性层初始化 |
| letter_recognition/noise.csv | 标准差 0.5 时，独立二值阵列为 360/400 | 噪声样本是否共用，是否把图 6e 权重重放当成独立训练 |
| fashion_recognition/accuracy.csv | 第 11 轮阵列 0.7559，第 20 轮 0.7344 | 检查是否混用了软件列、峰值轮和保存模型的末轮 |

同环境复跑可先按文件哈希比对。若跨平台出现换行或数值库差异，再逐行比较 CSV 数值并记录最大误差。

```powershell
foreach ($file in @('mnist_feps_array/response.csv','mnist_recognition/accuracy.csv','letter_recognition/noise.csv','letter_recognition/voltages.csv','fashion_recognition/accuracy.csv')) {
    $same = (Get-FileHash "$project/results/$file").Hash -eq (Get-FileHash "$work/results/$file").Hash
    [PSCustomObject]@{ File = $file; Identical = $same }
}
```

若只需重跑下游识别，可以直接进入快照的 program 目录，按[三项实验记录末尾](independent_reproduction.md)使用新的 `--output`。MNIST 识别固定从项目的默认路径读取上游数组，单独改预处理输出位置不会同步改变读取路径。修改预处理或阵列条件时建议用第 2 节的全新目录。
