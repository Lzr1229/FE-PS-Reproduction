"""Plot the two MNIST paths from saved arrays without running external programs."""
import hashlib
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("preprocess.png")
data = root / "data/MNIST/raw"
prepared = root / "results/processed_data/mnist"
zip_path = root.parent / "FE-PS_author_reference/PMC12796322_MOESM3.zip"
if hashlib.sha256(zip_path.read_bytes()).hexdigest() != "1aefc273ebae23f6df5cbd2afe5e6263b6094635fca0edad7827e71b5586bcc1":
    raise ValueError("Unexpected reference archive")

with zipfile.ZipFile(zip_path) as z:
    name = next(s for s in z.namelist() if s.endswith("/fourstates_origin_data"))
    buf = z.read(name)
count = 10000 * 28 * 28
offset = len(buf) - 4 * count
assert 250 < offset < 500 and b"FloatStorage" in buf[:offset]
assert int.from_bytes(buf[offset-8:offset], "little") == count
author_test = np.frombuffer(buf, dtype="<f4", offset=offset).reshape(-1,28,28)
train = np.fromfile(data/"train-images-idx3-ubyte", "u1", offset=16).reshape(-1,28,28)
test = np.fromfile(data/"t10k-images-idx3-ubyte", "u1", offset=16).reshape(-1,28,28)
with np.load(prepared/"train.npz",allow_pickle=False) as split:
    ours_train = split["images"][0]
    assert split["labels"][0] == 5 and np.array_equal(ours_train,train[0].astype("f4")/255)
with np.load(prepared/"test.npz",allow_pickle=False) as split:
    mask = split["foreground_mask"]
    ours_test = split["images"][0]
    assert split["labels"][0] == 7
    assert np.array_equal(test >= 128, mask) and np.array_equal(mask,author_test > 0)
print("mask size / foreground / first image",mask.size,mask.sum(),mask[0].sum())
print("raw 128 in train and test",(train == 128).sum(),(test == 128).sum())
for r,c in [(7,6),(8,7),(8,8),(8,9),(8,10)]:
    print((r,c),test[0,r,c],ours_test[r,c],author_test[0,r,c])

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"]
fig,axes = plt.subplots(2,3,figsize=(9.6,6.4))
fig.subplots_adjust(left=.075,right=.96,top=.86,bottom=.094,wspace=.21,hspace=.38)
panels = [
    (train[0]/255, "训练集原图", "数字 5  ·  灰度 0–255"),
    (ours_train, "独立版训练输入", "除以 255，保留笔画深浅"),
    (train[0] > 128, "作者训练输入", "灰度 > 128 取 1，其余取 0"),
    (mask[0], "双方的测试前景", "数字 7  ·  71 个前景像素"),
    (ours_test, "独立版测试输入", "种子 42，前景逐点抽样"),
    (author_test[0], "作者保存的测试输入", "从附件读取实际抽样结果"),
]
for i,(ax,(arr,title,caption)) in enumerate(zip(axes.flat,panels)):
    ax.imshow(arr,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title,color=["#253951","#00675D","#924210"][i%3],fontsize=14,pad=9)
    ax.text(.5,-.055,caption,ha="center",va="top",transform=ax.transAxes,fontsize=10,color="#384A61")
fig.text(.515,.968,"MNIST  |  同一张图，两条处理路径",ha="center",va="top",fontsize=17,color="#162B48")
with output.open("xb") as stream:
    fig.savefig(stream,format="png",dpi=130,facecolor="white")
