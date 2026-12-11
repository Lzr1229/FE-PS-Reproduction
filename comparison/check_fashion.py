"""Isolated CPU diagnostic. Read numerical calibration only, never import external code."""
import ast
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import openpyxl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "FE-PS_author_reference" / "PMC12796322_MOESM3.zip"
OUT = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / "fashion.csv"
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == "1aefc273ebae23f6df5cbd2afe5e6263b6094635fca0edad7827e71b5586bcc1"
torch.set_num_threads(1)
with zipfile.ZipFile(ARCHIVE) as archive:
    def member(name):
        return archive.read(next(n for n in archive.namelist() if n.endswith("/" + name)))
    nodes = ast.parse(member("quantify_net.py")).body
    lut = torch.tensor(next(ast.literal_eval(n.value) for n in nodes
                       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "arr"))
    log = openpyxl.load_workbook(io.BytesIO(member("LK_BINARY_result.xlsx")), read_only=True, data_only=True)
    reported = list(log.worksheets[0].values)[1:]
    log.close()
book = openpyxl.load_workbook(ROOT / "41467_2025_67103_MOESM5_ESM.xlsx", read_only=True, data_only=True)
source = list(book["Fig. 5f"].values)[1:]
book.close()
volts = torch.tensor(min(source, key=lambda r: abs(r[0]-20))[1:17])
assert len(lut) == 16 and (lut.diff() < 0).all()

def read(split, kind, offset):
    raw = ROOT / "data" / "FashionMNIST" / "raw" / f"{split}-{kind}-idx{3 if offset == 16 else 1}-ubyte"
    return torch.frombuffer(bytearray(raw.read_bytes()), dtype=torch.uint8, offset=offset)

x = read("train", "images", 16).reshape(60000,784)
y = read("train", "labels", 8).long()
test = read("t10k", "images", 16).reshape(10000,784)
truth = read("t10k", "labels", 8).long()
torch.manual_seed(41)
sw0 = torch.nn.Linear(784,10,bias=False).weight.detach()
start = torch.nn.Linear(784,10,bias=False).weight.detach()
torch.nn.init.xavier_normal_(start)
# Consume loader seeds for both evaluations after each of ten checkpoints.
orders = []
for epoch in range(2):
    orders.append(torch.cat(list(DataLoader(range(len(x)),batch_size=16,shuffle=True))).view(-1,16))
    for _ in range(20):
        iter(DataLoader(range(len(test)),batch_size=16))
assert all(torch.unique(o).numel()==60000 for o in orders)

@torch.no_grad()
def run(name, threshold, levels, init, momentum, writer):
    data, validation = (x > threshold*255).float(), (test > threshold*255).float()
    sw = sw0.clone()
    w = start.clone() if init else torch.full_like(sw, levels[levels.abs().argmin()])
    v = torch.zeros_like(w)
    vs = torch.zeros_like(sw)
    # Voronoi boundaries give the nearest state in descending order.
    boundaries = ((levels[1:]+levels[:-1])/2).flip(0)
    def indices():
        return 15 - torch.bucketize(w, boundaries, right=True)
    def grad(a, b, weight):
        error = (a @ weight.T).softmax(1)
        error[torch.arange(len(b)),b] -= 1
        return (error.T @ a) / len(b)
    def score(weight):
        return (validation @ weight.T).argmax(1).eq(truth).sum().item()/100
    peak = 0
    for epoch, order in enumerate(orders):
        for j, batch in enumerate(order,1):
            a,b = data[batch], y[batch]
            g = grad(a,b,levels[indices()])
            if levels is lut:
                g[w.abs()>1] = 0
            v.mul_(momentum).add_(g)
            w.add_(v,alpha=-0.002)
            if levels is volts:
                w.clamp_(levels[-1],levels[0])
            vs.mul_(momentum).add_(grad(a,b,sw))
            sw.add_(vs,alpha=-0.002)
            if j % 375 == 0:
                k = epoch*10+j//375
                ids = indices()
                count = torch.bincount(ids.flatten(),minlength=16).tolist()
                assert sum(count)==7840
                acc = score(levels[ids])
                peak = max(peak,acc)
                writer.writerow([name,k,375*k,score(sw),acc,*reported[k-1][-2:],*count])
    print(name,"peak",peak,"last",acc,"states",count,flush=True)

def check_autograd(device, writer):
    """Cross-check manual gradients against PyTorch and direct 16-way distances."""
    levels = lut.to(device)
    inputs = (x > 81).float().to(device)
    labels = y.to(device)
    images = (test > 81).float().to(device)
    actual = truth.to(device)
    weight = torch.nn.Parameter(start.clone().to(device))
    software = torch.nn.Parameter(sw0.clone().to(device))
    opt = torch.optim.SGD([weight,software], lr=.002, momentum=.9)
    def encode():
        return (weight.detach().clamp(-1,1).unsqueeze(-1)-levels).abs().argmin(-1)
    def evaluate(matrix):
        if "batch16" in OUT.name:
            outputs = torch.cat([F.linear(part,matrix) for part in images.split(16)])
        else:
            outputs = F.linear(images,matrix)
        return outputs.argmax(1).eq(actual).sum().item()/100
    scores = []
    for epoch, order in enumerate(orders):
        for j, batch in enumerate(order.to(device).unbind(),1):
            opt.zero_grad(set_to_none=True)
            a, b = inputs[batch], labels[batch]
            # Evaluate at the exact discrete values, pass gradients inside [-1,1].
            bounded = weight.clamp(-1,1)
            discrete = levels[encode()] + (bounded - bounded.detach())
            loss = sum(F.cross_entropy(F.linear(a,m),b) for m in (discrete,software))
            loss.backward()
            opt.step()
            if j % 375 == 0:
                k = epoch*10+j//375
                with torch.no_grad():
                    ids = encode()
                    count = torch.bincount(ids.flatten(),minlength=16).tolist()
                    scores.append(evaluate(levels[ids]))
                    writer.writerow(["autograd_"+device,k,375*k,evaluate(software),scores[-1],*reported[k-1][-2:],*count])
    print(device, "peak",max(scores),"last",scores[-1],"states",count,flush=True)


with OUT.open("x",newline="",encoding="utf-8") as f:
    writer=csv.writer(f)
    writer.writerow(["case","point","updates","software_pct","array_pct","published_software_pct","published_array_pct",*[f"state_{k}" for k in range(1,17)]])
    if OUT.name.startswith("autograd"):
        devices = ["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in (devices[-1:] if "batch16" in OUT.name else devices):
            check_autograd(device,writer)
        sys.exit(0)
    for spec in [("voltage",.5,volts,False,0), ("threshold",.32,volts,False,0),
                 ("table",.32,lut,False,0), ("xavier",.32,lut,True,0),
                 ("aligned",.32,lut,True,.9), ("voltage_momentum",.32,volts,True,.9)]:
        run(*spec,writer)
