"""Audit the released numerical artefacts without importing author code or unpickling objects."""
import csv
import hashlib
import io
import pickletools
import sys
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import torch
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
import letter_recognition as letters

ZIP = ROOT.parent / "FE-PS_author_reference" / "PMC12796322_MOESM3.zip"
assert hashlib.sha256(ZIP.read_bytes()).hexdigest() == "1aefc273ebae23f6df5cbd2afe5e6263b6094635fca0edad7827e71b5586bcc1"
source = zipfile.ZipFile(ZIP)
out = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
out.mkdir(exist_ok=True)
def read(suffix):
    matches=[n for n in source.namelist() if n.endswith(suffix)]
    assert len(matches)==1, matches
    return source.read(matches[0])

def table(name, rows):
    with (out/name).open("x",newline="",encoding="utf-8") as dest:
        csv.writer(dest).writerows(rows)

def history(suffix):
    stream=io.BytesIO(read("/准确率历史"+suffix+"_batch=20"))
    for _ in range(4):
        ops=list(pickletools.genops(stream))
    numbers=[v for op,v,_ in ops if op.name=="BINFLOAT"]
    assert len(numbers)==450 and min(numbers)>=0 and max(numbers)<=1
    return np.array(numbers)

def array(name):
    # Old Torch storage has an element count immediately before its raw payload.
    b=read("/"+name+"_data")
    n=10000*784
    pos=len(b)-n*4
    assert 250<pos<500 and b"FloatStorage" in b[:pos]
    assert int.from_bytes(b[pos-8:pos],"little")==n
    return np.frombuffer(b,dtype="<f4",offset=pos).reshape(10000,784)

book=openpyxl.load_workbook(ROOT/"41467_2025_67103_MOESM5_ESM.xlsx",read_only=True,data_only=True)
charts={key:np.asarray(list(book["Fig. 4"+key].values)[1:],float) for key in ("e","f")}
book.close()
tests=[("e",1,"_origin"),("e",2,"_pulse=1"),("e",3,"_pulse=3"),("e",4,"_pulse=6"),
       ("f",1,"_origin"),("f",2,"_pulse=6"),("f",3,"-25V_pulse=6"),("f",4,"-50V_pulse=6")]
rows=[["figure","series","batch_label","updates_by_index","paper","archive","difference_pp"]]
for key,col,series in tests:
    original=history(series)
    for idx,(batch,score) in enumerate(charts[key][1:,[0,col]]):
        rows.append([key,series,int(batch),1+20*idx,score,original[idx],round((score-original[idx])*100,6)])
    diff=np.flatnonzero(charts[key][1:,col]!=original[:49])
    print(key,series,"matches",49-len(diff),"mismatched labels",((diff+1)*20).tolist())
table("mnist_alignment.csv",rows)
rawdir=ROOT/"data/MNIST/raw"
raw_test=np.fromfile(rawdir/"t10k-images-idx3-ubyte",np.uint8,offset=16).reshape(-1,784)
origin=array("fourstates_origin")
assert np.array_equal(origin>0,raw_test>=128)
print("test foreground count",np.count_nonzero(origin),"levels",np.unique(origin))
for key,t in {"200V_fourstates_pulse=1":.5,"200V_fourstates_pulse=3":.2,"200V_fourstates_pulse=6":0,
              "-25V_fourstates_pulse=6":.2,"-50V_fourstates_pulse=6":.9}.items():
    print(key,"differing pixels",np.count_nonzero((origin>t)!=array(key)))

torch.set_num_threads(1)
x=torch.from_numpy(np.fromfile(rawdir/"train-images-idx3-ubyte",np.uint8,offset=16).reshape(-1,784))
y=torch.from_numpy(np.fromfile(rawdir/"train-labels-idx1-ubyte",np.uint8,offset=8)).long()
truth=torch.from_numpy(np.fromfile(rawdir/"t10k-labels-idx1-ubyte",np.uint8,offset=8)).long()
own=torch.from_numpy(np.load(ROOT/"results/processed_data/mnist/test.npz")["images"].reshape(-1,784))
released=torch.tensor(origin)
rows=[["variant","updates","own_test","archive_test"]]
for case in ["independent","binary","aligned"]:
    torch.manual_seed(1 if case=="aligned" else 42)
    m=torch.nn.Linear(784,10)
    opt=torch.optim.SGD(m.parameters(),lr=.15)
    if case=="aligned":
        batches=iter(torch.utils.data.DataLoader(range(60000),batch_size=20,shuffle=True))
    else:
        batches=iter(torch.randperm(60000,generator=torch.Generator().manual_seed(42)).view(-1,20))
    for k in range(982):
        if k in (0,1,20,21,40,41,961,980,981):
            with torch.no_grad():
                scores=[m(z).argmax(1).eq(truth).sum().item()/10000 for z in (own,released)]
            rows.append([case,k,*scores])
        if k==981: break
        ix=next(batches)
        inputs=x[ix].float()/255 if case=="independent" else (x[ix]>128).float()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(inputs),y[ix]).backward()
        opt.step()
table("mnist_steps.csv",rows)

cfg=tomllib.loads((ROOT/"configs/letter_recognition.toml").read_text(encoding="utf8"))
wb=openpyxl.load_workbook(io.BytesIO(read("/final_weights.xlsx")),read_only=True,data_only=True)
continuous,binary=[np.asarray(list(sheet.values)[1:],object)[:,1:].astype(float).T for sheet in wb]
wb.close()
published,expected,_=letters.read_reference()
training=np.genfromtxt(io.BytesIO(read("/training_history.csv")),delimiter=",",skip_header=1)
print("author vs Fig 6e",np.count_nonzero(binary==np.sign(published)))
rows=[["init","lr","N_input2","same_signs_figure","same_signs_archive","max_error_archive_weights","simulation_at_sigma_05","max_error_figure_voltage"]]
for init in ("zero","normal"):
    for lr in (.15,.20):
        w=np.zeros((4,9)) if init=="zero" else np.random.RandomState(42).normal(0,.1,(9,4)).T
        loss=[]
        for k in range(16):
            prob=softmax(letters.PATTERNS @ w.T,axis=1)
            loss.append(-np.log(prob.diagonal()).mean())
            if k<15: w-=lr*((prob-np.eye(4)).T @ letters.PATTERNS)/4
        signs=np.where(w>-.2,1,-1)
        scores,_=letters.evaluate_noise(w,signs,cfg)
        err=np.max(abs(letters.array_voltages(letters.PATTERNS,signs,cfg)-expected))
        rows.append([init,lr,w[2,1],np.sum(signs==np.sign(published)),np.sum(signs==binary),
                     abs(w-continuous).max(),scores[-1][-1],err])
        if init=="normal" and lr==.2:
            print("loss max difference",np.max(abs(training[:,1]-loss)))
table("letters.csv",rows)
