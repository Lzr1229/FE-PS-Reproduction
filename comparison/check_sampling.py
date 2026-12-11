"""Compare two shuffle conventions with fixed seed and released evaluation inputs."""
import csv
import hashlib
import io
import pickletools
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
archive = root.parent / "FE-PS_author_reference" / "PMC12796322_MOESM3.zip"
assert hashlib.sha256(archive.read_bytes()).hexdigest()=="1aefc273ebae23f6df5cbd2afe5e6263b6094635fca0edad7827e71b5586bcc1"
torch.set_num_threads(1)
raw = root/"data/MNIST/raw"
x = torch.from_numpy(np.fromfile(raw/"train-images-idx3-ubyte", np.uint8, offset=16).reshape(-1,784))
y = torch.from_numpy(np.fromfile(raw/"train-labels-idx1-ubyte", np.uint8, offset=8)).long()
test_labels = torch.from_numpy(np.fromfile(raw/"t10k-labels-idx1-ubyte", np.uint8, offset=8)).long()
series = {"origin":("_origin","fourstates_origin"),"I1":("_pulse=1","200V_fourstates_pulse=1"),
          "I3":("_pulse=3","200V_fourstates_pulse=3"),"I6":("_pulse=6","200V_fourstates_pulse=6"),
          "II6":("-25V_pulse=6","-25V_fourstates_pulse=6"),"III6":("-50V_pulse=6","-50V_fourstates_pulse=6")}
samples,reference = {},{}
with zipfile.ZipFile(archive) as z:
    for name,(suffix,images) in series.items():
        b=z.read(next(k for k in z.namelist() if k.endswith("/"+images+"_data")))
        offset=len(b)-4*784*10000
        assert 250<offset<500 and b"FloatStorage" in b[:offset] and int.from_bytes(b[offset-8:offset],"little")==7840000
        samples[name]=torch.tensor(np.frombuffer(b, dtype="<f4",offset=offset).reshape(10000,784))
        stream=io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith("/准确率历史"+suffix+"_batch=20"))))
        for _ in range(4):
            ops=list(pickletools.genops(stream))
        reference[name]=[v for op,v,_ in ops if op.name=="BINFLOAT"]
        assert len(reference[name])==450

def replay(shuffle, binary, count, writer):
    torch.manual_seed(1)
    classifier=torch.nn.Linear(784,10)
    optimizer=torch.optim.SGD(classifier.parameters(),lr=.15)
    if shuffle=="loader":
        order=iter(torch.utils.data.DataLoader(range(60000),batch_size=20,shuffle=True))
    else:
        if shuffle=="global_after_draw":
            torch.empty((),dtype=torch.int64).random_()
        order=iter(torch.randperm(60000).view(-1,20))
    matches=0
    for step in range(20*(count-1)+1):
        ix=next(order)
        batch=(x[ix]>128).float() if binary else x[ix].float()/255
        optimizer.zero_grad()
        loss=torch.nn.functional.cross_entropy(classifier(batch),y[ix])
        loss.backward()
        optimizer.step()
        if step%20==0:
            with torch.no_grad():
                for key,data in samples.items():
                    accuracy=classifier(data).argmax(1).eq(test_labels).sum().item()/10000
                    archived=reference[key][step//20]
                    matches+=int(accuracy==archived)
                    writer.writerow([shuffle,binary,key,step+1,accuracy,archived,round((accuracy-archived)*100,6)])
    print(shuffle,binary,matches,"of",count*len(samples),flush=True)

dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("sampling.csv")
with dest.open("x",newline="",encoding="utf8") as f:
    writer=csv.writer(f)
    writer.writerow(["shuffle","binary_train","condition","updates","replay","archive","delta_pp"])
    replay("loader",True,4,writer)
    replay("global",True,4,writer)
    replay("global_after_draw",False,4,writer)
    replay("global_after_draw",True,50,writer)
