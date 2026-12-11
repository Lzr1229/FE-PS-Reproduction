"""Sensitivity check, not a hardware simulation with measured per-device outputs."""
import csv
import sys
import tomllib
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
import letter_recognition as letters

cfg = tomllib.loads((root/"configs/letter_recognition.toml").read_text(encoding="utf8"))
signs=np.sign(letters.read_reference()[0])
labels=np.repeat(np.arange(4),100)
clean=letters.PATTERNS[labels]
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("noise.csv")
with out.open("x",newline="",encoding="utf-8") as f:
    writer=csv.writer(f)
    writer.writerow(["seed","sigma","linear_sign_pct","interpolated_pct"])
    for seed in range(1000):
        rng=np.random.default_rng(seed)
        for sigma in cfg["noise_std"][1:]:
            pixels=np.clip(clean+rng.normal(0,sigma,clean.shape),0,1)
            linear=pixels@signs.T
            voltage=letters.array_voltages(pixels,signs,cfg)
            scores=[(m.argmax(axis=1)==labels).sum()/4 for m in (linear,voltage)]
            writer.writerow([seed,sigma,*scores])
a=np.loadtxt(out,delimiter=",",skiprows=1)
for sigma in np.unique(a[:,1]):
    sub=a[a[:,1]==sigma,2:]
    print(sigma,sub.mean(0), np.quantile(sub,[.025,.975],axis=0).tolist(),sub[42])
print("sigma 0.5 interpolated at or below 71%",np.sum(sub[:,1]<=71))
