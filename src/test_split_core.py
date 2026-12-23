import sys, os, pandas as pd, time
sys.path.insert(0, sys.argv[1])
from split_core import *
d = pd.read_csv(os.environ["HOME"]+"/audit/meta.csv", dtype={"dhash": str})
d["corrupt"] = d.dhash.astype(str).isin(["-1","18446744073709551615"])
d["dhash"] = [format(int(x) & (2**64-1), "016x") for x in d.dhash]
d.loc[d.corrupt, "dhash"] = [m[:16] for m in d.loc[d.corrupt, "md5"]]
old = d.copy()
t=time.time(); new, mixed = make_split(d); print("temps", round(time.time()-t), "s")
print(new.groupby(["role","generator_name"]).size().unstack(0).fillna(0).astype(int))
print("groupes à cheval corrigés:", len(mixed))
print(new[new.role=="excluded"][["generator_name","file","row"]])
print(check_split(old, new))
tr=new[new.role=="train"]; print(tr.label.value_counts().to_dict(), tr.groupby("label").sample_weight.first().to_dict())
