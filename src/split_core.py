import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

_POP = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

def to_u64(hexs):
    return np.array([int(h, 16) for h in hexs], dtype=np.uint64)

def hamming(a, B):
    x = np.ascontiguousarray(a[:, None] ^ B[None, :])
    return _POP[x.view(np.uint16).reshape(len(a), len(B), 4)].sum(-1)

def near_pairs(A, B, same_block=False, thr=2, chunk=300):
    """Paires (i, j) entre A et B : même classe, même taille, distance de Hamming de l'empreinte <= thr."""
    ha, hb = to_u64(A.dhash), to_u64(B.dhash)
    la, lb = A.label.values, B.label.values
    wa, wb = A.w.values, B.w.values
    ha_, hb_ = A.h.values, B.h.values
    out = []
    for s in range(0, len(A), chunk):
        d = hamming(ha[s:s+chunk], hb)
        ok = (d <= thr) & (la[s:s+chunk, None] == lb[None, :]) & (wa[s:s+chunk, None] == wb[None, :]) & (ha_[s:s+chunk, None] == hb_[None, :])
        ii, jj = np.nonzero(ok)
        for i, j in zip(ii + s, jj):
            if same_block and j <= i:
                continue
            out.append((i, j))
    return out

def build_groups(pool, thr=2):
    """Composantes connexes : doublons exacts (md5) + quasi-doublons (empreinte perceptuelle), toujours dans la même classe."""
    n = len(pool); rows, cols = [], []
    for _, idx in pool.groupby("md5").indices.items():
        for k in idx[1:]:
            rows.append(idx[0]); cols.append(k)
    if "orig" in pool:
        for _, idx in pool.dropna(subset=["orig"]).groupby("orig").indices.items():
            ii = pool.dropna(subset=["orig"]).index[idx]
            for k in ii[1:]:
                rows.append(ii[0]); cols.append(k)
    for i, j in near_pairs(pool, pool, same_block=True, thr=thr):
        rows.append(i); cols.append(j)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]

def make_split(meta, extra=None, seed=42, thr=2, val_frac=0.2):
    """meta : toutes les images actuelles (role train/val/test). extra : images supplémentaires (role vide) ou None.
    Le test est GELÉ. L'affectation train/val actuelle est conservée ; seules les violations sont corrigées."""
    meta = meta.copy(); meta["source"] = meta.get("source", "TinyGenImage")
    test = meta[meta.role == "test"].reset_index(drop=True)
    pool = meta[meta.role.isin(["train", "val"])].copy()
    if extra is not None and len(extra):
        extra = extra.copy(); extra["role"] = "new"
        pool = pd.concat([pool, extra], ignore_index=True)
    pool = pool.reset_index(drop=True)
    # 1. fuites vers le test : md5 identique ou quasi-doublon (même classe, même taille)
    leak = pool.md5.isin(set(test.md5)).values.copy()
    for i, j in near_pairs(pool, test, thr=thr):
        leak[i] = True
    if "corrupt" not in pool: pool["corrupt"] = False
    pool["reason"] = ""
    pool.loc[leak, "reason"] = "fuite vers le test"
    pool.loc[pool.corrupt.astype(bool), "reason"] = "image corrompue"
    pool["leak"] = leak | pool.corrupt.astype(bool).values
    keep = pool[~pool.leak].reset_index(drop=True)
    # 2. groupes (doublons / variantes) à ne pas séparer
    keep["group"] = build_groups(keep, thr=thr)
    # 3. on garde l'affectation actuelle ; un groupe à cheval sur train et val va entièrement en train
    mixed = keep[keep.role.isin(["train", "val"])].groupby("group").role.nunique()
    mixed = set(mixed[mixed > 1].index)
    keep.loc[keep.group.isin(mixed) & keep.role.isin(["train", "val"]), "role"] = "train"
    # 4. nouvelles images : validation stratifiée par classe, groupée
    new = keep.role == "new"
    if new.any():
        sub = keep[new]
        sgkf = StratifiedGroupKFold(n_splits=int(round(1 / val_frac)), shuffle=True, random_state=seed)
        _, vi = next(sgkf.split(sub, sub.label, groups=sub.group))
        keep.loc[sub.index, "role"] = "train"
        keep.loc[sub.index[vi], "role"] = "val"
    # 5. poids par cellule (classe x source), calculés sur le train : chaque cellule pèse autant ->
    #    équilibre des classes ET la source (GenImage / OpenSDI) ne prédit plus la classe. Aucune image supprimée.
    keep["sample_weight"] = 0.0
    for r in ("train", "val"):
        m = keep.role == r
        cnt = keep[m].groupby(["label", "source"]).size()
        wmap = {k: m.sum() / (len(cnt) * v) for k, v in cnt.items()}
        keep.loc[m, "sample_weight"] = [wmap[(l, s)] for l, s in zip(keep.loc[m, "label"], keep.loc[m, "source"])]
    test = test.assign(group=-1, sample_weight=0.0, leak=False)
    leak_rows = pool[pool.leak].assign(role="excluded", group=-2, sample_weight=0.0)
    new_split = pd.concat([keep, test, leak_rows], ignore_index=True)
    return new_split, mixed

def check_split(old, new, label_unseen_ok=("Real", "SD15"), deep=True, thr=2):
    """Assertions de sécurité (cahier des charges, section 7)."""
    k = lambda d: set(zip(d.file, d.row))
    tr, va, te = new[new.role == "train"], new[new.role == "val"], new[new.role == "test"]
    ex = new[new.role == "excluded"]
    assert not (k(tr) & k(va)) and not (k(tr) & k(te)) and not (k(va) & k(te)), "1. fichier commun entre ensembles"
    assert set(tr.generator_name) | set(va.generator_name) <= set(label_unseen_ok), "2. générateur inconnu dans train/val"
    ot = old[old.role == "test"]
    assert k(te) == k(ot) and len(te) == len(ot), "6. test modifié (fichiers)"
    a = ot.set_index(["file", "row"]).sort_index(); b = te.set_index(["file", "row"]).sort_index()
    assert (a.label.values == b.label.values).all() and (a.generator_name.values == b.generator_name.values).all(), "6. test modifié (labels)"
    assert not (set(tr.md5) & set(te.md5)) and not (set(va.md5) & set(te.md5)), "3. doublon exact avec le test"
    assert not (set(tr.md5) & set(va.md5)), "3. doublon exact train/val"
    assert not (set(tr.group) & set(va.group)), "4. groupe réparti entre train et val"
    assert len(tr) + len(va) + len(te) + len(ex) == len(new), "7. effectifs"
    if deep:
        trva = pd.concat([tr, va], ignore_index=True)
        assert len(near_pairs(trva, te.reset_index(drop=True), thr=thr)) == 0, "3. quasi-doublon train/val <-> test"
        assert len(near_pairs(tr.reset_index(drop=True), va.reset_index(drop=True), thr=thr)) == 0, "3. quasi-doublon train <-> val"
    for r_, d_ in (("train", tr), ("val", va)):
        wf = d_.groupby("label").sample_weight.sum(); assert abs(wf[1] / wf.sum() - 0.5) < 1e-6, f"5. poids de classe non équilibrés ({r_})"
        wc = d_.groupby(["label", "source"]).sample_weight.sum(); assert np.allclose(wc.values, wc.values[0]), f"5. cellules classe x source non équilibrées ({r_})"
    fr = {r_: d_.label.mean() for r_, d_ in (("train", tr), ("val", va))}
    assert abs(fr["train"] - fr["val"]) < 0.05, "5. proportions de classes train/val trop différentes (stratification)"
    print("Part de fake en comptage :", {k: round(v, 3) for k, v in fr.items()}, "| équilibre 50/50 par les poids : OK")
    oldn = len(old); extra_n = (new.source != "TinyGenImage").sum() if "source" in new else 0
    assert len(new) == oldn + extra_n, "7. total incohérent"
    return True
