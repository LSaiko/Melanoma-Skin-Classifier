"""External validation of the frozen EfficientNet-B3 x3 TTA6 ensemble on ISIC Archive images.

Protocol: docs/experiments.md ("External validation on ISIC Archive images"), committed before any download.
No training, no threshold tuning. Every stage is resumable (finished work is skipped).

    python scripts/external_validate.py manifest   # fetch ISIC 2020 metadata, label, sample (seed 20261211)
    python scripts/external_validate.py download   # images -> DATA (<= 4 connections, retries)
    python scripts/external_validate.py dedupe     # hash vs all HAM10000 images, log removals
    python scripts/external_validate.py score      # frozen ensemble on external + HAM test (GPU)
    python scripts/external_validate.py report     # metrics, CIs, calibration, subgroups -> docs/external/
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

API = "https://api.isic-archive.com/api/v2/images/search/"
COLLECTION = 70                       # Challenge 2020: Training
HAM_COLLECTION = 212
HAM_IMG = "C:/Users/Admin/Projects/_data/ham10000"
HAM_CSV = HAM_IMG + "/HAM10000_metadata.csv"
DATA = "C:/Users/Admin/Projects/_data/isic_external"
OUT = os.path.join(ROOT, "docs", "external")
FINAL_JSON = os.path.join(ROOT, "docs", "runs", "final_effb3_300_ens3_tta6.json")
MEMBERS = [os.path.join(ROOT, "checkpoints", f"exp_l4_b3_300_wce_s{s}", "resnet18_best.pth") for s in (42, 43, 44)]
THRESHOLD = 0.5040419101715088        # frozen, from HAM val (docs/runs/final_effb3_300_ens3_tta6.json)
SAMPLE_SEED = 20261211
CAP = 6000
PHASH_MAX = 6                         # declared Hamming distance for near-duplicate exclusion
BOOT, BOOT_SEED = 2000, 42


# ---------------------------------------------------------------- labels / sampling
def label_of(clin):
    """1 melanoma, 0 explicit non-melanoma, None = dropped (indeterminate / missing). No guessing."""
    d1, d3 = clin.get("diagnosis_1"), clin.get("diagnosis_3")
    if d3 and str(d3).startswith("Melanoma"):
        return 1
    if d1 == "Benign":
        return 0
    if d1 == "Malignant" and d3:
        return 0
    return None


def sample_manifest(df, cap=CAP, seed=SAMPLE_SEED):
    """Keep ALL melanomas; sample the other labelled rows uniformly without replacement up to the cap."""
    mel, other = df[df.label == 1], df[df.label == 0]
    n_other = max(0, min(len(other), cap - len(mel)))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(other), size=n_other, replace=False)) if n_other else np.array([], int)
    out = pd.concat([mel, other.iloc[pick]]).sort_values("isic_id").reset_index(drop=True)
    return out, (n_other / len(other) if len(other) else 1.0)


def stage_manifest(args):
    import requests
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(DATA, "candidates.jsonl")
    if not os.path.exists(cache):
        url, params, n = API, {"collections": COLLECTION, "limit": 100}, 0
        tmp = cache + ".part"
        with open(tmp, "w") as f:
            while url:
                for attempt in range(6):
                    try:
                        r = requests.get(url, params=params, timeout=60)
                        r.raise_for_status()
                        break
                    except Exception as e:  # backoff, then give up loudly
                        if attempt == 5:
                            raise
                        time.sleep(2 ** attempt)
                js = r.json()
                for it in js["results"]:
                    f.write(json.dumps(it) + "\n")
                n += len(js["results"])
                url, params = js.get("next"), None
                time.sleep(0.3)          # polite pacing
        os.replace(tmp, cache)
    rows = []
    for line in open(cache):
        it = json.loads(line)
        c = it["metadata"]["clinical"]
        rows.append(dict(isic_id=it["isic_id"], label=label_of(c), patient_id=c.get("patient_id"),
                         lesion_id=c.get("lesion_id"), age=c.get("age_approx"), sex=c.get("sex"),
                         site=c.get("anatom_site_1"), dx3=c.get("diagnosis_3"), dx1=c.get("diagnosis_1"),
                         url=it["files"]["full"]["url"], size=it["files"]["full"]["size"]))
    cand = pd.DataFrame(rows)
    lab = cand[cand.label.notna()].copy()
    lab["label"] = lab.label.astype(int)
    lab["patient_id"] = lab.patient_id.fillna(lab.isic_id)      # unknown patient = own cluster
    man, frac = sample_manifest(lab)
    man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    summ = dict(collection=COLLECTION, candidates=len(cand), dropped_unlabelled=int(cand.label.isna().sum()),
                labelled=len(lab), labelled_melanoma=int((lab.label == 1).sum()),
                natural_prevalence=float((lab.label == 1).mean()), sample_seed=SAMPLE_SEED, cap=CAP,
                sampled=len(man), sampled_melanoma=int((man.label == 1).sum()),
                other_sampling_fraction=frac, sampled_patients=int(man.patient_id.nunique()))
    json.dump(summ, open(os.path.join(OUT, "manifest_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


# ---------------------------------------------------------------- download
def stage_download(args):
    import requests
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    d = os.path.join(DATA, "images")
    os.makedirs(d, exist_ok=True)

    def get(row):
        dst = os.path.join(d, row.isic_id + ".jpg")
        if os.path.exists(dst):          # only complete files are ever renamed into place
            return None
        for attempt in range(5):
            try:
                r = requests.get(row.url, timeout=120)
                r.raise_for_status()
                cl = r.headers.get("Content-Length")
                if cl and int(cl) != len(r.content):      # API metadata size is stale, so check the transfer instead
                    raise IOError("truncated transfer")
                if r.content[:2] != b"\xff\xd8":
                    raise IOError("not a jpeg")
                with open(dst + ".part", "wb") as f:
                    f.write(r.content)
                os.replace(dst + ".part", dst)
                return None
            except Exception:
                time.sleep(2 ** attempt)
        return row.isic_id

    rows = list(man.itertuples())
    with cf.ThreadPoolExecutor(4) as ex:
        failed = []
        for i, x in enumerate(ex.map(get, rows)):
            if x:
                failed.append(x)
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    json.dump(failed, open(os.path.join(OUT, "download_failed.json"), "w"))
    print("failed:", len(failed))


# ---------------------------------------------------------------- hashing / dedupe
def phash64(img):
    """64-bit pHash: 32x32 gray, 2-D DCT, top-left 8x8, bit = coeff > median. Returned as python int."""
    from scipy.fft import dctn
    g = np.asarray(img.convert("L").resize((32, 32)), dtype=np.float64)
    c = dctn(g, norm="ortho")[:8, :8].ravel()
    bits = c > np.median(c)
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_min(a, bs):
    """Minimum Hamming distance of 64-bit int `a` to every int in array `bs` (uint64)."""
    x = np.bitwise_xor(bs, np.uint64(a))
    return int(np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1).min())


def hash_file(path):
    from PIL import Image
    raw = open(path, "rb").read()
    with Image.open(path) as im:
        im = im.convert("RGB")
        return dict(sha_file=hashlib.sha256(raw).hexdigest(),
                    sha_pix=hashlib.sha256(im.tobytes() + str(im.size).encode()).hexdigest(),
                    phash=phash64(im))


def dedupe_decision(ext, ham, ham_ids, phash_max=PHASH_MAX):
    """ext/ham: DataFrames with isic_id, sha_file, sha_pix, phash(uint64). Returns (keep_mask, reasons, near10)."""
    hs = set(ham.sha_file) | set(ham.sha_pix)
    hid = set(ham_ids) | set(ham.isic_id)
    hp = ham.phash.values.astype(np.uint64)
    reasons, near10 = [], 0
    for r in ext.itertuples():
        if r.isic_id in hid:
            reasons.append("id_in_ham")
        elif r.sha_file in hs or r.sha_pix in hs:
            reasons.append("exact_hash")
        else:
            dmin = hamming_min(r.phash, hp)
            near10 += int(dmin <= 10)
            reasons.append("phash<=%d" % phash_max if dmin <= phash_max else "")
    reasons = np.array(reasons)
    return reasons == "", reasons, near10


def _hash_many(ids, finder, cache):
    old = pd.read_csv(cache, dtype={"phash": np.uint64}) if os.path.exists(cache) else pd.DataFrame(
        columns=["isic_id", "sha_file", "sha_pix", "phash"])
    done = set(old.isic_id)
    new = []
    with cf.ThreadPoolExecutor(4) as ex:
        for i, (iid, h) in enumerate(zip([x for x in ids if x not in done],
                                         ex.map(lambda x: hash_file(finder(x)), [x for x in ids if x not in done]))):
            new.append(dict(isic_id=iid, **h))
    df = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
    df["phash"] = df.phash.astype(np.uint64)
    df.to_csv(cache, index=False)
    return df


def stage_dedupe(args):
    import requests
    import Training_Model as TM
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    ham_meta = pd.read_csv(HAM_CSV)
    ham = _hash_many(list(ham_meta.image_id), lambda i: TM.find_image(HAM_IMG, i), os.path.join(DATA, "ham_hashes.csv"))
    ext = _hash_many(list(man.isic_id), lambda i: os.path.join(DATA, "images", i + ".jpg"), os.path.join(DATA, "ext_hashes.csv"))
    ext = man[["isic_id"]].merge(ext, on="isic_id")
    ids_cache = os.path.join(DATA, "ham_collection_ids.json")
    if not os.path.exists(ids_cache):                 # ids in ISIC collection 212 (HAM10000)
        ids, url, params = [], API, {"collections": HAM_COLLECTION, "limit": 100}
        while url:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            js = r.json()
            ids += [x["isic_id"] for x in js["results"]]
            url, params = js.get("next"), None
            time.sleep(0.3)
        json.dump(ids, open(ids_cache, "w"))
    ham_ids = json.load(open(ids_cache))
    keep, reasons, near10 = dedupe_decision(ext, ham, ham_ids)
    ext["reason"] = reasons
    final = man.merge(ext[["isic_id", "reason"]], on="isic_id")
    kept = final[final.reason == ""].drop(columns="reason")
    kept.to_csv(os.path.join(OUT, "final_manifest.csv"), index=False)
    final[final.reason != ""][["isic_id", "label", "reason"]].to_csv(os.path.join(OUT, "removed_duplicates.csv"), index=False)
    log = dict(sampled=len(man), ham_images=len(ham), ham_collection_ids=len(ham_ids),
               removed=int((reasons != "").sum()), removed_by_reason={k: int((reasons == k).sum()) for k in set(reasons) if k},
               near_dup_within_10_bits_informational=near10, kept=len(kept), kept_melanoma=int(kept.label.sum()),
               kept_patients=int(kept.patient_id.nunique()), phash_max=PHASH_MAX)
    json.dump(log, open(os.path.join(OUT, "dedupe_log.json"), "w"), indent=1)
    print(json.dumps(log, indent=1))


# ---------------------------------------------------------------- scoring (GPU)
def score_paths(paths, tag, chunk=300):
    """Frozen ensemble prob per image (mean over 3 members x TTA6), chunk-resumable."""
    import torch
    import eval_ensemble_tta as E
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cd = os.path.join(DATA, "scores", tag)
    os.makedirs(cd, exist_ok=True)
    outs = []
    for i in range(0, len(paths), chunk):
        f = os.path.join(cd, f"{i:06d}.npy")
        if not os.path.exists(f):
            X = E.cache_images(paths[i:i + chunk], 300)
            p = np.mean([E.member_probs(m, "efficientnet_b3", X, E.VIEWS["tta6"], dev).mean(0) for m in MEMBERS], axis=0)
            np.save(f, p)
        outs.append(np.load(f))
        print(tag, min(i + chunk, len(paths)), "/", len(paths), flush=True)
    return np.concatenate(outs)


def stage_score(args):
    import Training_Model as TM
    thr = json.load(open(FINAL_JSON))["val_threshold"]
    assert abs(thr - THRESHOLD) < 1e-9, "frozen threshold changed"
    for m in MEMBERS:
        assert os.path.exists(m), m
    # score ALL sampled images (so a post-hoc exact-dedupe-only sensitivity row is possible); primary uses kept==1
    ext = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    ext["kept"] = ext.isic_id.isin(pd.read_csv(os.path.join(OUT, "final_manifest.csv")).isic_id).astype(int)
    ext["p"] = score_paths([os.path.join(DATA, "images", i + ".jpg") for i in ext.isic_id], "external")
    ext[["isic_id", "label", "patient_id", "kept", "p"]].to_csv(os.path.join(OUT, "external_probs.csv"), index=False)
    spl = pd.read_csv(os.path.join(ROOT, "docs", "split_manifest_tvt.csv"))
    spl = spl[spl.split == "test"].reset_index(drop=True)
    paths = [TM.find_image(HAM_IMG, i) for i in spl.image_id]
    assert all(paths)
    spl["p"] = score_paths(paths, "ham_test")
    spl["label"] = (spl.dx == "mel").astype(int)
    spl[["image_id", "lesion_id", "label", "p"]].to_csv(os.path.join(OUT, "ham_test_probs.csv"), index=False)


# ---------------------------------------------------------------- metrics
def ece_bins(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n:
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += n / len(y) * abs(conf - acc)
            rows.append(dict(bin=b, lo=edges[b], hi=edges[b + 1], n=n, mean_p=conf, frac_pos=acc, small=n < 10))
    return float(ece), rows


def point_metrics(y, p, t, w=None):
    from sklearn.metrics import roc_auc_score
    w = np.ones(len(y)) if w is None else w
    pred = p >= t
    tp = (w * (pred & (y == 1))).sum(); fn = (w * (~pred & (y == 1))).sum()
    tn = (w * (~pred & (y == 0))).sum(); fp = (w * (pred & (y == 0))).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    keep = w > 0
    auc = roc_auc_score(y[keep], p[keep], sample_weight=w[keep]) if len(set(y[keep])) == 2 else np.nan
    return dict(sensitivity=float(sens), specificity=float(spec), accuracy=float((tp + tn) / w.sum()), auc=float(auc))


def cluster_boot(y, p, t, clusters, B=BOOT, seed=BOOT_SEED, extra=None):
    """Percentile CIs, resampling whole clusters (patients/lesions) with replacement."""
    codes, uniq = pd.factorize(pd.Series(clusters).astype(str))
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        m = point_metrics(y, p, t, w)
        if extra:
            m.update(extra(m))
        res.append(m)
    df = pd.DataFrame(res)
    return {k: [float(np.nanpercentile(df[k], 2.5)), float(np.nanpercentile(df[k], 97.5))] for k in df.columns}


def make_ppv(prev):
    def f(m):
        s, sp = m["sensitivity"], m["specificity"]
        return dict(ppv_natural=s * prev / (s * prev + (1 - sp) * (1 - prev)))
    return f


def full_metrics(y, p, clusters, t=THRESHOLD, prev=None, B=BOOT):
    pm = point_metrics(y, p, t)
    ex = make_ppv(prev) if prev else None
    if ex:
        pm.update(ex(pm))
    ci = cluster_boot(y, p, t, clusters, B=B, extra=ex)
    out = {k: dict(value=v, ci95=ci[k]) for k, v in pm.items()}
    ece, bins = ece_bins(y, p)
    out["ece"], out["brier"] = ece, float(np.mean((p - y) ** 2))
    out["reliability"] = bins
    out["n"], out["n_melanoma"], out["n_clusters"] = len(y), int(y.sum()), int(pd.Series(clusters).nunique())
    return out


# ---------------------------------------------------------------- subgroups
def age_band(a):
    if a is None or pd.isna(a):
        return "unknown"
    return "<40" if a < 40 else "40-59" if a < 60 else ">=60"


def site_group(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return "unknown"
    s = str(s).lower()
    if s in ("unknown", "nan", ""):
        return "unknown"
    if "head" in s or "neck" in s or s in ("scalp", "face", "ear"):
        return "head_neck"
    if "trunk" in s or "torso" in s or s in ("back", "chest", "abdomen"):
        return "trunk"
    if "upper" in s or s == "hand":
        return "upper_limb"
    if "lower" in s or s == "foot":
        return "lower_limb"
    return "acral_genital_other"


def subgroup_table(df, t=THRESHOLD, min_mel=30, B=BOOT):
    """df: label, p, cluster, age, sex, site. Descriptive, no multiplicity correction."""
    df = df.assign(age_band=df.age.map(age_band), sex_g=df.sex.fillna("unknown").str.lower(),
                   site_g=df.site.map(site_group))
    out = {}
    for col in ("age_band", "sex_g", "site_g"):
        for g, d in df.groupby(col):
            y, p = d.label.values, d.p.values
            rec = dict(n=len(d), n_melanoma=int(y.sum()))
            if y.sum() and (y == 0).sum():
                rec.update({k: v for k, v in point_metrics(y, p, t).items()})
            if y.sum() >= min_mel and (y == 0).sum() >= min_mel:
                rec["ci95"] = cluster_boot(y, p, t, d.cluster.values, B=B)
            else:
                rec["ci95"] = "n too small"
            out[f"{col}={g}"] = rec
    return out


# ---------------------------------------------------------------- report
def stage_report(args):
    ext = pd.read_csv(os.path.join(OUT, "external_probs.csv")).merge(
        pd.read_csv(os.path.join(OUT, "manifest.csv"))[["isic_id", "age", "sex", "site", "dx3"]], on="isic_id")
    ext["cluster"] = ext.patient_id
    allx = ext
    ext = ext[ext.kept == 1].reset_index(drop=True)          # primary = pre-declared dedupe (pHash <= 6)
    summ = json.load(open(os.path.join(OUT, "manifest_summary.json")))
    prev = summ["natural_prevalence"]
    res = dict(threshold=THRESHOLD, bootstrap=dict(B=BOOT, seed=BOOT_SEED, unit="patient (external) / lesion (HAM)"),
               natural_prevalence_isic2020_labelled=prev)
    res["external"] = full_metrics(ext.label.values, ext.p.values, ext.patient_id.values, prev=prev)
    res["external"]["subgroups"] = subgroup_table(ext)
    # post-hoc sensitivity (NOT pre-declared): pHash<=6 removals were mostly false positives, so also report all sampled images
    res["external_posthoc_all_sampled_exact_dedupe_only"] = full_metrics(allx.label.values, allx.p.values, allx.patient_id.values, prev=prev)
    # informational only (NOT a result): external threshold giving 0.70 sensitivity
    from evaluate import threshold_for_sensitivity
    t2 = float(threshold_for_sensitivity(ext.label.values, ext.p.values, 0.70))
    res["external_info_only_threshold_for_sens_0.70"] = dict(threshold=t2, **point_metrics(ext.label.values, ext.p.values, t2))

    ham = pd.read_csv(os.path.join(OUT, "ham_test_probs.csv")).merge(
        pd.read_csv(HAM_CSV)[["image_id", "age", "sex", "localization"]], on="image_id")
    ham["cluster"], ham["site"] = ham.lesion_id, ham.localization
    res["ham_test"] = full_metrics(ham.label.values, ham.p.values, ham.lesion_id.values)
    res["ham_test"]["subgroups"] = subgroup_table(ham)
    res["ham_test"]["note"] = "4th look at the HAM test split (optimistic-leaning)"

    ms = pd.read_csv(HAM_CSV).drop_duplicates("lesion_id").set_index("lesion_id")
    oof = [np.load(os.path.join(ROOT, "docs", "cv", f"fold{k}_eval.npz"), allow_pickle=True) for k in range(5)]
    o = pd.DataFrame(dict(label=np.concatenate([z["y"] for z in oof]), p=np.concatenate([z["p"] for z in oof]),
                          cluster=np.concatenate([z["lesion"] for z in oof]).astype(str)))
    o["age"], o["sex"], o["site"] = (ms.age.reindex(o.cluster).values, ms.sex.reindex(o.cluster).values,
                                     ms.localization.reindex(o.cluster).values)
    res["ham_oof_secondary"] = dict(note="docs/cv out-of-fold probabilities (different 5-fold model set); metrics at the frozen threshold",
                                    **{k: v for k, v in full_metrics(o.label.values, o.p.values, o.cluster.values).items()})
    res["ham_oof_secondary"]["subgroups"] = subgroup_table(o)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    write_md(res)
    write_plot(res)
    print(open(os.path.join(OUT, "results.md")).read())


def _f(m):
    return f"{m['value']:.3f} ({m['ci95'][0]:.3f}-{m['ci95'][1]:.3f})"


def write_md(res):
    L = ["# External validation (frozen ensemble, threshold %.4f)\n" % res["threshold"],
         "| set | n (mel) | sensitivity | specificity | AUC | accuracy* | ECE | Brier |", "|---|---|---|---|---|---|---|---|"]
    for k in ("external", "external_posthoc_all_sampled_exact_dedupe_only", "ham_test", "ham_oof_secondary"):
        r = res[k]
        L.append(f"| {k} | {r['n']} ({r['n_melanoma']}) | {_f(r['sensitivity'])} | {_f(r['specificity'])} | {_f(r['auc'])} | "
                 f"{_f(r['accuracy'])} | {r['ece']:.3f} | {r['brier']:.3f} |")
    e = res["external"]
    L += ["", "*accuracy depends on prevalence; the external set is melanoma-enriched by design.",
          f"External PPV at natural ISIC 2020 prevalence ({res['natural_prevalence_isic2020_labelled']:.4f}): {_f(e['ppv_natural'])}", ""]
    for k in ("external", "ham_test", "ham_oof_secondary"):
        L += [f"## Subgroups: {k}", "| group | n | n mel | sens | spec | AUC | CI (sens / spec / AUC) |", "|---|---|---|---|---|---|---|"]
        for g, r in res[k]["subgroups"].items():
            ci = r["ci95"]
            cis = ci if isinstance(ci, str) else " / ".join(f"{ci[m][0]:.2f}-{ci[m][1]:.2f}" for m in ("sensitivity", "specificity", "auc"))
            L.append(f"| {g} | {r['n']} | {r['n_melanoma']} | {r.get('sensitivity', float('nan')):.2f} | "
                     f"{r.get('specificity', float('nan')):.2f} | {r.get('auc', float('nan')):.2f} | {cis} |")
        L.append("")
    open(os.path.join(OUT, "results.md"), "w", encoding="utf-8").write("\n".join(L))


def write_plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="#94a3b8", ls="--")
    for k, c in (("external", "#f97316"), ("ham_test", "#22d3ee")):
        b = [x for x in res[k]["reliability"] if not x["small"]]
        ax.plot([x["mean_p"] for x in b], [x["frac_pos"] for x in b], "o-", color=c, label=f"{k} (ECE {res[k]['ece']:.3f})")
    ax.set_xlabel("mean predicted P(melanoma)"); ax.set_ylabel("observed melanoma fraction"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "reliability.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["manifest", "download", "dedupe", "score", "report"])
    a = ap.parse_args()
    globals()["stage_" + a.stage](a)


if __name__ == "__main__":
    main()
