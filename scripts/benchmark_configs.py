"""Benchmark training throughput and peak GPU memory per backbone (weights=None, no downloads).

Times N real training iterations (forward, backward, Adam step) at the configured batch size,
fp32, on random tensors of the right shape, plus the data-loading cost of N batches from real
images (num_workers=0, same transforms as training). Output is per-iteration seconds, so an
epoch estimate is: iters_per_epoch * max(step_time, load_time) (the loader is not overlapped
with num_workers=0), plus validation time.

Usage:
    python scripts/benchmark_configs.py --img-dir <HAM10000 root> --csv <metadata csv> --iters 30
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import Training_Model as TM  # noqa: E402
import evaluate  # noqa: E402

CONFIGS = {
    "resnet18_224": (models.resnet18, 224),
    "resnet50_224": (models.resnet50, 224),
    "efficientnet_b0_224": (models.efficientnet_b0, 224),
    "efficientnet_b3_300": (models.efficientnet_b3, 300),
}


def build(name):
    fn, _ = CONFIGS[name]
    m = fn(weights=None)
    if hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "benchmark_configs.json"))
    args = ap.parse_args()

    device = torch.device("cuda")
    df, paths = evaluate.valid_rows(pd.read_csv(args.csv), args.img_dir)
    tr, _, _ = TM.make_split_tvt(df)
    n_iters_epoch = -(-len(tr) // args.batch_size)  # ceil; sampler is replacement-based, same length

    results = {}
    for name in args.configs:
        _, res = CONFIGS[name]
        tfm = transforms.Compose([transforms.Resize((res, res)), transforms.RandomHorizontalFlip(),
                                  transforms.RandomVerticalFlip(), transforms.RandomRotation(20),
                                  transforms.ColorJitter(brightness=0.2, contrast=0.2),
                                  transforms.ToTensor(),
                                  transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        model = build(name).to(device).train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        x = torch.randn(args.batch_size, 3, res, res, device=device)
        y = torch.randint(0, 2, (args.batch_size,), device=device)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):  # warm-up (cudnn autotune)
            loss = loss_fn(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            loss = loss_fn(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        step_s = (time.perf_counter() - t0) / args.iters
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        # data loading cost for the same number of batches, real images, num_workers=0
        sub_paths = [paths[i] for i in tr[: args.iters * args.batch_size]]
        sub_df = df.iloc[tr[: args.iters * args.batch_size]]
        loader = DataLoader(TM.SkinDataset(sub_df, sub_paths, tfm), batch_size=args.batch_size,
                            shuffle=True, num_workers=0)
        t0 = time.perf_counter()
        n = 0
        for imgs, _ in loader:
            n += 1
            if n >= args.iters:
                break
        load_s = (time.perf_counter() - t0) / n

        results[name] = {
            "resolution": res, "batch_size": args.batch_size, "iters_timed": args.iters,
            "train_step_s": round(step_s, 4), "load_batch_s": round(load_s, 4),
            "peak_gpu_gb_fp32": round(peak_gb, 2),
            "est_epoch_s_train_only": round(n_iters_epoch * max(step_s, load_s), 1),
            "iters_per_epoch": n_iters_epoch,
        }
        print(name, json.dumps(results[name]), flush=True)
        del model, opt, x, y
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
