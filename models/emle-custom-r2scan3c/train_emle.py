#!/usr/bin/env python3
"""Train the custom r2SCAN-3c EMLE model (#145) from emle145_qm.npz."""
import argparse
from pathlib import Path

import numpy as np
import torch
from emle.train import EMLETrainer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--qm-npz",
        default="models/emle-custom-r2scan3c/training/emle145_qm.npz",
        help="Input QM reference NPZ from #145/#146.",
    )
    ap.add_argument(
        "--out",
        default="models/emle-custom-r2scan3c/emle_r2scan3c.mat",
        help="Output EMLE .mat model path.",
    )
    ap.add_argument("--ivm-thr", type=float, default=0.005)
    ap.add_argument("--sigma", type=float, default=0.001)
    ap.add_argument("--l2-reg-thole", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--alpha-mode", default="reference", choices=("reference", "species"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    d = np.load(args.qm_npz, allow_pickle=False)
    n_tr = len(d["train_z"])
    n_ho = len(d["holdout_z"])

    z = np.concatenate([d["train_z"], d["holdout_z"]], axis=0)
    xyz = np.concatenate([d["train_xyz"], d["holdout_xyz"]], axis=0)
    s = np.concatenate([d["train_s"], d["holdout_s"]], axis=0)
    q_core = np.concatenate([d["train_q_core"], d["holdout_q_core"]], axis=0)
    q_val = np.concatenate([d["train_q_val"], d["holdout_q_val"]], axis=0)
    # Enforce exact per-molecule neutrality (matches emle ORCAParser)
    q_tot = (q_core + q_val).sum(axis=1, keepdims=True)
    q_val = q_val + (np.round(q_tot) - q_tot) / z.shape[1]
    alpha = np.concatenate([d["train_alpha"], d["holdout_alpha"]], axis=0)

    train_mask = torch.zeros(n_tr + n_ho, dtype=torch.bool)
    train_mask[:n_tr] = True

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    trainer = EMLETrainer()
    trainer.train(
        z=z,
        xyz=xyz,
        s=s,
        q_core=q_core,
        q_val=q_val,
        alpha=alpha,
        train_mask=train_mask,
        alpha_mode=args.alpha_mode,
        sigma=args.sigma,
        ivm_thr=args.ivm_thr,
        epochs=args.epochs,
        lr_qeq=0.05,
        lr_thole=0.05,
        lr_sqrtk=0.05,
        l2_reg_thole=args.l2_reg_thole,
        print_every=50,
        model_filename=str(args.out),
        device=torch.device(args.device),
        dtype=torch.float64,
    )


if __name__ == "__main__":
    main()
