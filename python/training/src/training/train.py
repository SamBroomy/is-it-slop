"""Train ConvLex with 15-bucket chunk, mixed, and 3-class per-token supervision on same-domain CutMix.

Losses, per batch:

- document BCE on pure documents (plus each branch's own BCE and optional teacher soft-target KD);
- 15-bucket Gaussian soft-target chunk CE plus chunk mixed-authorship BCE;
- 3-class per-token CE (`human`, `ai_assisted`, `ai`) with optional `ai_assisted` class weighting;
- Huber loss between the document's mean expected token AI share and its true AI fraction.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from training.config import ModelConfig
from training.data import PackedSpanCollate, SpanCutMixTrainDataset, boundary_lut, build_synthetic_hybrid_eval
from training.evaluate import eval_docs_span, eval_hybrid_suite, fit_temperature, holdout_breakdown, sigmoid
from training.model import ConvLex, soft_bucket_targets

if TYPE_CHECKING:
    import argparse


def compute_convlex_losses(
    doc_logits: torch.Tensor,
    chunk_buckets: torch.Tensor,
    chunk_mixed: torch.Tensor,
    branch_logits: torch.Tensor,
    flat_pos: torch.Tensor,
    chunk_mask: torch.Tensor,
    *,
    flat_cls: torch.Tensor,
    flat_tw: torch.Tensor,
    doc_idx: torch.Tensor,
    chunk_f_ai: torch.Tensor,
    chunk_mixed_target: torch.Tensor,
    doc_y: torch.Tensor,
    true_f_ai: torch.Tensor,
    is_pure: torch.Tensor,
    t_logit: torch.Tensor,
    cls_weights: torch.Tensor,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.5,
    chunk_loss_weight: float = 0.30,
    mixed_loss_weight: float = 0.15,
    pos_loss_weight: float = 0.45,
    frac_loss_weight: float = 0.20,
) -> torch.Tensor:
    """Compute the canonical 5-term ConvLex training loss over one packed batch."""
    pure_m = is_pure.to(doc_logits.dtype)
    pure_den = pure_m.sum().clamp(min=1.0)
    if distill_alpha > 0.0:
        has_t = is_pure & torch.isfinite(t_logit)
        t_soft = torch.sigmoid(torch.nan_to_num(t_logit, nan=0.0) / distill_temp)
        doc_y_eff = torch.where(has_t, (1.0 - distill_alpha) * doc_y + distill_alpha * t_soft, doc_y)
    else:
        doc_y_eff = doc_y

    l_doc_sum = (functional.binary_cross_entropy_with_logits(doc_logits, doc_y_eff, reduction="none") * pure_m).sum()
    l_syn = (
        functional.binary_cross_entropy_with_logits(branch_logits[:, 0], doc_y_eff, reduction="none") * pure_m
    ).sum()
    l_lex = (
        functional.binary_cross_entropy_with_logits(branch_logits[:, 1], doc_y_eff, reduction="none") * pure_m
    ).sum()
    l_doc = (0.5 * l_doc_sum + 0.35 * l_syn + 0.35 * l_lex) / pure_den

    cmf = chunk_mask.float()
    cmf_den = cmf.sum().clamp(min=1.0)
    target_b = soft_bucket_targets(chunk_f_ai, n_buckets=chunk_buckets.size(-1), sigma=0.75)
    l_bucket = (-(target_b * functional.log_softmax(chunk_buckets, dim=-1)).sum(dim=-1) * cmf).sum() / cmf_den

    l_mixed = (
        functional.binary_cross_entropy_with_logits(chunk_mixed, chunk_mixed_target, reduction="none") * cmf
    ).sum() / cmf_den

    valid = flat_cls >= 0
    ce_tok = functional.cross_entropy(
        flat_pos.reshape(-1, 3), flat_cls.reshape(-1), weight=cls_weights, ignore_index=-100, reduction="none"
    ).reshape_as(flat_tw)
    w_tok = flat_tw * valid.float()
    l_pos = (ce_tok * w_tok).sum() / w_tok.sum().clamp(min=1.0)

    probs_tok = functional.softmax(flat_pos, dim=-1)
    tok_fai = 0.5 * probs_tok[..., 1] + probs_tok[..., 2]
    real_f = valid.float()
    ch_fai_sum = (tok_fai * real_f).sum(dim=1)
    ch_tok_cnt = real_f.sum(dim=1)
    flat_doc_idx = doc_idx.reshape(-1)
    doc_fai_sum = (ch_fai_sum[flat_doc_idx].reshape_as(cmf) * cmf).sum(dim=1)
    doc_tok_cnt = (ch_tok_cnt[flat_doc_idx].reshape_as(cmf) * cmf).sum(dim=1).clamp(min=1.0)
    pred_doc_fai = doc_fai_sum / doc_tok_cnt
    l_frac = functional.smooth_l1_loss(pred_doc_fai, true_f_ai, beta=0.05)

    return (
        l_doc
        + chunk_loss_weight * l_bucket
        + mixed_loss_weight * l_mixed
        + pos_loss_weight * l_pos
        + frac_loss_weight * l_frac
    )


def train(args: argparse.Namespace) -> None:
    """Train one model; see the module documentation."""
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    cache = args.cache_dir

    run_dir = args.runs_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.runs_dir / "tensorboard" / args.name))

    config = ModelConfig(
        embed_dim=args.embed_dim,
        trunk_dim=args.trunk_dim,
        hidden=args.hidden,
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        dropout=args.dropout,
        spatial_dropout=args.spatial_dropout,
    )
    pad_id = config.pad_id
    lut = boundary_lut(config.n_embeddings)

    print(
        f"\n=== SPAN RUN: {args.name} | p_cross={args.p_cross} p_short={args.p_short_cross} p_same={args.p_same} p_crop={args.p_short_crop} "
        f"pos_w={args.pos_loss_weight} frac_w={args.frac_loss_weight} ==="
    )

    tr_ids = np.load(cache / "train.joint32k.ids.npy", mmap_mode="r")
    tr_off = np.load(cache / "train.joint32k.offsets.npy")
    tr_y = np.load(cache / "train.labels.npy")
    tr_meta = pl.read_parquet(cache / "train.meta.parquet")
    tr_dom = tr_meta["domain"].fill_null("<blank>").to_numpy()

    va_ids = np.load(cache / "validation.joint32k.ids.npy", mmap_mode="r")
    va_off = np.load(cache / "validation.joint32k.offsets.npy")
    va_y = np.load(cache / "validation.labels.npy")

    ho_ids = np.load(cache / "holdout.joint32k.ids.npy", mmap_mode="r")
    ho_off = np.load(cache / "holdout.joint32k.offsets.npy")
    ho_meta = pl.read_parquet(cache / "holdout.meta.parquet")

    teacher_logits: np.ndarray | None = None
    if args.teacher_logits:
        teacher_logits = np.load(args.teacher_logits).astype(np.float32)
        print(
            f"  distill: alpha={args.distill_alpha} T={args.distill_temp} | finite={np.isfinite(teacher_logits).sum():,}"
        )

    train_ds = SpanCutMixTrainDataset(
        tr_ids,
        tr_off,
        tr_y,
        tr_dom,
        lut,
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        pad_id=pad_id,
        p_cross=args.p_cross,
        p_short_cross=args.p_short_cross,
        p_same=args.p_same,
        p_short_crop=args.p_short_crop,
        seed=args.seed,
        teacher_doc_logits=teacher_logits,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=PackedSpanCollate(args.max_chunks, pad_id),
        num_workers=min(8, os.cpu_count() or 1),
        prefetch_factor=4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )

    rng_v = np.random.default_rng(123)
    half = args.val_every_limit // 2
    v_idx = np.sort(
        np.concatenate([
            rng_v.choice(np.where(va_y == 0)[0], size=min(half, int((va_y == 0).sum())), replace=False),
            rng_v.choice(np.where(va_y == 1)[0], size=min(half, int((va_y == 1).sum())), replace=False),
        ])
    )
    va_sub_y = va_y[v_idx]
    sub_lens = va_off[v_idx + 1] - va_off[v_idx]
    va_sub_off = np.zeros(len(v_idx) + 1, dtype=np.int64)
    va_sub_off[1:] = np.cumsum(sub_lens)
    va_sub_ids = np.concatenate([va_ids[va_off[i] : va_off[i + 1]] for i in v_idx], axis=0)

    syn_ids, syn_off, syn_lbls, syn_kinds = build_synthetic_hybrid_eval(
        ho_ids, ho_off, ho_meta, lut, chunk_size=args.chunk_size, max_chunks=args.max_chunks
    )
    print(
        f"  train windows={len(train_ds):,d} | matched CutMix pools={len(train_ds.pools)} | syn_hybrid_eval={len(syn_kinds)}"
    )

    model = ConvLex(config).to(device)
    ema_state: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0.0:
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params={n_params:,d} (f16 ~{n_params * 2 / 1e6:.2f} MB)")
    train_model = torch.compile(model, dynamic=True) if args.compile else model

    embed_params = [p for n, p in model.named_parameters() if p.requires_grad and n == "embedder.embed.weight"]
    decay_params = [
        p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and n != "embedder.embed.weight"
    ]
    plain_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": embed_params, "weight_decay": args.embed_wd},
            {"params": decay_params, "weight_decay": args.wd},
            {"params": plain_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        fused=device.type == "cuda",
    )
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    cls_weights = torch.tensor([1.0, args.aa_weight, 1.0], device=device)

    best_val_auc = -1.0
    best_epoch = 0
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    t_run = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            ids, flat_cls, flat_tw, index, cm, chunk_fai, chunk_mix, doc_y, true_frac, is_pure, t_logit = (
                t.to(device, non_blocking=True) for t in batch
            )
            flat_ids, doc_idx = ids.long(), index.long()

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                doc_logits, chunk_buckets, chunk_mixed, branch_logits, flat_pos, chunk_mask = train_model(
                    flat_ids, doc_idx, cm
                )
                loss = compute_convlex_losses(
                    doc_logits,
                    chunk_buckets,
                    chunk_mixed,
                    branch_logits,
                    flat_pos,
                    chunk_mask,
                    flat_cls=flat_cls,
                    flat_tw=flat_tw,
                    doc_idx=doc_idx,
                    chunk_f_ai=chunk_fai,
                    chunk_mixed_target=chunk_mix,
                    doc_y=doc_y,
                    true_f_ai=true_frac,
                    is_pure=is_pure,
                    t_logit=t_logit,
                    cls_weights=cls_weights,
                    distill_alpha=args.distill_alpha if teacher_logits is not None else 0.0,
                    distill_temp=args.distill_temp,
                    chunk_loss_weight=args.chunk_loss_weight,
                    mixed_loss_weight=args.mixed_loss_weight,
                    pos_loss_weight=args.pos_loss_weight,
                    frac_loss_weight=args.frac_loss_weight,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ema_state is not None:
                if epoch < 4:
                    for k, v in model.state_dict().items():
                        ema_state[k].copy_(v.detach())
                else:
                    d = args.ema_decay
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                            else:
                                ema_state[k].copy_(v.detach())
            running_loss += float(loss.detach())

        train_loss = running_loss / steps_per_epoch
        ep_s = time.perf_counter() - t_ep

        va_doc = eval_docs_span(model, va_sub_ids, va_sub_off, args.chunk_size, pad_id, device).doc_logits
        val_auc = float(roc_auc_score(va_sub_y, va_doc))
        temp = fit_temperature(va_sub_y, va_doc)

        ho_doc = eval_docs_span(model, ho_ids, ho_off, args.chunk_size, pad_id, device).doc_logits
        ho_m = holdout_breakdown(ho_doc, ho_meta, temp=temp)
        hyb_m = eval_hybrid_suite(model, syn_ids, syn_off, syn_lbls, syn_kinds, args.chunk_size, pad_id, device)

        cur_lr = sched.get_last_lr()[0]
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_auc,
            "temp": temp,
            "lr": cur_lr,
            "epoch_s": ep_s,
            **ho_m,
            **hyb_m,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("auc/val", val_auc, epoch)
        writer.add_scalar("auc/holdout", ho_m["holdout_auc"], epoch)
        writer.add_scalar("auc/wasit", ho_m["wasit_auc"], epoch)
        writer.add_scalar("auc/aita", ho_m["aita_auc"], epoch)
        writer.add_scalar("auc/coai", ho_m["coai_auc"], epoch)
        writer.add_scalar("auc/textsight", ho_m["textsight_auc"], epoch)
        writer.add_scalar("wasit/esl_p_ai", ho_m["wasit_esl_p_ai"], epoch)
        writer.add_scalar("hybrid/tok_auc_raw", hyb_m["hybrid_tok_auc_raw"], epoch)
        writer.add_scalar("hybrid/span_f1", hyb_m["hybrid_span_f1"], epoch)
        writer.add_scalar("hybrid/frac_mae_cross", hyb_m["hybrid_frac_mae_cross"], epoch)
        writer.add_scalar("lr", cur_lr, epoch)

        mark = ""
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(
                {"state_dict": model.state_dict(), "config": asdict(config), "epoch": epoch}, run_dir / "best_val.pt"
            )
            mark = " *"
        print(
            f"  ep {epoch:2d}/{args.epochs} ({ep_s:4.1f}s) | tr={train_loss:.4f} val={val_auc:.4f} | "
            f"ho={ho_m['holdout_auc']:.4f} wasit={ho_m['wasit_auc']:.4f} aita={ho_m['aita_auc']:.4f} "
            f"coai={ho_m['coai_auc']:.4f} ts={ho_m['textsight_auc']:.4f} esl={ho_m['wasit_esl_p_ai']:.3f} | "
            f"tokAUC={hyb_m['hybrid_tok_auc_raw']:.4f} f1={hyb_m['hybrid_span_f1']:.3f} mae={hyb_m['hybrid_frac_mae_cross']:.3f}{mark}"
        )

    torch.save({"state_dict": model.state_dict(), "config": asdict(config), "epoch": args.epochs}, run_dir / "final.pt")
    ckpts_to_eval = ["best_val", "final"]
    if ema_state is not None:
        torch.save({"state_dict": ema_state, "config": asdict(config), "epoch": args.epochs}, run_dir / "ema.pt")
        ckpts_to_eval.append("ema")

    te_ids = np.load(cache / "test.joint32k.ids.npy", mmap_mode="r")
    te_off = np.load(cache / "test.joint32k.offsets.npy")
    te_y = np.load(cache / "test.labels.npy")

    summary = {
        "name": args.name,
        # `run` is the command's function, which JSON cannot hold.
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "run"},
        "params": n_params,
        "f16_mb": round(n_params * 2 / 1e6, 2),
        "best_epoch": best_epoch,
        "total_seconds": round(time.perf_counter() - t_run, 1),
        "checkpoints": {},
    }
    ho_lens = ho_off[1:] - ho_off[:-1]
    ho_y = ho_meta["label"].to_numpy()
    ho_gen = ho_meta["generator"].fill_null("").to_numpy()

    for ckpt_name in ckpts_to_eval:
        model, _ = ConvLex.from_checkpoint(run_dir / f"{ckpt_name}.pt", device=device, fallback=config)
        va_l = eval_docs_span(model, va_ids, va_off, args.chunk_size, pad_id, device).doc_logits
        te_l = eval_docs_span(model, te_ids, te_off, args.chunk_size, pad_id, device).doc_logits
        ho_ev = eval_docs_span(model, ho_ids, ho_off, args.chunk_size, pad_id, device)
        ho_l, ho_pm = ho_ev.doc_logits, ho_ev.pos_mean
        temp = fit_temperature(va_y, va_l)
        ho_m = holdout_breakdown(ho_l, ho_meta, temp=temp)
        hyb_m = eval_hybrid_suite(model, syn_ids, syn_off, syn_lbls, syn_kinds, args.chunk_size, pad_id, device)

        len_bins = {}
        for bname, lo, hi in [("<64", 0, 64), ("64-192", 64, 192), ("192-512", 192, 512), ("512+", 512, 10**9)]:
            m = (ho_lens >= lo) & (ho_lens < hi)
            if m.sum() >= 20 and len(np.unique(ho_y[m])) == 2:
                len_bins[bname] = {"n": int(m.sum()), "auc": round(float(roc_auc_score(ho_y[m], ho_l[m])), 4)}

        ho_p = sigmoid(ho_l / temp)
        gen_recall = {}
        for g in sorted(set(ho_gen[ho_y == 1])):
            if not g:
                continue
            m = (ho_y == 1) & (ho_gen == g)
            if m.sum() >= 15:
                gen_recall[g] = {
                    "n": int(m.sum()),
                    "recall_0.5": round(float((ho_p[m] >= 0.5).mean()), 4),
                    "mean_p": round(float(ho_p[m].mean()), 4),
                }

        summary["checkpoints"][ckpt_name] = {
            "val_auc": float(roc_auc_score(va_y, va_l)),
            "test_auc": float(roc_auc_score(te_y, te_l)),
            "pos_mean_ho_auc": round(float(roc_auc_score(ho_y, ho_pm)), 4),
            "temp": round(temp, 4),
            **{k: round(v, 4) for k, v in ho_m.items()},
            **hyb_m,
            "length_bins": len_bins,
            "gen_recall": gen_recall,
        }
        np.save(run_dir / f"val_logits_{ckpt_name}.npy", va_l)
        np.save(run_dir / f"test_logits_{ckpt_name}.npy", te_l)
        np.save(run_dir / f"holdout_logits_{ckpt_name}.npy", ho_l)
        np.save(run_dir / f"holdout_posmean_{ckpt_name}.npy", ho_pm)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    writer.close()
    print(f"DONE {args.name} in {summary['total_seconds']:.0f}s (best_ep={best_epoch})")
    for k in ckpts_to_eval:
        c = summary["checkpoints"][k]
        print(
            f"  [{k:8s}] test={c['test_auc']:.4f} ho={c['holdout_auc']:.4f} wasit={c['wasit_auc']:.4f} "
            f"aita={c['aita_auc']:.4f} coai={c['coai_auc']:.4f} ts={c['textsight_auc']:.4f} esl={c['wasit_esl_p_ai']:.3f} | "
            f"tokAUC={c['hybrid_tok_auc_raw']:.4f} spanF1={c['hybrid_span_f1']:.4f} mae={c['hybrid_frac_mae_cross']:.4f}"
        )
