"""Train ConvLex with per-token supervision on same-domain CutMix.

Losses, per batch:

- document BCE on pure documents (plus each branch's own BCE), which keeps detection sharp;
- chunk BCE against each chunk's fraction of AI tokens, on pure and spliced chunks alike;
- per-token BCE against the splice's token labels, down-weighted around the seams;
- Huber loss between the document's mean token probability and its true AI fraction.

Each epoch is evaluated on the nine holdout benchmarks and the synthetic hybrid suite, and the
weights are saved for the best validation AUC, for the last epoch and, with an EMA, for the average.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .data import PackedSpanCollate, SpanCutMixTrainDataset, boundary_lut, build_synthetic_hybrid_eval
from .evaluate import eval_docs_span, eval_hybrid_suite, fit_temperature, holdout_breakdown, sigmoid
from .model import ConvLex, ModelConfig

if TYPE_CHECKING:
    import argparse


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
        chunk_size=args.chunk_size,
        max_chunks=args.max_chunks,
        dropout=args.dropout,
        spatial_dropout=args.spatial_dropout,
    )
    pad_id = config.pad_id
    lut = boundary_lut(config.n_embeddings)

    print(
        f"\n=== SPAN RUN: {args.name} | p_cross={args.p_cross} p_same={args.p_same} pos_w={args.pos_loss_weight} frac_w={args.frac_loss_weight} ==="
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

    soft_labels = tr_y.astype(np.float32)
    if args.teacher_logits:
        t_logits = np.load(args.teacher_logits)
        t_probs = sigmoid(t_logits / args.distill_temp).astype(np.float32)
        soft_labels = ((1.0 - args.distill_alpha) * tr_y.astype(np.float32) + args.distill_alpha * t_probs).astype(
            np.float32
        )
        human_soft, ai_soft = soft_labels[tr_y == 0].mean(), soft_labels[tr_y == 1].mean()
        print(
            f"  distill: alpha={args.distill_alpha} T={args.distill_temp} | hu_soft={human_soft:.3f} ai_soft={ai_soft:.3f}"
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
        p_same=args.p_same,
        seed=args.seed,
        soft_labels=soft_labels if args.teacher_logits else None,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=PackedSpanCollate(args.max_chunks, pad_id),
        num_workers=8,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    # Stratified val subset for fast per-epoch eval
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

    # Fixed synthetic holdout splice suite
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
        fused=True,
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
            ids, flat_ty, flat_tw, index, cm, chunk_y, doc_y, true_frac, is_pure = (
                t.to(device, non_blocking=True) for t in batch
            )
            flat_ids, doc_idx = ids.long(), index.long()

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                doc_logits, chunk_logits, branch_logits, flat_pos, chunk_mask = train_model(flat_ids, doc_idx, cm)

                # 1) Pure doc classification loss (keeps binary detection razor-sharp)
                pure_f = is_pure.to(doc_logits.dtype)
                pure_denom = pure_f.sum().clamp(min=1.0)
                l_doc = (
                    functional.binary_cross_entropy_with_logits(doc_logits, doc_y, reduction="none") * pure_f
                ).sum() / pure_denom
                l_syn = (
                    functional.binary_cross_entropy_with_logits(branch_logits[:, 0], doc_y, reduction="none") * pure_f
                ).sum() / pure_denom
                l_lex = (
                    functional.binary_cross_entropy_with_logits(branch_logits[:, 1], doc_y, reduction="none") * pure_f
                ).sum() / pure_denom
                doc_loss = 0.5 * l_doc + 0.35 * l_syn + 0.35 * l_lex

                # 2) Chunk-level continuous fraction BCE (works on both pure and spliced chunks)
                real_cf = chunk_mask.to(chunk_logits.dtype)
                chunk_loss = (
                    functional.binary_cross_entropy_with_logits(chunk_logits, chunk_y, reduction="none") * real_cf
                ).sum() / real_cf.sum().clamp(min=1.0)

                # 3) Per-token hotspot BCE (weighted by seam mask, zero on pad)
                tok_real = flat_ids.ne(pad_id).to(flat_pos.dtype)
                tok_w = flat_tw.to(flat_pos.dtype) * tok_real
                pos_loss = (
                    functional.binary_cross_entropy_with_logits(flat_pos, flat_ty, reduction="none") * tok_w
                ).sum() / tok_w.sum().clamp(min=1.0)

                # 4) Document AI-fraction regression loss from mean(sigmoid(pos_logits))
                tok_prob = torch.sigmoid(flat_pos) * tok_real  # [N_pad, L]
                chunk_prob_sum = tok_prob.sum(dim=1)  # [N_pad]
                chunk_tok_cnt = tok_real.sum(dim=1)  # [N_pad]
                doc_prob_sum = (chunk_prob_sum[doc_idx] * real_cf).sum(dim=1)
                doc_tok_cnt = (chunk_tok_cnt[doc_idx] * real_cf).sum(dim=1).clamp(min=1.0)
                pred_frac = doc_prob_sum / doc_tok_cnt
                frac_loss = functional.smooth_l1_loss(pred_frac, true_frac, beta=0.05)

                loss = (
                    doc_loss
                    + args.chunk_loss_weight * chunk_loss
                    + args.pos_loss_weight * pos_loss
                    + args.frac_loss_weight * frac_loss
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

        va_doc, va_pm, _, _ = eval_docs_span(model, va_sub_ids, va_sub_off, args.chunk_size, pad_id, device)
        val_auc = float(roc_auc_score(va_sub_y, va_doc))
        temp = fit_temperature(va_sub_y, va_doc)
        temp_pos = fit_temperature(va_sub_y, va_pm)

        ho_doc, ho_pm, _, _ = eval_docs_span(model, ho_ids, ho_off, args.chunk_size, pad_id, device)
        ho_m = holdout_breakdown(ho_doc, ho_meta, temp=temp)
        hyb_m = eval_hybrid_suite(
            model, syn_ids, syn_off, syn_lbls, syn_kinds, args.chunk_size, pad_id, device, temp_pos=temp_pos
        )

        cur_lr = sched.get_last_lr()[0]
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_auc,
            "temp": temp,
            "temp_pos": temp_pos,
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
        writer.add_scalar("hybrid/tok_auc_sm15", hyb_m["hybrid_tok_auc_sm15"], epoch)
        writer.add_scalar("hybrid/span_f1", hyb_m["hybrid_span_f1"], epoch)
        writer.add_scalar("hybrid/frac_mae_cross", hyb_m["hybrid_frac_mae_cross"], epoch)
        writer.add_scalar("lr", cur_lr, epoch)

        mark = ""
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best_val.pt")
            mark = " *"
        print(
            f"  ep {epoch:2d}/{args.epochs} ({ep_s:4.1f}s) | tr={train_loss:.4f} val={val_auc:.4f} | "
            f"ho={ho_m['holdout_auc']:.4f} wasit={ho_m['wasit_auc']:.4f} aita={ho_m['aita_auc']:.4f} "
            f"coai={ho_m['coai_auc']:.4f} ts={ho_m['textsight_auc']:.4f} esl={ho_m['wasit_esl_p_ai']:.3f} | "
            f"tokAUC={hyb_m['hybrid_tok_auc_sm15']:.4f} f1={hyb_m['hybrid_span_f1']:.3f} mae={hyb_m['hybrid_frac_mae_cross']:.3f}{mark}"
        )

    torch.save(model.state_dict(), run_dir / "final.pt")
    ckpts_to_eval = ["best_val", "final"]
    if ema_state is not None:
        torch.save(ema_state, run_dir / "ema.pt")
        ckpts_to_eval.append("ema")

    te_ids = np.load(cache / "test.joint32k.ids.npy", mmap_mode="r")
    te_off = np.load(cache / "test.joint32k.offsets.npy")
    te_y = np.load(cache / "test.labels.npy")

    summary = {
        "name": args.name,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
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
        model.load_state_dict(torch.load(run_dir / f"{ckpt_name}.pt", map_location=device, weights_only=True))
        va_l, va_pm, _, _ = eval_docs_span(model, va_ids, va_off, args.chunk_size, pad_id, device)
        te_l, _, _, _ = eval_docs_span(model, te_ids, te_off, args.chunk_size, pad_id, device)
        ho_l, ho_pm, _, _ = eval_docs_span(model, ho_ids, ho_off, args.chunk_size, pad_id, device)
        temp = fit_temperature(va_y, va_l)
        temp_pos = fit_temperature(va_y, va_pm)
        ho_m = holdout_breakdown(ho_l, ho_meta, temp=temp)
        hyb_m = eval_hybrid_suite(
            model, syn_ids, syn_off, syn_lbls, syn_kinds, args.chunk_size, pad_id, device, temp_pos=temp_pos
        )

        # Length-binned holdout AUC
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
            "temp_pos": round(temp_pos, 4),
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
            f"tokAUC={c['hybrid_tok_auc_sm15']:.4f} spanF1={c['hybrid_span_f1']:.4f} mae={c['hybrid_frac_mae_cross']:.4f}"
        )
