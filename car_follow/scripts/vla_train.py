"""Train End-to-End Tracking VLA (Qwen3-VL-2B-Instruct + LoRA + continuous OFT action-chunk head).

Trains on bilingual (English + Korean) 3-frame tracking demonstrations collected by vla_collect.py
(and optional online DAgger correction episodes from vla_eval_run.py --dagger-out).

Loss:
    L = L1(action_chunk) + 0.5 * L1(target_uv | visible) + 0.3 * BCE(vis_logit)

Run from car_follow/:
    uv run python scripts/vla_train.py --data outputs/vla_data/train1 --name vla_v1 --epochs 2
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.car_follow import vla_policy as vp  # noqa: E402


def load_episodes(data_dirs):
    eps = []
    for d in data_dirs:
        root = ROOT / d
        for ep_json in sorted(root.glob("*/episode.json")):
            obj = json.loads(ep_json.read_text(encoding="utf-8"))
            eps.append({"dir": ep_json.parent, "meta": obj["meta"], "steps": obj["steps"]})
    return eps


def split_episodes(eps, val_frac=0.10, seed=0):
    # Split by trial ID so clean+perturbed passes of the same trial stay in the same split
    trial_ids = sorted({e["meta"]["trial"] for e in eps})
    rng = random.Random(seed)
    rng.shuffle(trial_ids)
    n_val = max(2, int(round(len(trial_ids) * val_frac)))
    val_set = set(trial_ids[:n_val])
    tr = [e for e in eps if e["meta"]["trial"] not in val_set]
    va = [e for e in eps if e["meta"]["trial"] in val_set]
    return tr, va


def flatten_samples(eps, stride=1):
    out = []
    for e in eps:
        for s in e["steps"][::stride]:
            out.append((e["dir"], e["meta"]["sentence"], s))
    return out


def make_batch_items(samples, rng, lang_mode="both"):
    items, y_act, y_uv, y_vis = [], [], [], []
    for ep_dir, sent_dict, s in samples:
        lang = rng.choice(("en", "ko")) if lang_mode == "both" else lang_mode
        sent = sent_dict[lang] if isinstance(sent_dict, dict) else sent_dict
        imgs = [Image.open(ep_dir / s[k]).convert("RGB") for k in ("ref", "prev", "cur")]
        prompt = vp.build_prompt_text(sent, s["vel_body"], s["pitch"], s["prev_act"])
        items.append({"imgs": imgs, "prompt": prompt})
        y_act.append(s["chunk"])
        y_uv.append(s["aux"][:2])
        y_vis.append(s["aux"][2])
    return items, np.asarray(y_act, np.float32), np.asarray(y_uv, np.float32), np.asarray(y_vis, np.float32)


def evaluate(vla, val_samples, batch_size, seed=0):
    import torch
    import torch.nn.functional as F

    vla.vlm.eval()
    vla.heads.eval()
    rng = random.Random(seed)
    act_errs, uv_errs, vis_preds, vis_trues = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(val_samples), batch_size):
            chunk = val_samples[i:i + batch_size]
            items, ya, yuv, yv = make_batch_items(chunk, rng)
            inp = vla.prepare_batch(items)
            acts, aux, _ = vla.forward_batch(inp)
            ta = torch.from_numpy(ya).to(vla.device)
            tuv = torch.from_numpy(yuv).to(vla.device)
            tv = torch.from_numpy(yv).to(vla.device)
            act_errs.append(F.l1_loss(acts, ta, reduction="none").mean(dim=(1, 2)).cpu().numpy())
            uv_p = torch.sigmoid(aux[:, :2])
            vis_mask = tv > 0.5
            if vis_mask.any():
                uv_errs.append(F.l1_loss(uv_p[vis_mask], tuv[vis_mask], reduction="none").mean(dim=1).cpu().numpy())
            vis_preds.append(torch.sigmoid(aux[:, 2]).cpu().numpy())
            vis_trues.append(yv)
    vla.vlm.train()
    vla.heads.train()
    vp_arr = np.concatenate(vis_preds)
    vt_arr = np.concatenate(vis_trues)
    vis_acc = float(np.mean((vp_arr >= 0.5) == (vt_arr >= 0.5)))
    return {
        "val_act_l1": round(float(np.concatenate(act_errs).mean()), 4),
        "val_uv_l1": round(float(np.concatenate(uv_errs).mean()), 4) if uv_errs else None,
        "val_vis_acc": round(vis_acc, 4),
        "val_n": len(val_samples),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--name", default="vla_v1")
    p.add_argument("--init-from", default=None, help="checkpoint dir to resume/fine-tune (e.g. for DAgger)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--sample-stride", type=int, default=1)
    p.add_argument("--val-max", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=4000, help="examples between validations")
    p.add_argument("--max-minutes", type=float, default=180.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    eps = load_episodes(args.data)
    tr_eps, va_eps = split_episodes(eps, val_frac=0.10, seed=args.seed)
    tr_samples = flatten_samples(tr_eps, stride=args.sample_stride)
    va_samples = flatten_samples(va_eps, stride=max(1, args.sample_stride))
    if len(va_samples) > args.val_max:
        rng_v = random.Random(args.seed)
        va_samples = rng_v.sample(va_samples, args.val_max)
    print(f"Episodes: train={len(tr_eps)} ({len(tr_samples)} steps), val={len(va_eps)} ({len(va_samples)} steps)",
          flush=True)

    out_dir = ROOT / "outputs" / "vla_models" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    vla = vp.CarFollowVLA(lora_rank=args.rank, checkpoint=args.init_from, trainable=True)
    params = vla.trainable_parameters()
    print(f"Trainable params: {sum(q.numel() for q in params)/1e6:.2f} M", flush=True)

    total_ex = int(len(tr_samples) * args.epochs)
    total_steps = max(1, total_ex // (args.batch_size * args.accum))
    warm = max(1, min(60, total_steps // 10))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 1.0) * 0.5 * (1.0 + math.cos(math.pi * min(s / total_steps, 1.0)))
    )

    history, best_l1 = [], math.inf
    vla.vlm.train()
    vla.heads.train()
    opt.zero_grad(set_to_none=True)

    done, opt_steps, micro = 0, 0, 0
    buf_loss, buf_act, buf_n = 0.0, 0.0, 0
    pool = []
    t0 = time.monotonic()

    def run_val(tag):
        nonlocal best_l1
        m = evaluate(vla, va_samples, args.batch_size, seed=args.seed)
        m["examples"] = done
        m["elapsed_min"] = round((time.monotonic() - t0) / 60.0, 1)
        history.append(m)
        print("VAL", json.dumps(m), flush=True)
        meta = {"args": vars(args), "history": history, "best_val_act_l1": min(best_l1, m["val_act_l1"])}
        vla.save(out_dir / "last", meta=meta)
        if m["val_act_l1"] < best_l1:
            best_l1 = m["val_act_l1"]
            vla.save(out_dir / "best", meta=meta)
            print(f"Saved new best checkpoint ({tag}) val_act_l1={best_l1:.4f}", flush=True)
        (out_dir / "train_log.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    while done < total_ex:
        if len(pool) < args.batch_size:
            pool = list(tr_samples)
            rng.shuffle(pool)
        batch_s = [pool.pop() for _ in range(args.batch_size)]
        items, ya, yuv, yv = make_batch_items(batch_s, rng)
        inp = vla.prepare_batch(items)
        acts, aux, _ = vla.forward_batch(inp)

        ta = torch.from_numpy(ya).to(vla.device)
        tuv = torch.from_numpy(yuv).to(vla.device)
        tv = torch.from_numpy(yv).to(vla.device)

        # Slightly upweight step 0 (immediate executed action)
        w_k = torch.tensor([1.4, 1.0, 0.8, 0.8], device=vla.device).view(1, 4, 1)
        loss_act = (F.l1_loss(acts, ta, reduction="none") * w_k).mean()
        vis_mask = tv > 0.5
        loss_uv = F.l1_loss(torch.sigmoid(aux[vis_mask, :2]), tuv[vis_mask]) if vis_mask.any() else acts.sum() * 0.0
        # Upweight rare occluded/invisible frames (vis==0) so p_visible responds sharply to occlusion
        vis_w = torch.where(tv < 0.5, torch.full_like(tv, 8.0), torch.ones_like(tv))
        loss_vis = (F.binary_cross_entropy_with_logits(aux[:, 2], tv, reduction="none") * vis_w).mean()
        loss = loss_act + 1.2 * loss_uv + 0.4 * loss_vis

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at example {done}")
        (loss / args.accum).backward()
        micro += 1
        done += len(batch_s)
        buf_loss += float(loss.item())
        buf_act += float(loss_act.item())
        buf_n += 1

        if micro % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_steps += 1

        if done % 400 < args.batch_size and buf_n > 0:
            el = time.monotonic() - t0
            rate = done / max(el, 1e-6)
            eta = (total_ex - done) / max(rate, 1e-6) / 60.0
            print(f"{done}/{total_ex} loss={buf_loss/buf_n:.4f} act_l1={buf_act/buf_n:.4f} "
                  f"lr={sched.get_last_lr()[0]:.1e} {rate:.1f} ex/s eta={eta:.1f}m "
                  f"gpu={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
            buf_loss, buf_act, buf_n = 0.0, 0.0, 0

        if args.eval_every and done % args.eval_every < args.batch_size and done < total_ex:
            run_val(f"step_{done}")

        if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
            print(f"Reached {args.max_minutes} min limit", flush=True)
            break

    run_val("final")
    print(f"Finished training in {(time.monotonic()-t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

