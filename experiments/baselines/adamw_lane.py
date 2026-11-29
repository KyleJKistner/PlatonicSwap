#!/usr/bin/env python3
"""adamw_lane.py — external full-batch AdamW on the identical quiet lane (Phase F Exp F2, arm b).

The objective is NOT re-implemented here: `run_adamw` drives `QuietLaneProblem.eval_loss_and_grad` (or any object with
the same interface, e.g. `experiments.baselines.lora_rank64.LoRAProblem`), so loss, batches, FP32 eager graph, explicit
ridge `0.5 * gamma * ||dW||_F^2` and folded-BF16 checkpoint selection are byte-for-byte those of GN v2.
AdamW's own weight decay is 0 (the ridge is already in the gradient).

Budgeting: the loop stops when the next step would overrun `time_budget_s` (wall-clock, device-synchronised, counted
from `t_start`, which the caller sets BEFORE building the problem so construction is billed like GN's), or at
`max_steps`. Checkpoint selection mirrors GN v2: every `ckpt_every` steps (and at the end) the current deltas are folded
to BF16 and the exact training objective is evaluated on the folded model; the best folded snapshot is returned.
Folded checks are billed inside the budget (GN bills its own folded checks too).

Never imported by `platonicswap/`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from platonicswap import quiet_lane_gn as QGN


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


@dataclass
class AdamWRunConfig:
    lr: float
    time_budget_s: float
    max_steps: int = 1_000_000
    ckpt_every: int = 25
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    pass_snapshot_steps: Tuple[int, ...] = ()     # also keep raw snapshots at these step counts (equal-data-pass view)
    log_every: int = 25


@dataclass
class AdamWResult:
    best_snap: List[torch.Tensor]
    best_step: int
    best_folded_loss: float
    final_snap: List[torch.Tensor]
    steps: int
    elapsed_s: float
    stop_reason: str
    history: List[Dict[str, Any]]
    ckpts: List[Dict[str, Any]]
    pass_snaps: Dict[int, List[torch.Tensor]] = field(default_factory=dict)


def run_adamw(prob, rc: AdamWRunConfig, t_start: Optional[float] = None, log: Callable[[str], None] = print) -> AdamWResult:
    """Full-batch deterministic AdamW on `prob.params` using `prob.eval_loss_and_grad` (gradient includes the ridge)."""
    dev = prob.dev
    if t_start is None:
        sync(dev)
        t_start = time.time()
    opt = torch.optim.AdamW(prob.params, lr=rc.lr, betas=rc.betas, eps=rc.eps, weight_decay=0.0)
    bf16 = getattr(prob.cfg, "bf16_dtype", torch.bfloat16)

    ckpts: List[Dict[str, Any]] = []
    best: Dict[str, Any] = {"loss": float("inf"), "step": 0, "snap": prob.snapshot()}

    def folded_check(step: int) -> None:
        f = prob.materialize_folded_model(dtype=bf16)
        fl, ft, fr = prob.eval_folded_loss(f)
        del f
        ckpts.append({"step": step, "folded_loss": fl, "folded_task": ft, "folded_ret": fr,
                      "elapsed_s": round(time.time() - t_start, 2)})
        if math.isfinite(fl) and fl < best["loss"]:
            best.update(loss=fl, step=step, snap=prob.snapshot())

    folded_check(0)
    sync(dev)
    t_loop0 = time.time()
    history: List[Dict[str, Any]] = []
    pass_snaps: Dict[int, List[torch.Tensor]] = {}
    pass_set = set(int(s) for s in rc.pass_snapshot_steps)
    step, stop_reason, last_checked = 0, "max_steps", 0
    while step < rc.max_steps:
        loss, task, ret, reg, g_list, _ = prob.eval_loss_and_grad(need_grad=True)
        if not math.isfinite(loss):
            stop_reason = "nonfinite_loss"
            break
        for p, g in zip(prob.params, g_list):
            p.grad = g
        opt.step()
        step += 1
        history.append({"step": step, "loss_pre": loss, "task_pre": task, "ret_pre": ret, "reg_pre": reg})
        if step in pass_set:
            pass_snaps[step] = prob.snapshot()
        if rc.ckpt_every > 0 and step % rc.ckpt_every == 0:
            folded_check(step)
            last_checked = step
        sync(dev)
        elapsed = time.time() - t_start
        if rc.log_every > 0 and (step % rc.log_every == 0 or step == 1):
            log(f"    [AdamW lr={rc.lr:g} step {step}] loss(pre)={loss:.4f} task={task:.4f} ret={ret:.4f} reg={reg:.5f} "
                f"| best folded {best['loss']:.4f}@{best['step']} | {elapsed:.0f}s/{rc.time_budget_s:.0f}s")
        if elapsed + (time.time() - t_loop0) / step > rc.time_budget_s:
            stop_reason = "time_budget"
            break
    if step > last_checked:
        folded_check(step)
    sync(dev)
    return AdamWResult(best_snap=best["snap"], best_step=int(best["step"]), best_folded_loss=float(best["loss"]),
                       final_snap=prob.snapshot(), steps=step, elapsed_s=round(time.time() - t_start, 2),
                       stop_reason=stop_reason, history=history, ckpts=ckpts, pass_snaps=pass_snaps)


# ------------------------------------------------------------------------------------------------ identical-lane problem
def build_lane_problem(m_init, mR, mD, att_batches, ret_group_batches, target_groups, cfg: "QGN.QuietLaneGNConfig",
                       teacher_att_cache=None, logit_batches=None) -> "QGN.QuietLaneProblem":
    """The exact QuietLaneProblem GN v2 builds inside `compile_quiet_lane_gn_v2` (same slices, init, objective)."""
    return QGN.QuietLaneProblem(m_exp=m_init, mR=mR, mD=mD, att_batches=att_batches, ret_group_batches=ret_group_batches,
                                target_groups=target_groups, cfg=cfg, logit_batches=logit_batches,
                                teacher_att_cache=teacher_att_cache)


def lane_deltas(prob, snap: Optional[Sequence[torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
    """Compact FP32 lane deltas keyed by block name (same format as `QuietLaneGNResult.fp32_deltas`)."""
    vals = snap if snap is not None else [p.detach() for p in prob.params]
    return {name: v.detach().cpu().clone() for name, v in zip(prob.block_names, vals)}


def lane_param_count(prob) -> int:
    return int(sum(p.numel() for p in prob.params))
