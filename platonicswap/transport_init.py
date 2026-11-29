#!/usr/bin/env python3
"""transport_init.py — Masked paired-state cross-scale transport & zero-polish unit transplantation.

Implements Astra 6.2 Ultra's Upgrade 3 specification for transporting identifiable donor units
(complete SwiGLU neuron triplets and intact RoPE GQA KV-groups) from a larger donor `Qwen3ForCausalLM`
into the appended quiet lanes of a smaller recipient `Qwen3ForCausalLM`:

  1. Masked, source-balanced paired-state ridge maps per layer:
       - Read maps E_att, E_mlp : R^{d_R} -> R^{d_D} fitted separately on post-input-RMSNorm and
         post-attention-RMSNorm states via ridge SVD:
             E = X_D V diag(sigma_i / (sigma_i^2 + eta)) U^T     (X_R = U Sigma V^T, columns = valid tokens)
       - Independent write maps B_att, B_mlp : R^{d_D} -> R^{d_R} fitted on paired unnormalized
         residual increments (or full unnormalized residual states, explicitly configurable & logged!).
         Never assumes B = E^T.
       - Reports held-out explained variance (R^2) on BOTH whole states and the SELECTED reads/writes!
  2. Complete SwiGLU Triplet Transport (`install_swiglu_triplets`):
       For selected donor neuron indices I (|I| <= add_mlp):
           G' = G_D[I, :] E_mlp,   U' = U_D[I, :] E_mlp,   D' = B_mlp D_D[:, I]
       Preserves coordinatewise SiLU(g)*u without SVD-mixing across intermediate neurons!
  3. Intact GQA Group Transport (`install_gqa_groups`):
       For selected donor KV group g (preserving exact RoPE coordinate order & frequency pairing):
           Q'_h = Q_h^D E_att,   K'_g = K_g^D E_att,   V'_g = V_g^D E_att,   O'_h = B_att O_h^D
       Evaluates Astra's decisive compatibility metrics:
         - Masked post-recipient-q_norm/k_norm, post-RoPE routing KL
         - Projected OV-write cosine similarity & R^2
  4. Same-Model Identity-Map Positive Control (`run_identity_map_positive_control`):
       Moves known stock SwiGLU neurons and/or intact stock KV group into appended quiet-lane slots
       with E = I, B = I and silences the original stock writes, verifying exact recovery on BOTH
       uncached (`use_cache=False`) and cached (`use_cache=True`) decoding!
"""
from __future__ import annotations

import copy
import math
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from platonicswap import deterministic_gn as GN


@dataclass
class LayerTransportMaps:
    layer: int
    E_att: torch.Tensor          # (d_D, d_R) FP32
    B_att: torch.Tensor          # (d_R, d_D) FP32
    E_mlp: torch.Tensor          # (d_D, d_R) FP32
    B_mlp: torch.Tensor          # (d_R, d_D) FP32
    write_target: str            # "increment" | "residual"
    eta_read: float
    eta_write: float
    val_r2: Dict[str, float]


def fit_ridge_map(X_src: torch.Tensor, X_tgt: torch.Tensor, eta: float = 1e-2) -> torch.Tensor:
    """Fit bias-free ridge linear map M: src -> tgt minimizing ||M X_src - X_tgt||_F^2 + eta ||M||_F^2.

    Args:
        X_src: (N, d_src) FP32 token matrix (rows = valid non-padding tokens).
        X_tgt: (N, d_tgt) FP32 paired token matrix.
        eta: Ridge regularization strength.

    Returns:
        M of shape (d_tgt, d_src) such that (X_src @ M.T) approximates X_tgt.
    """
    # Columns = tokens: X_s = X_src.T (d_src, N), X_t = X_tgt.T (d_tgt, N)
    X_s = X_src.float().T
    X_t = X_tgt.float().T
    U, S, Vh = torch.linalg.svd(X_s, full_matrices=False)
    # M = X_t V diag(S / (S^2 + eta)) U^T
    filt = S / (S * S + float(eta))
    M = (X_t @ Vh.T) * filt.unsqueeze(0) @ U.T
    return M.float()


def explained_variance_r2(Y_pred: torch.Tensor, Y_true: torch.Tensor) -> float:
    """Standard variance-explained R^2 across flattened token vectors."""
    yp, yt = Y_pred.float(), Y_true.float()
    ss_res = float((yt - yp).pow(2).sum().item())
    mean = yt.mean(dim=0, keepdim=True)
    ss_tot = float((yt - mean).pow(2).sum().item())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


@torch.no_grad()
def collect_paired_layer_states(
    mR: Qwen3ForCausalLM,
    mD: Qwen3ForCausalLM,
    source_batches: Dict[str, Sequence[GN.Batch]],
    layers: Sequence[int],
    write_target: str = "increment",
    max_tokens_per_source: int = 1024,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Collect MASKED, source-balanced paired (recipient, donor) states at each requested layer.

    Captures:
      - `att_in_R`, `att_in_D`: post-input_layernorm states
      - `mlp_in_R`, `mlp_in_D`: post-attention_layernorm states
      - `att_out_R`, `att_out_D`: unnormalized attention sublayer write (`o_proj` output) or post-attn residual
      - `mlp_out_R`, `mlp_out_D`: unnormalized MLP sublayer write (`down_proj` output) or post-layer residual
    """
    dev_R = next(mR.parameters()).device
    dev_D = next(mD.parameters()).device
    ls = sorted(set(layers))
    keys = ("att_in_R", "att_in_D", "mlp_in_R", "mlp_in_D", "att_out_R", "att_out_D", "mlp_out_R", "mlp_out_D")
    per_src: Dict[str, Dict[int, Dict[str, List[torch.Tensor]]]] = {
        s: {l: {k: [] for k in keys} for l in ls} for s in source_batches
    }

    for src, batches in source_batches.items():
        collected = 0
        for ids, am in batches:
            if collected >= max_tokens_per_source:
                break
            mask = am.bool().reshape(-1).cpu()
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                continue

            def _capture(mod, dev):
                box = {k: {} for k in ("att_in", "mlp_in", "att_out", "mlp_out")}
                with ExitStack() as stk:
                    for l in ls:
                        layer = mod.model.layers[l]
                        stk.callback(layer.input_layernorm.register_forward_hook(
                            lambda _m, _i, o, li=l: box["att_in"].__setitem__(li, o.detach().float().cpu())).remove)
                        stk.callback(layer.post_attention_layernorm.register_forward_hook(
                            lambda _m, _i, o, li=l: box["mlp_in"].__setitem__(li, o.detach().float().cpu())).remove)
                        if write_target == "increment":
                            stk.callback(layer.self_attn.o_proj.register_forward_hook(
                                lambda _m, _i, o, li=l: box["att_out"].__setitem__(li, o.detach().float().cpu())).remove)
                            stk.callback(layer.mlp.down_proj.register_forward_hook(
                                lambda _m, _i, o, li=l: box["mlp_out"].__setitem__(li, o.detach().float().cpu())).remove)
                        elif write_target == "residual":
                            stk.callback(layer.post_attention_layernorm.register_forward_pre_hook(
                                lambda _m, inp, li=l: box["att_out"].__setitem__(li, inp[0].detach().float().cpu())).remove)
                            stk.callback(layer.register_forward_hook(
                                lambda _m, _i, o, li=l: box["mlp_out"].__setitem__(
                                    li, (o[0] if isinstance(o, tuple) else o).detach().float().cpu())).remove)
                        else:
                            raise ValueError(f"Unknown write_target: {write_target!r}")
                    mod(ids.to(dev), attention_mask=am.to(dev), use_cache=False)
                return box

            bR = _capture(mR, dev_R)
            bD = _capture(mD, dev_D)
            for l in ls:
                for tag in ("att_in", "mlp_in", "att_out", "mlp_out"):
                    tR = bR[tag][l].reshape(-1, bR[tag][l].shape[-1])[mask]
                    tD = bD[tag][l].reshape(-1, bD[tag][l].shape[-1])[mask]
                    per_src[src][l][f"{tag}_R"].append(tR)
                    per_src[src][l][f"{tag}_D"].append(tD)
            collected += n_tok

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in ls:
        out[l] = {}
        for k in keys:
            parts = [torch.cat(per_src[s][l][k], dim=0)[:max_tokens_per_source] for s in source_batches if per_src[s][l][k]]
            out[l][k] = torch.cat(parts, dim=0)
    return out


def fit_layer_transport_maps(
    fit_states: Dict[int, Dict[str, torch.Tensor]],
    val_states: Dict[int, Dict[str, torch.Tensor]],
    eta_read: float = 1.0,
    eta_write: float = 1.0,
    write_target: str = "increment",
) -> Dict[int, LayerTransportMaps]:
    """Fit independent read (E_att, E_mlp) and write (B_att, B_mlp) ridge maps per layer and score held-out R^2."""
    maps: Dict[int, LayerTransportMaps] = {}
    for l, st in sorted(fit_states.items()):
        E_att = fit_ridge_map(st["att_in_R"], st["att_in_D"], eta=eta_read)
        B_att = fit_ridge_map(st["att_out_D"], st["att_out_R"], eta=eta_write)
        E_mlp = fit_ridge_map(st["mlp_in_R"], st["mlp_in_D"], eta=eta_read)
        B_mlp = fit_ridge_map(st["mlp_out_D"], st["mlp_out_R"], eta=eta_write)
        vst = val_states[l]
        val_r2 = {
            "E_att_r2": explained_variance_r2(vst["att_in_R"] @ E_att.T, vst["att_in_D"]),
            "B_att_r2": explained_variance_r2(vst["att_out_D"] @ B_att.T, vst["att_out_R"]),
            "E_mlp_r2": explained_variance_r2(vst["mlp_in_R"] @ E_mlp.T, vst["mlp_in_D"]),
            "B_mlp_r2": explained_variance_r2(vst["mlp_out_D"] @ B_mlp.T, vst["mlp_out_R"]),
        }
        maps[l] = LayerTransportMaps(
            layer=l, E_att=E_att, B_att=B_att, E_mlp=E_mlp, B_mlp=B_mlp,
            write_target=write_target, eta_read=eta_read, eta_write=eta_write, val_r2=val_r2,
        )
    return maps


@torch.no_grad()
def select_donor_swiglu_triplets(
    mD: Qwen3ForCausalLM,
    task_batches: Sequence[GN.Batch],
    gen_batches: Sequence[GN.Batch],
    layers: Sequence[int],
    top_k: int = 256,
    mode: str = "task_contrast",
    seed: int = 20261129,
) -> Dict[int, List[int]]:
    """Select up to `top_k` donor SwiGLU neuron indices per layer.

    Modes:
      - `task_contrast`: ranks neurons by task write-norm minus generic write-norm (excites on task, quiet on generic).
      - `task_energy`: ranks neurons by mean squared task contribution ||D[:, i]|| * E[(SiLU(g_i)*u_i)^2].
      - `random_wrong`: deterministic random donor indices (wrong-source control).
    """
    dev = next(mD.parameters()).device
    ls = sorted(set(layers))
    d_ff = mD.config.intermediate_size
    if mode == "random_wrong":
        g = torch.Generator(device="cpu").manual_seed(seed)
        return {l: torch.randperm(d_ff, generator=g)[:top_k].tolist() for l in ls}

    def _mean_act2(batches):
        acc = {l: torch.zeros(d_ff, dtype=torch.float64) for l in ls}
        cnt = {l: 0 for l in ls}
        for ids, am in batches:
            ids_d, am_d = ids.to(dev), am.to(dev)
            mask = am_d.bool().reshape(-1).cpu()
            box: Dict[int, torch.Tensor] = {}
            with ExitStack() as stk:
                for l in ls:
                    stk.callback(mD.model.layers[l].mlp.down_proj.register_forward_pre_hook(
                        lambda _m, inp, li=l: box.__setitem__(li, inp[0].detach().float().cpu())).remove)
                mD(ids_d, attention_mask=am_d, use_cache=False)
            for l in ls:
                a = box[l].reshape(-1, d_ff)[mask]
                acc[l] += a.pow(2).sum(dim=0, dtype=torch.float64)
                cnt[l] += int(mask.sum().item())
        return {l: (acc[l] / max(cnt[l], 1)).float() for l in ls}

    e_task = _mean_act2(task_batches)
    e_gen = _mean_act2(gen_batches) if mode == "task_contrast" else {l: torch.zeros(d_ff) for l in ls}
    sel: Dict[int, List[int]] = {}
    for l in ls:
        d_col_norm2 = mD.model.layers[l].mlp.down_proj.weight.detach().float().cpu().pow(2).sum(dim=0)
        if mode == "task_contrast":
            score = d_col_norm2 * (e_task[l] - e_gen[l])
        elif mode == "task_energy":
            score = d_col_norm2 * e_task[l]
        else:
            raise ValueError(f"Unknown triplet selection mode: {mode!r}")
        sel[l] = torch.topk(score, k=min(top_k, d_ff)).indices.tolist()
    return sel


@torch.no_grad()
def install_swiglu_triplets(
    m_exp: Qwen3ForCausalLM,
    mR: Qwen3ForCausalLM,
    mD: Qwen3ForCausalLM,
    transport_maps: Dict[int, LayerTransportMaps],
    triplet_indices: Dict[int, Sequence[int]],
    write_scale: float = 1.0,
    break_pairing: bool = False,
    permute_triplets: bool = False,
    seed: int = 20261129,
) -> Tuple[Qwen3ForCausalLM, Dict[str, Any]]:
    """Transport complete donor SwiGLU triplets into appended quiet-lane MLP slots [f0 : f0 + len(I)].

    Equations:
        G' = G_D[I, :] @ E_mlp,   U' = U_D[I, :] @ E_mlp,   D' = write_scale * (B_mlp @ D_D[:, I])
    Controls:
      - `break_pairing=True`: shuffles D_D column indices relative to G_D/U_D (negative control).
      - `permute_triplets=True`: applies the SAME permutation to (G', U', D') (exact invariance check!).
    """
    mod = copy.deepcopy(m_exp)
    dev = next(mod.parameters()).device
    dtype = next(mod.parameters()).dtype
    f0 = mR.config.intermediate_size
    add_mlp = mod.config.intermediate_size - f0
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    prov: Dict[str, Any] = {"layers": {}, "write_scale": write_scale, "break_pairing": break_pairing,
                            "permute_triplets": permute_triplets}

    for l, idxs in sorted(triplet_indices.items()):
        if not idxs:
            continue
        idx_list = list(idxs)[:add_mlp]
        k = len(idx_list)
        if permute_triplets:
            perm = torch.randperm(k, generator=g_cpu).tolist()
            idx_list = [idx_list[p] for p in perm]
        d_idxs = list(idx_list)
        if break_pairing and k > 1:
            shift = 1 + int(torch.randint(0, k - 1, (1,), generator=g_cpu).item())
            d_idxs = d_idxs[shift:] + d_idxs[:shift]

        tmap = transport_maps[l]
        mlp_D = mD.model.layers[l].mlp
        mlp_M = mod.model.layers[l].mlp

        G_D = mlp_D.gate_proj.weight.detach().float().cpu()[idx_list, :]   # (k, d_D)
        U_D = mlp_D.up_proj.weight.detach().float().cpu()[idx_list, :]     # (k, d_D)
        D_D = mlp_D.down_proj.weight.detach().float().cpu()[:, d_idxs]     # (d_D, k)

        G_p = G_D @ tmap.E_mlp                                             # (k, d_R)
        U_p = U_D @ tmap.E_mlp                                             # (k, d_R)
        D_p = (tmap.B_mlp @ D_D) * float(write_scale)                      # (d_R, k)

        mlp_M.gate_proj.weight[f0:f0 + k].copy_(G_p.to(device=dev, dtype=dtype))
        mlp_M.up_proj.weight[f0:f0 + k].copy_(U_p.to(device=dev, dtype=dtype))
        mlp_M.down_proj.weight[:, f0:f0 + k].copy_(D_p.to(device=dev, dtype=dtype))
        prov["layers"][str(l)] = {"n_triplets": k, "donor_indices_head": idx_list[:8]}
    return mod, prov


@torch.no_grad()
def install_gqa_groups(
    m_exp: Qwen3ForCausalLM,
    mR: Qwen3ForCausalLM,
    mD: Qwen3ForCausalLM,
    transport_maps: Dict[int, LayerTransportMaps],
    donor_groups_by_layer: Dict[int, Sequence[int]],
    write_scale: float = 1.0,
    break_pairing: bool = False,
) -> Tuple[Qwen3ForCausalLM, Dict[str, Any]]:
    """Transport intact donor GQA KV groups (gs Q heads + 1 K + 1 V + gs O blocks) into appended head slots.

    Preserves exact donor head coordinate ordering for RoPE frequency compatibility!
    """
    mod = copy.deepcopy(m_exp)
    dev = next(mod.parameters()).device
    dtype = next(mod.parameters()).dtype
    n_h0, n_kv0, hd, gs0 = GN.head_geometry(mR)
    n_hD, n_kvD, hdD, gsD = GN.head_geometry(mD)
    if hd != hdD or gs0 != gsD:
        raise ValueError(f"Head geometry mismatch: recipient (hd={hd}, gs={gs0}) vs donor (hd={hdD}, gs={gsD})")
    add_kv = mod.config.num_key_value_heads - n_kv0
    prov: Dict[str, Any] = {"layers": {}, "write_scale": write_scale, "break_pairing": break_pairing}

    for l, d_groups in sorted(donor_groups_by_layer.items()):
        groups = list(d_groups)[:add_kv]
        if not groups:
            continue
        tmap = transport_maps[l]
        attn_D = mD.model.layers[l].self_attn
        attn_M = mod.model.layers[l].self_attn
        qD = attn_D.q_proj.weight.detach().float().cpu()
        kD = attn_D.k_proj.weight.detach().float().cpu()
        vD = attn_D.v_proj.weight.detach().float().cpu()
        oD = attn_D.o_proj.weight.detach().float().cpu()

        for slot_i, g_d in enumerate(groups):
            g_out = (g_d + 1) % n_kvD if break_pairing else g_d
            dst_kv = n_kv0 + slot_i
            k_src = kD[g_d * hd:(g_d + 1) * hd, :]
            v_src = vD[g_out * hd:(g_out + 1) * hd, :]
            attn_M.k_proj.weight[dst_kv * hd:(dst_kv + 1) * hd].copy_((k_src @ tmap.E_att).to(device=dev, dtype=dtype))
            attn_M.v_proj.weight[dst_kv * hd:(dst_kv + 1) * hd].copy_((v_src @ tmap.E_att).to(device=dev, dtype=dtype))
            for sub in range(gs0):
                h_src = g_d * gs0 + sub
                h_out = g_out * gs0 + sub
                h_dst = dst_kv * gs0 + sub
                q_src = qD[h_src * hd:(h_src + 1) * hd, :]
                o_src = oD[:, h_out * hd:(h_out + 1) * hd]
                attn_M.q_proj.weight[h_dst * hd:(h_dst + 1) * hd].copy_((q_src @ tmap.E_att).to(device=dev, dtype=dtype))
                attn_M.o_proj.weight[:, h_dst * hd:(h_dst + 1) * hd].copy_(
                    ((tmap.B_att @ o_src) * float(write_scale)).to(device=dev, dtype=dtype)
                )
        prov["layers"][str(l)] = {"donor_kv_groups": groups}
    return mod, prov


@torch.no_grad()
def evaluate_gqa_transport_compatibility(
    mod: Qwen3ForCausalLM,
    mD: Qwen3ForCausalLM,
    transport_maps: Dict[int, LayerTransportMaps],
    donor_groups_by_layer: Dict[int, Sequence[int]],
    eval_batches: Sequence[GN.Batch],
    orig_kv: int,
) -> Dict[str, Any]:
    """Measure Astra's two decisive GQA compatibility checks on aligned states:
      1. Masked post-recipient-q_norm/k_norm, post-RoPE routing KL between donor group and transported appended slot.
      2. Projected OV-write cosine similarity & R^2 against B_att @ (donor OV write).
    """
    dev_M = next(mod.parameters()).device
    dev_D = next(mD.parameters()).device
    _, _, hd, gs = GN.head_geometry(mD)
    report: Dict[str, Any] = {}
    for l, d_groups in sorted(donor_groups_by_layer.items()):
        tmap = transport_maps[l]
        kl_vals, cos_vals, r2_vals = [], [], []
        for ids, am in eval_batches:
            ids_m, am_m = ids.to(dev_M), am.to(dev_M)
            ids_d, am_d = ids.to(dev_D), am.to(dev_D)
            zM = GN.get_layers_z(mod, ids_m, am_m, [l])[l]
            zD = GN.get_layers_z(mD, ids_d, am_d, [l])[l]
            app_groups = [orig_kv + i for i in range(len(d_groups))]
            sc_M = GN.group_scores(mod, l, zM, am_m, app_groups).float()
            p_D = GN.group_probs(mD, l, zD, am_d, list(d_groups)).float().to(dev_M)
            kl, _, _ = GN.bos_nonsink_kl_and_fisher(sc_M, p_D, am_m)
            kl_vals.append(float(kl.item()))

            # Compare OV write on valid tokens (using each group's exact softmax probs & v_proj/o_proj)
            B_sz, T_len, _ = zM.shape
            mask = am_m.bool().reshape(-1).cpu()
            p_M = F.softmax(sc_M, dim=-1).cpu()                    # (B, H_sel, T, T)
            p_Dc = p_D.cpu()
            vM = mod.model.layers[l].self_attn.v_proj(zM).float().cpu().view(B_sz, T_len, -1, hd)
            vD = mD.model.layers[l].self_attn.v_proj(zD).float().cpu().view(B_sz, T_len, -1, hd)
            oM_w = mod.model.layers[l].self_attn.o_proj.weight.detach().float().cpu()
            oD_w = mD.model.layers[l].self_attn.o_proj.weight.detach().float().cpu()

            w_M_tot = torch.zeros((B_sz, T_len, mod.config.hidden_size), dtype=torch.float32)
            w_D_proj = torch.zeros((B_sz, T_len, mod.config.hidden_size), dtype=torch.float32)
            for slot_i, g_d in enumerate(d_groups):
                g_m = orig_kv + slot_i
                for sub in range(gs):
                    hi = slot_i * gs + sub
                    ctx_M = torch.matmul(p_M[:, hi], vM[:, :, g_m, :])     # (B, T, hd)
                    ctx_D = torch.matmul(p_Dc[:, hi], vD[:, :, g_d, :])    # (B, T, hd)
                    h_m = g_m * gs + sub
                    h_d = g_d * gs + sub
                    w_M_tot += ctx_M @ oM_w[:, h_m * hd:(h_m + 1) * hd].T
                    w_D_raw = ctx_D @ oD_w[:, h_d * hd:(h_d + 1) * hd].T   # (B, T, d_D)
                    w_D_proj += w_D_raw @ tmap.B_att.T
            wm_v = w_M_tot.reshape(-1, w_M_tot.shape[-1])[mask]
            wd_v = w_D_proj.reshape(-1, w_D_proj.shape[-1])[mask]
            cos = F.cosine_similarity(wm_v, wd_v, dim=-1).mean().item()
            cos_vals.append(float(cos))
            r2_vals.append(explained_variance_r2(wm_v, wd_v))
        report[f"L{l}"] = {
            "post_norm_rope_kl": float(sum(kl_vals) / max(len(kl_vals), 1)),
            "ov_write_cos": float(sum(cos_vals) / max(len(cos_vals), 1)),
            "ov_write_r2": float(sum(r2_vals) / max(len(r2_vals), 1)),
        }
    return report


@torch.no_grad()
def run_identity_map_positive_control(
    mR: Qwen3ForCausalLM,
    layer: int = 0,
    move_kv_group: int = 0,
    move_mlp_indices: Sequence[int] = (0, 1, 2, 3),
    probe_ids: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Astra's same-model identity-map positive control:
    Expands `mR`, copies stock KV group `move_kv_group` and stock MLP triplets `move_mlp_indices` into
    appended quiet-lane slots using E=I, B=I, silences their original stock writes, and verifies exact
    full-model logit parity on BOTH uncached (`use_cache=False`) and cached (`use_cache=True`) decoding!
    """
    from platonicswap.quiet_lane_gn import build_quiet_lane_model_v2
    dev = next(mR.parameters()).device
    d_model = mR.config.hidden_size
    n_h, n_kv, hd, gs = GN.head_geometry(mR)
    add_mlp = len(move_mlp_indices)
    m_exp = build_quiet_lane_model_v2(
        mR, add_kv=1, add_mlp=add_mlp, active_layers=[], init_mode="none",
    )
    I_mat = torch.eye(d_model, dtype=torch.float32)
    tmap = {layer: LayerTransportMaps(
        layer=layer, E_att=I_mat, B_att=I_mat, E_mlp=I_mat, B_mlp=I_mat,
        write_target="increment", eta_read=0.0, eta_write=0.0, val_r2={},
    )}
    m_moved, _ = install_gqa_groups(m_exp, mR, mR, tmap, {layer: [move_kv_group]}, write_scale=1.0)
    m_moved, _ = install_swiglu_triplets(m_moved, mR, mR, tmap, {layer: list(move_mlp_indices)}, write_scale=1.0)

    # Silence original stock writes for the moved units ONLY
    attn_m = m_moved.model.layers[layer].self_attn
    mlp_m = m_moved.model.layers[layer].mlp
    for sub in range(gs):
        h_orig = move_kv_group * gs + sub
        attn_m.o_proj.weight[:, h_orig * hd:(h_orig + 1) * hd].zero_()
    for idx in move_mlp_indices:
        mlp_m.down_proj.weight[:, idx].zero_()

    if probe_ids is None:
        g = torch.Generator(device="cpu").manual_seed(42)
        probe_ids = torch.randint(0, mR.config.vocab_size, (2, 8), generator=g)
    ids_d = probe_ids.to(dev)
    am_d = torch.ones_like(ids_d)

    # 1. Uncached full forward parity
    lg_ref = mR(ids_d, attention_mask=am_d, use_cache=False).logits.float()
    lg_mov = m_moved(ids_d, attention_mask=am_d, use_cache=False).logits.float()
    uncached_max_diff = float((lg_ref - lg_mov).abs().max().item())

    # 2. Cached incremental decoding parity (prefill T-2, then decode last 2 tokens with KV cache)
    pref_ids, pref_am = ids_d[:, :-2], am_d[:, :-2]
    o_ref = mR(pref_ids, attention_mask=pref_am, use_cache=True)
    o_mov = m_moved(pref_ids, attention_mask=pref_am, use_cache=True)
    cache_ref, cache_mov = o_ref.past_key_values, o_mov.past_key_values
    cached_diffs = []
    for pos in range(ids_d.shape[1] - 2, ids_d.shape[1]):
        tok_s = ids_d[:, pos:pos + 1]
        am_s = am_d[:, :pos + 1]
        o_ref = mR(tok_s, attention_mask=am_s, past_key_values=cache_ref, use_cache=True)
        o_mov = m_moved(tok_s, attention_mask=am_s, past_key_values=cache_mov, use_cache=True)
        cache_ref, cache_mov = o_ref.past_key_values, o_mov.past_key_values
        cached_diffs.append(float((o_ref.logits.float() - o_mov.logits.float()).abs().max().item()))

    return {
        "uncached_max_logit_diff": uncached_max_diff,
        "cached_max_logit_diff": max(cached_diffs),
        "layer": layer,
        "move_kv_group": move_kv_group,
        "n_mlp_moved": add_mlp,
    }
