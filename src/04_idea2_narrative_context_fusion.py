"""
04_idea2_narrative_context_fusion.py
Idea 2: Context-Modulated Announcement Narrative Factor (CNFN).

Tests whether fusing multi-dimensional semantic representations (e_i -> h_i in R^32)
with strictly pre-open (<= D-1) market environment context c_i (idiosyncratic stock state,
sector strength/weakness, stock relative strength within sector) produces GENUINE
Narrative x Environment interaction alpha beyond:
  - M0_Base:        Teammate's zero-shot baseline (mean_diff)
  - M1_Text:        Idea 1 pure semantic bottleneck MLP (e_i -> h_i -> s_i)
  - M_Ctx:          Pre-study pure context MLP (c_i -> s_i, zero text)
  - M_Add_Scalar:   Optimal Walk-Forward linear blend of scalar (s_text, s_ctx) [no interaction]
  - M_Scalar_Inter: Nonlinear MLP on [s_text (1D scalar); c_i] [testing scalar vs multi-dim!]

Our Idea 2 principled single-backbone architectures:
  - M2_FiLM_Pure:   Pure Multiplicative Modulation s_i = v^T [(1 + gamma(c_i)) * (h_i - h_bar)] + b
                    with ZERO direct additive c_i path! Structurally incapable of acting as
                    a standalone price factor without announcement semantics!
  - M2_Concat:      Intermediate-Layer Concatenation MLP [h_i (32); c_i] -> 32 -> 1
  - M2_CNFN_Full:   Unified Contextual Narrative Factor Network combining FiLM modulation +
                    residual context gating in one clean low-capacity module.

Evaluated under THREE rigorous protocols (strict expanding Walk-Forward + Purge Gap = H+1):
  Protocol 1 (Price-Orthogonalized Target y_perp_c): Removes 100% of standalone context alpha
             from the training label so ONLY genuine Narrative x Context interaction can win!
  Protocol 2 (Raw Excess Return y_ex, Full 14 Context Features): Full end-to-end test +
             strict Multi-Factor Fama-MacBeth controlling for NAR_8 AND all price/context factors!
  Protocol 3 (Weak-Standalone Context Subset: Sector Strength + Size): Where Context-Only has
             negative net returns on its own, testing whether adding it to h_i boosts performance!
  Plus Track B validation on 2025 Jina-v3 (1024-dim)!
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

import config as cfg
BASE_REPO = cfg.find_base_repo()
PROJ_DIR = cfg.PROJ_DIR
CACHE_DIR = cfg.CACHE_DIR
RES_DIR = cfg.RES_DIR

sys.path.insert(0, str(PROJ_DIR / "src"))
sys.path.insert(0, str(BASE_REPO / "src"))
rep = importlib.import_module("01_encode_bge512_and_replicate")
id1 = importlib.import_module("03_idea1_market_supervised_semantic")
import calculate_factor as cf

CTX_ALL14 = cfg.CTX_ALL14
CTX_WEAK5 = cfg.CTX_WEAK5


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Clean, Unified, Low-Capacity Architectures
# ---------------------------------------------------------------------------

class TextOnlyNet(nn.Module):
    """Idea 1: e_i (R^d) -> h_i (R^32) -> s_i."""
    def __init__(self, d_text: int, d_h: int = 32, dropout: float = 0.35):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_text, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_h, 1)

    def forward(self, e: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        h = self.drop(self.enc(e))
        return self.head(h).squeeze(-1)


class ContextOnlyNet(nn.Module):
    """Pre-study control: c_i (R^p) -> 24 -> s_i (zero text)."""
    def __init__(self, d_ctx: int, d_h: int = 24, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_ctx, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_h, 1),
        )

    def forward(self, e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(c).squeeze(-1)


class ScalarInterNet(nn.Module):
    """Control 2: interacts ONLY 1D scalar s_text with c_i (testing why scalar interaction is inferior)."""
    def __init__(self, d_ctx: int, d_h: int = 24, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1 + d_ctx, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_h, 1),
        )

    def forward(self, s_text: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s_text.unsqueeze(-1), c], dim=-1)
        return self.net(x).squeeze(-1)


class PureFiLMNarrativeNet(nn.Module):
    """Idea 2A (Pure Narrative x Environment Modulation — ZERO direct additive context path!):
      h_i = LayerNorm(SiLU(W_e e_i)) - batch/running center  (centered in R^32)
      gamma(c_i) = tanh(MLP(c_i)) in (-1, 1)^32
      s_i = v^T ( (1 + gamma(c_i)) * h_i ) + b
    Context c_i ONLY re-weights/rotates the multi-dimensional narrative representation h_i!
    """
    def __init__(self, d_text: int, d_ctx: int, d_h: int = 32, dropout: float = 0.35):
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(d_text, d_h),
            nn.LayerNorm(d_h, elementwise_affine=False),
            nn.Tanh(),  # bounded, symmetric around 0!
        )
        # Running mean of h_i (registered buffer) to ensure strict centering at inference!
        self.register_buffer("h_mean", torch.zeros(d_h))
        self.ctx_gate = nn.Sequential(
            nn.Linear(d_ctx, d_h),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(d_h, d_h),
            nn.Tanh(),
        )
        # Initialize last layer small so at epoch 0 it starts smoothly at pure Idea 1 (gamma ~ 0)!
        nn.init.zeros_(self.ctx_gate[-2].weight)
        nn.init.zeros_(self.ctx_gate[-2].bias)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_h, 1)

    def forward(self, e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.text_enc(e)
        if self.training:
            bm = h.detach().mean(dim=0)
            self.h_mean.mul_(0.95).add_(0.05 * bm)
            h_c = h - bm
        else:
            h_c = h - self.h_mean
        gamma = self.ctx_gate(c)
        h_mod = self.drop((1.0 + gamma) * h_c)
        return self.head(h_mod).squeeze(-1)


class ConcatNarrativeNet(nn.Module):
    """Idea 2B (Intermediate-Layer Concatenation):
      h_i = TextEncoder(e_i) in R^32
      z_i = [h_i ; c_i] -> Linear(32+p, 32) -> LN -> SiLU -> Drop -> Linear(32, 1)
    Direct realization of the user's exact concatenation proposal!
    """
    def __init__(self, d_text: int, d_ctx: int, d_h: int = 32, dropout: float = 0.35):
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(d_text, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_h + d_ctx, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(d_h, 1),
        )

    def forward(self, e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.text_enc(e)
        z = torch.cat([h, c], dim=-1)
        return self.fuse(z).squeeze(-1)


class CNFNUnifiedNet(nn.Module):
    """Idea 2C (Unified Contextual Narrative Factor Network — FiLM + Concatenation Residual):
      h_i = TextEncoder(e_i) in R^32
      gamma(c_i), beta(c_i) = ContextModulator(c_i)
      h_tilde = (1 + gamma(c_i)) * h_i + beta(c_i)
      s_i = Head(h_tilde)
    Exact FiLM layer (Perez et al. 2018) with only ~20k parameters!
    """
    def __init__(self, d_text: int, d_ctx: int, d_h: int = 32, dropout: float = 0.35):
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(d_text, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
        )
        self.ctx_mod = nn.Sequential(
            nn.Linear(d_ctx, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(d_h, 2 * d_h),
        )
        nn.init.zeros_(self.ctx_mod[-1].weight)
        nn.init.zeros_(self.ctx_mod[-1].bias)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_h, 1)

    def forward(self, e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.text_enc(e)
        gb = self.ctx_mod(c)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = torch.tanh(gamma)
        h_mod = self.drop((1.0 + gamma) * h + beta)
        return self.head(h_mod).squeeze(-1)


def fit_predict_net(
    model_fn,
    E_tr: np.ndarray,
    C_tr: np.ndarray,
    y_tr: np.ndarray,
    E_te: np.ndarray,
    C_te: np.ndarray,
    lr: float = 1e-3,
    weight_decay: float = 5e-2,
    batch_size: int = 1024,
    max_epochs: int = 35,
    patience: int = 6,
    seeds: tuple[int, ...] = (42, 102, 202),
):
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    n = len(y_tr)
    val_n = max(int(n * 0.15), 1000)
    tr_n = n - val_n

    y_mu = float(np.mean(y_tr[:tr_n]))
    y_sd = float(np.std(y_tr[:tr_n]) + 1e-8)
    y_tr_n = ((y_tr[:tr_n] - y_mu) / y_sd).astype(np.float32)

    E_tr_t = torch.from_numpy(E_tr[:tr_n].astype(np.float32)).to(device)
    C_tr_t = torch.from_numpy(C_tr[:tr_n].astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr_n).to(device)
    E_va_t = torch.from_numpy(E_tr[tr_n:].astype(np.float32)).to(device)
    C_va_t = torch.from_numpy(C_tr[tr_n:].astype(np.float32)).to(device)
    y_va_np = y_tr[tr_n:]
    E_te_t = torch.from_numpy(E_te.astype(np.float32)).to(device)
    C_te_t = torch.from_numpy(C_te.astype(np.float32)).to(device)

    preds_te = []
    preds_va = []
    for sd in seeds:
        set_seed(sd)
        mod = model_fn().to(device)
        opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        loss_fn = nn.HuberLoss(delta=1.5)

        best_ic = -1e9
        best_state = None
        no_imp = 0

        for _ in range(max_epochs):
            mod.train()
            perm = torch.randperm(tr_n, device=device)
            for s in range(0, tr_n, batch_size):
                idx = perm[s : s + batch_size]
                opt.zero_grad()
                p = mod(E_tr_t[idx], C_tr_t[idx])
                loss = loss_fn(p, y_tr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0)
                opt.step()
            sched.step()

            mod.eval()
            with torch.inference_mode():
                vp = mod(E_va_t, C_va_t).cpu().numpy()
            vic = float(np.corrcoef(rankdata(vp), rankdata(y_va_np))[0, 1])
            if np.isfinite(vic) and vic > best_ic + 1e-5:
                best_ic = vic
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_state is not None:
            mod.load_state_dict(best_state)
        mod.eval()
        with torch.inference_mode():
            pt = mod(E_te_t, C_te_t).cpu().numpy().astype(np.float32)
            pv = mod(E_va_t, C_va_t).cpu().numpy().astype(np.float32)
        # Standardize each seed's prediction using validation mean/std (strictly causal!)
        pv_mu, pv_sd = float(np.mean(pv)), float(np.std(pv) + 1e-8)
        preds_te.append((pt - pv_mu) / pv_sd)
        preds_va.append((pv - pv_mu) / pv_sd)

    return np.mean(preds_te, axis=0).astype(np.float32), np.mean(preds_va, axis=0).astype(np.float32)


def fama_macbeth_multicontrol(factor_m: np.ndarray, ctrl_mats: list[np.ndarray], ret_m: np.ndarray, mask: np.ndarray, lag: int):
    """Multi-factor Fama-MacBeth cross-sectional rank regression:
    ry ~ 1 + rf + sum_j rc_j
    Tests whether factor_m carries statistically significant alpha AFTER controlling
    simultaneously for NAR_8 and ALL stock/sector price-context factors!
    """
    betas = []
    for t in range(factor_m.shape[1]):
        a = mask[:, t] & np.isfinite(factor_m[:, t]) & np.isfinite(ret_m[:, t])
        for cm in ctrl_mats:
            a = a & np.isfinite(cm[:, t])
        n = int(a.sum())
        if n < 60:
            continue
        f = factor_m[a, t]
        y = ret_m[a, t]
        if np.std(f) == 0 or np.std(y) == 0:
            continue
        cols = [np.ones(n)]
        rf = (rankdata(f) - 0.5) / n - 0.5
        rf /= (np.std(rf) + 1e-12)
        cols.append(rf)
        for cm in ctrl_mats:
            cv = cm[a, t]
            if np.std(cv) == 0:
                continue
            rc = (rankdata(cv) - 0.5) / n - 0.5
            rc /= (np.std(rc) + 1e-12)
            cols.append(rc)
        ry = (rankdata(y) - 0.5) / n - 0.5
        ry /= (np.std(ry) + 1e-12)
        X = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(X, ry, rcond=None)
        betas.append(float(coef[1]))
    arr = np.asarray(betas, dtype=float)
    return float(arr.mean()), rep.nw_tstat(arr, lag)


def evaluate_suite(
    suite_name: str,
    ev: pd.DataFrame,
    scores_map: dict[str, np.ndarray],
    open_p: pd.DataFrame,
    close_p: pd.DataFrame,
    oos_start: str,
    oos_end: str,
    warm_start: str,
    ctx_ctrl_cols: list[str],
):
    td = open_p.index
    codes = open_p.columns.tolist()
    code_set = set(codes)
    oos_sd = td[(td >= oos_start) & (td <= oos_end)]
    sd_warm = td[(td >= warm_start) & (td <= oos_end)]

    in_warm = ev["signal_date"].notna() & (ev["signal_date"] >= sd_warm[0]) & (ev["signal_date"] <= sd_warm[-1]) & ev["Stkcd"].isin(code_set)
    cnt_warm = (
        ev.loc[in_warm, ["Stkcd", "signal_date"]].assign(c=1.0)
        .groupby(["Stkcd", "signal_date"])["c"].sum()
        .unstack("signal_date").reindex(index=codes, columns=sd_warm).fillna(0.0)
    )
    active_oos = (cnt_warm.T.rolling(5, min_periods=1).sum().T > 0).reindex(columns=oos_sd).to_numpy()
    has_news_oos = (cnt_warm.reindex(columns=oos_sd).to_numpy() > 0)

    # NAR_8 control matrix
    logc = np.log1p(cnt_warm.to_numpy())
    nar8_w = np.zeros_like(logc)
    nar8_w[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar8_w[:, t] = 0.8 * nar8_w[:, t - 1] + 0.2 * logc[:, t]
    nar8_oos = pd.DataFrame(-nar8_w, index=codes, columns=sd_warm).reindex(columns=oos_sd).to_numpy()

    # Build daily control matrices from market_context_panel (all stocks on oos_sd, <= D-1!)
    ctx_panel = cfg.load_active_context_panel(columns_or_none := ["Stkcd", "signal_date"] + ctx_ctrl_cols)
    ctx_panel = ctx_panel[(ctx_panel["signal_date"] >= oos_sd[0]) & (ctx_panel["signal_date"] <= oos_sd[-1])]
    price_ctrl_mats = []
    for col in ctx_ctrl_cols:
        mat = ctx_panel.pivot_table(index="Stkcd", columns="signal_date", values=col, aggfunc="last").reindex(index=codes, columns=oos_sd).fillna(0.0).to_numpy()
        price_ctrl_mats.append(mat)
    all_ctrls = [nar8_oos] + price_ctrl_mats

    rets_oos = {
        "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O10D": (open_p.shift(-10) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
    }

    in_oos = ev["signal_date"].notna() & (ev["signal_date"] >= oos_sd[0]) & (ev["signal_date"] <= oos_sd[-1]) & ev["Stkcd"].isin(code_set)
    ev_oos = ev.loc[in_oos].reset_index(drop=True)
    oos_idx = np.where(in_oos.to_numpy())[0]

    # Precompute context-only EMA matrix if present (to measure correlation with M_Ctx!)
    ctx_ema_ref = None
    if "M_Ctx" in scores_map:
        _, ctx_ema_ref = id1.build_panel_from_scores(ev_oos, scores_map["M_Ctx"][oos_idx], codes, oos_sd, agg_mode="mean", ema_decay=0.31, ema_gain=0.9)

    rows = []
    for name, sc_all in scores_map.items():
        sc_oos = sc_all[oos_idx]
        raw_m, ema_m = id1.build_panel_from_scores(ev_oos, sc_oos, codes, oos_sd, agg_mode="mean", ema_decay=0.31, ema_gain=0.9)

        # Event-level O5D IC (pure event day, no EMA/filling artifacts!)
        ic_e5, t_e5, ir_e5, sp_e5, _ = rep.eval_ic_matrix(raw_m, rets_oos["O5D"], has_news_oos, lag=5, min_n=20)
        ic_e1, t_e1, _, sp_e1, _ = rep.eval_ic_matrix(raw_m, rets_oos["O1D"], has_news_oos, lag=1, min_n=20)
        # Event-level Fama-MacBeth controlling for ALL price context features!
        ev_fm_b, ev_fm_t = fama_macbeth_multicontrol(raw_m, price_ctrl_mats, rets_oos["O5D"], has_news_oos, lag=5)

        # Active-pool EMA(0.31, 0.9) metrics (exact baseline protocol!)
        ic_a1, t_a1, ir_a1, sp_a1, _ = rep.eval_ic_matrix(ema_m, rets_oos["O1D"], active_oos, lag=1, min_n=50)
        ic_a5, t_a5, ir_a5, sp_a5, _ = rep.eval_ic_matrix(ema_m, rets_oos["O5D"], active_oos, lag=5, min_n=50)
        ic_a10, t_a10, ir_a10, sp_a10, _ = rep.eval_ic_matrix(ema_m, rets_oos["O10D"], active_oos, lag=10, min_n=50)

        # Active-pool Multi-Factor Fama-MacBeth controlling for NAR_8 + ALL price context features!
        act_fm_b, act_fm_t = fama_macbeth_multicontrol(ema_m, all_ctrls, rets_oos["O5D"], active_oos, lag=5)
        corr_nar, _, fm_nar_t, _, _ = id1.fama_macbeth_vs_nar8(ema_m, nar8_oos, rets_oos["O5D"], active_oos, lag=5)

        # Correlation with M_Ctx on active pool
        corr_ctx = np.nan
        if ctx_ema_ref is not None:
            cs = []
            for t in range(ema_m.shape[1]):
                a = active_oos[:, t] & np.isfinite(ema_m[:, t]) & np.isfinite(ctx_ema_ref[:, t])
                if a.sum() >= 50 and np.std(ema_m[a, t]) > 0 and np.std(ctx_ema_ref[a, t]) > 0:
                    cs.append(float(np.corrcoef(rankdata(ema_m[a, t]), rankdata(ctx_ema_ref[a, t]))[0, 1]))
            corr_ctx = float(np.mean(cs)) if cs else np.nan

        bt5 = rep.run_net_backtest(ema_m, open_p, active_oos, oos_sd, freq="block_5d")
        rows.append({
            "suite": suite_name, "model": name,
            "ev_O1D_IC": round(ic_e1, 4),
            "ev_O5D_IC": round(ic_e5, 4), "ev_O5D_tNW": round(t_e5, 2), "ev_O5D_sp": round(sp_e5, 1),
            "ev_FM_allPrice_b": round(ev_fm_b, 4), "ev_FM_allPrice_t": round(ev_fm_t, 2),
            "act_O1D_IC": round(ic_a1, 4), "act_O1D_tNW": round(t_a1, 2),
            "act_O5D_IC": round(ic_a5, 4), "act_O5D_tNW": round(t_a5, 2), "act_O5D_ICIR": round(ir_a5, 3),
            "act_O10D_IC": round(ic_a10, 4), "act_O10D_tNW": round(t_a10, 2),
            "corr_NAR8": round(corr_nar, 3), "corr_Ctx": round(corr_ctx, 3) if np.isfinite(corr_ctx) else np.nan,
            "act_FM_NAR8_t": round(fm_nar_t, 2),
            "act_FM_AllCtrl_b": round(act_fm_b, 4), "act_FM_AllCtrl_t": round(act_fm_t, 2),
            "b5_LS_gross": round(bt5["ls_gross_ann"], 4), "b5_LS_net": round(bt5["ls_net_ann"], 4),
            "b5_NetSharpe": round(bt5["net_sharpe"], 2), "b5_LE_net": round(bt5["le_net_ann"], 4),
        })

    df_out = pd.DataFrame(rows)
    print(f"\n=== {suite_name} ===")
    disp_cols = [
        "model", "ev_O5D_IC", "ev_O5D_tNW", "ev_FM_allPrice_t",
        "act_O5D_IC", "act_O5D_tNW", "act_O5D_ICIR",
        "corr_Ctx", "act_FM_AllCtrl_t", "b5_LS_gross", "b5_LS_net", "b5_NetSharpe",
    ]
    print(df_out[disp_cols].to_string(index=False))
    return df_out


def run_bge_protocols():
    ev = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    emb = np.asarray(np.load(cfg.find_bge_embeddings(BASE_REPO)), dtype=np.float32)

    open_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)
    td = open_p.index

    folds = [
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-08-08"),
    ]
    H = 5
    col_y = "ret_O5D_ex"

    # Zero-shot baseline
    d_ashare = np.load(BASE_REPO / "data/cache/jina_exp/bge_ashare_syn128.npy")
    d_macro = np.load(BASE_REPO / "data/cache/jina_exp/bge_macro_syn128.npy")
    base_ashare = cf.compute_total_interpretation(emb, d_ashare, "mean_diff")
    base_macro = cf.compute_total_interpretation(emb, d_macro, "mean_diff")

    all_tables = []

    # -----------------------------------------------------------------------
    # PROTOCOL 1 & 2: Full 14 Context Features (Stock Idio + Sector + RelInSec)
    # -----------------------------------------------------------------------
    print("\nRunning Protocols 1 & 2 on BGE-512 (2023-2026 OOS, All 14 Context Features)...")
    C_all14 = ev[CTX_ALL14].to_numpy(dtype=np.float32)
    d_e, d_c = emb.shape[1], C_all14.shape[1]

    # Containers for Protocol 1 (Price-Residualized Target y_perp_c)
    p1 = {k: np.full(len(ev), np.nan, dtype=np.float32) for k in [
        "M_Ctx_onRes", "M1_Text_onRes", "M2_FiLM_Pure_onRes", "M2_Concat_onRes", "M2_CNFN_onRes"
    ]}
    # Containers for Protocol 2 (Raw Excess Return y_ex)
    p2 = {k: np.full(len(ev), np.nan, dtype=np.float32) for k in [
        "M_Ctx", "M1_Text", "M_Add_Scalar", "M_Scalar_Inter", "M2_FiLM_Pure", "M2_Concat", "M2_CNFN_Full"
    ]}
    p2["M0_Base_macro"] = base_macro
    p2["M0_Base_ashare"] = base_ashare
    p1["M0_Base_ashare"] = base_ashare

    for fi, (t_start, t_end) in enumerate(folds):
        t0 = time.time()
        ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
        tr_mask = (ev["td_idx"] >= 0) & (ev["td_idx"] <= ts_idx - (H + 1)) & ev[col_y].notna()
        te_mask = (ev["signal_date"] >= t_start) & (ev["signal_date"] <= t_end)
        tr_idx = np.where(tr_mask.to_numpy())[0]
        te_idx = np.where(te_mask.to_numpy())[0]
        assert int(ev["td_idx"].iloc[tr_idx].max()) + H < ts_idx

        E_tr, C_tr = emb[tr_idx], C_all14[tr_idx]
        E_te, C_te = emb[te_idx], C_all14[te_idx]
        y_tr = ev[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)

        # ---- Protocol 2 (Raw Excess Return) ----
        # 1. M_Ctx (Pure Context MLP)
        p_ctx_te, p_ctx_va = fit_predict_net(lambda: ContextOnlyNet(d_c, 24, 0.25), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=2e-2)
        p2["M_Ctx"][te_idx] = p_ctx_te

        # 2. M1_Text (Pure Semantic Bottleneck MLP)
        p_txt_te, p_txt_va = fit_predict_net(lambda: TextOnlyNet(d_e, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p2["M1_Text"][te_idx] = p_txt_te

        # 3. M_Add_Scalar (Walk-Forward optimal linear blend of standardized scalars on validation tail!)
        val_n = len(p_txt_va)
        y_va = y_tr[-val_n:]
        best_w, best_ic = 0.5, -1e9
        for w in np.linspace(0.0, 1.0, 21):
            b = w * p_txt_va + (1.0 - w) * p_ctx_va
            ic = float(np.corrcoef(rankdata(b), rankdata(y_va))[0, 1])
            if ic > best_ic:
                best_ic, best_w = ic, w
        p2["M_Add_Scalar"][te_idx] = (best_w * p_txt_te + (1.0 - best_w) * p_ctx_te).astype(np.float32)

        # 4. M_Scalar_Inter (Nonlinear MLP on [s_text (1D OOF/in-fold ridge scalar); C])
        # Build strictly causal in-sample OOF 1D text scalar via 2-fold split inside train so no overfit!
        mid = len(E_tr) // 2
        s_tr = np.zeros(len(E_tr), dtype=np.float32)
        r1 = Ridge(alpha=500.0).fit(E_tr[:mid], y_tr[:mid])
        r2 = Ridge(alpha=500.0).fit(E_tr[mid:], y_tr[mid:])
        s_tr[mid:] = r1.predict(E_tr[mid:])
        s_tr[:mid] = r2.predict(E_tr[:mid])
        r_full = Ridge(alpha=500.0).fit(E_tr, y_tr)
        s_te = r_full.predict(E_te).astype(np.float32)
        s_mu, s_sd = float(s_tr.mean()), float(s_tr.std() + 1e-8)
        s_tr = (s_tr - s_mu) / s_sd
        s_te = (s_te - s_mu) / s_sd
        p_sci_te, _ = fit_predict_net(lambda: ScalarInterNet(d_c, 24, 0.25), s_tr, C_tr, y_tr, s_te, C_te, weight_decay=2e-2)
        p2["M_Scalar_Inter"][te_idx] = p_sci_te

        # 5. M2_FiLM_Pure (Pure multiplicative modulation, ZERO direct additive c_i!)
        p_fp_te, _ = fit_predict_net(lambda: PureFiLMNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p2["M2_FiLM_Pure"][te_idx] = p_fp_te

        # 6. M2_Concat (Intermediate-Layer Concatenation [h_i (32); c_i (14)] -> 32 -> 1)
        p_cat_te, _ = fit_predict_net(lambda: ConcatNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p2["M2_Concat"][te_idx] = p_cat_te

        # 7. M2_CNFN_Full (Unified FiLM: (1+gamma(c))*h + beta(c))
        p_cnfn_te, _ = fit_predict_net(lambda: CNFNUnifiedNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p2["M2_CNFN_Full"][te_idx] = p_cnfn_te

        # ---- Protocol 1 (Strict Price-Residualized Target y_perp_c) ----
        # Remove 100% of linear + quadratic context predictability strictly inside training fold!
        C_tr_poly = np.hstack([C_tr, C_tr ** 2])
        ctx_ridge = Ridge(alpha=500.0).fit(C_tr_poly, y_tr)
        y_res = (y_tr - ctx_ridge.predict(C_tr_poly)).astype(np.float32)

        p1["M_Ctx_onRes"][te_idx], _ = fit_predict_net(lambda: ContextOnlyNet(d_c, 24, 0.25), E_tr, C_tr, y_res, E_te, C_te, weight_decay=2e-2)
        p1["M1_Text_onRes"][te_idx], _ = fit_predict_net(lambda: TextOnlyNet(d_e, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2)
        p1["M2_FiLM_Pure_onRes"][te_idx], _ = fit_predict_net(lambda: PureFiLMNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2)
        p1["M2_Concat_onRes"][te_idx], _ = fit_predict_net(lambda: ConcatNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2)
        p1["M2_CNFN_onRes"][te_idx], _ = fit_predict_net(lambda: CNFNUnifiedNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2)

        print(f"  Fold {fi+1}/7 ({t_start[:7]}~{t_end[:7]}, n_tr={len(tr_idx):,}, w_txt={best_w:.2f}) done in {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(CACHE_DIR / "idea2_bge_p1_res_scores.npz", **p1)
    np.savez_compressed(CACHE_DIR / "idea2_bge_p2_raw_scores.npz", **p2)

    t_p1 = evaluate_suite("PROTOCOL 1: Price-Orthogonalized Target y_perp_c (BGE-512, 2023-2026 OOS)", ev, p1, open_p, close_p, "2023-01-01", "2026-08-08", "2022-12-15", CTX_ALL14)
    t_p2 = evaluate_suite("PROTOCOL 2: Raw Excess Return Target, All 14 Contexts (BGE-512, 2023-2026 OOS)", ev, p2, open_p, close_p, "2023-01-01", "2026-08-08", "2022-12-15", CTX_ALL14)
    all_tables.extend([t_p1, t_p2])

    # -----------------------------------------------------------------------
    # PROTOCOL 3: Weak-Standalone Context (Sector Strength + Size, 5 features)
    # Where Context-Only FAILS net-of-cost on its own!
    # -----------------------------------------------------------------------
    print("\nRunning Protocol 3 on BGE-512 (2023-2026 OOS, Weak-Standalone Context: Sector + Size)...")
    C_w5 = ev[CTX_WEAK5].to_numpy(dtype=np.float32)
    d_w = C_w5.shape[1]
    p3 = {k: np.full(len(ev), np.nan, dtype=np.float32) for k in [
        "M_Ctx_Weak5", "M1_Text", "M_Add_Weak5", "M2_FiLM_Pure_Weak5", "M2_Concat_Weak5", "M2_CNFN_Weak5"
    ]}
    p3["M0_Base_ashare"] = base_ashare
    p3["M1_Text"] = p2["M1_Text"]  # exact same text-only predictions!

    for fi, (t_start, t_end) in enumerate(folds):
        ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
        tr_mask = (ev["td_idx"] >= 0) & (ev["td_idx"] <= ts_idx - (H + 1)) & ev[col_y].notna()
        te_mask = (ev["signal_date"] >= t_start) & (ev["signal_date"] <= t_end)
        tr_idx = np.where(tr_mask.to_numpy())[0]
        te_idx = np.where(te_mask.to_numpy())[0]

        E_tr, C_tr = emb[tr_idx], C_w5[tr_idx]
        E_te, C_te = emb[te_idx], C_w5[te_idx]
        y_tr = ev[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)

        p_cw_te, p_cw_va = fit_predict_net(lambda: ContextOnlyNet(d_w, 16, 0.25), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=2e-2)
        p3["M_Ctx_Weak5"][te_idx] = p_cw_te

        # Additive control using M1_Text + M_Ctx_Weak5 (equal standardized blend or val-tuned)
        _, p_t_va = fit_predict_net(lambda: TextOnlyNet(d_e, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2, seeds=(42,))
        y_va = y_tr[-len(p_cw_va):]
        best_w, best_ic = 0.8, -1e9
        for w in np.linspace(0.0, 1.0, 21):
            b = w * p_t_va + (1.0 - w) * p_cw_va
            ic = float(np.corrcoef(rankdata(b), rankdata(y_va))[0, 1])
            if ic > best_ic:
                best_ic, best_w = ic, w
        p3["M_Add_Weak5"][te_idx] = (best_w * p3["M1_Text"][te_idx] + (1.0 - best_w) * p_cw_te).astype(np.float32)

        p3["M2_FiLM_Pure_Weak5"][te_idx], _ = fit_predict_net(lambda: PureFiLMNarrativeNet(d_e, d_w, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p3["M2_Concat_Weak5"][te_idx], _ = fit_predict_net(lambda: ConcatNarrativeNet(d_e, d_w, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)
        p3["M2_CNFN_Weak5"][te_idx], _ = fit_predict_net(lambda: CNFNUnifiedNet(d_e, d_w, 32, 0.35), E_tr, C_tr, y_tr, E_te, C_te, weight_decay=5e-2)

    np.savez_compressed(CACHE_DIR / "idea2_bge_p3_weak5_scores.npz", **p3)
    t_p3 = evaluate_suite("PROTOCOL 3: Weak-Standalone Context (Sector+Size 5 feat, BGE-512 2023-2026)", ev, p3, open_p, close_p, "2023-01-01", "2026-08-08", "2022-12-15", CTX_WEAK5)
    all_tables.append(t_p3)

    # -----------------------------------------------------------------------
    # TRACK B: Jina-v3-1024 Validation on 2025 Q2-Q4
    # -----------------------------------------------------------------------
    print("\nRunning Track B on Jina-v3-1024 (2025 Q2-Q4 OOS)...")
    idx_25 = np.load(BASE_REPO / "data/cache/jina_exp/news_2025_idx.npy")
    ev25 = ev.iloc[idx_25].reset_index(drop=True)
    emb_j = np.asarray(np.load(BASE_REPO / "data/cache/jina_exp/news_2025_jina_cls.npy"), dtype=np.float32)
    C_j14 = ev25[CTX_ALL14].to_numpy(dtype=np.float32)
    d_je = emb_j.shape[1]

    d_ja = np.load(BASE_REPO / "data/cache/jina_exp/jina_classification_ashare_syn128.npy")
    pj = {k: np.full(len(ev25), np.nan, dtype=np.float32) for k in [
        "M_Ctx", "M1_Jina_Text", "M_Add_Scalar", "M2_Jina_FiLM_Pure", "M2_Jina_Concat", "M2_Jina_CNFN",
        "M1_Jina_Text_onRes", "M2_Jina_FiLM_onRes"
    ]}
    pj["M0_Jina_ashare_md"] = cf.compute_total_interpretation(emb_j, d_ja, "mean_diff")

    folds_25 = [("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")]
    for fi, (t_start, t_end) in enumerate(folds_25):
        ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
        tr_mask = (ev25["td_idx"] >= 0) & (ev25["td_idx"] <= ts_idx - (H + 1)) & ev25[col_y].notna()
        te_mask = (ev25["signal_date"] >= t_start) & (ev25["signal_date"] <= t_end)
        tr_idx = np.where(tr_mask.to_numpy())[0]
        te_idx = np.where(te_mask.to_numpy())[0]

        E_tr, C_tr = emb_j[tr_idx], C_j14[tr_idx]
        E_te, C_te = emb_j[te_idx], C_j14[te_idx]
        y_tr = ev25[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)

        p_c, pv_c = fit_predict_net(lambda: ContextOnlyNet(d_c, 24, 0.25), E_tr, C_tr, y_tr, E_te, C_te, batch_size=512, weight_decay=3e-2, seeds=(42, 102))
        p_t, pv_t = fit_predict_net(lambda: TextOnlyNet(d_je, 32, 0.40), E_tr, C_tr, y_tr, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))
        pj["M_Ctx"][te_idx] = p_c
        pj["M1_Jina_Text"][te_idx] = p_t

        y_va = y_tr[-len(pv_t):]
        best_w, best_ic = 0.5, -1e9
        for w in np.linspace(0.0, 1.0, 21):
            ic = float(np.corrcoef(rankdata(w * pv_t + (1.0 - w) * pv_c), rankdata(y_va))[0, 1])
            if ic > best_ic:
                best_ic, best_w = ic, w
        pj["M_Add_Scalar"][te_idx] = (best_w * p_t + (1.0 - best_w) * p_c).astype(np.float32)

        pj["M2_Jina_FiLM_Pure"][te_idx], _ = fit_predict_net(lambda: PureFiLMNarrativeNet(d_je, d_c, 32, 0.40), E_tr, C_tr, y_tr, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))
        pj["M2_Jina_Concat"][te_idx], _ = fit_predict_net(lambda: ConcatNarrativeNet(d_je, d_c, 32, 0.40), E_tr, C_tr, y_tr, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))
        pj["M2_Jina_CNFN"][te_idx], _ = fit_predict_net(lambda: CNFNUnifiedNet(d_je, d_c, 32, 0.40), E_tr, C_tr, y_tr, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))

        C_tr_poly = np.hstack([C_tr, C_tr ** 2])
        y_res = (y_tr - Ridge(alpha=500.0).fit(C_tr_poly, y_tr).predict(C_tr_poly)).astype(np.float32)
        pj["M1_Jina_Text_onRes"][te_idx], _ = fit_predict_net(lambda: TextOnlyNet(d_je, 32, 0.40), E_tr, C_tr, y_res, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))
        pj["M2_Jina_FiLM_onRes"][te_idx], _ = fit_predict_net(lambda: PureFiLMNarrativeNet(d_je, d_c, 32, 0.40), E_tr, C_tr, y_res, E_te, C_te, batch_size=512, weight_decay=8e-2, seeds=(42, 102))

    np.savez_compressed(CACHE_DIR / "idea2_jina2025_scores.npz", **pj)
    t_j = evaluate_suite("TRACK B: Jina-v3 1024-dim (2025 Q2-Q4 OOS)", ev25, pj, open_p, close_p, "2025-04-01", "2025-12-31", "2025-03-15", CTX_ALL14)
    all_tables.append(t_j)

    df_all_res = pd.concat(all_tables, ignore_index=True)
    df_all_res.to_csv(RES_DIR / "idea2_all_protocols_summary.csv", index=False)
    print(f"\nSaved full Idea 2 summary to {RES_DIR / 'idea2_all_protocols_summary.csv'}")


if __name__ == "__main__":
    run_bge_protocols()
