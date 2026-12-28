"""
03_idea1_market_supervised_semantic.py
Idea 1: Replace the fixed zero-shot semantic projection (mean_diff / synthetic LR)
with a compact, market-supervised learnable mapping f_theta(e_i): R^d -> R
trained strictly Walk-Forward (expanding window + Purge Gap = H + 1 trading days)
on realized post-open market-excess returns.

Models compared (single clean backbone, zero multi-branch hacking):
  - M0_Base: Teammate's zero-shot baselines (mean_diff on macro_syn128 & ashare_syn128, LR_C1)
  - M1_Ridge: Market-Supervised Linear Projection w_mkt^T e_i + b (exact linear twin of mean_diff!)
  - M1_MLP:   Compact Semantic Bottleneck Network (d -> 32 -> 1, LayerNorm + SiLU + Dropout)
              which also produces the market-aligned semantic bottleneck h_i in R^32 for Idea 2!

Evaluated on:
  Track A (Primary): Full 2023-2026 OOS (3.6 years, 7 expanding semi-annual folds) on BGE-512
  Track B (Validation): 2025 Q2-Q4 OOS (3 expanding quarterly folds) on Jina-v3-1024
Including:
  - Event-day & Active-pool RankIC, NW t-stat, ICIR, Q5-Q1 spread (O1D / O5D / O10D)
  - Strict Bivariate Fama-MacBeth controlling for NAR_8 (replicating teammate's Table 5!)
  - Cosine angle between w_syn (zero-shot) and w_mkt (market-supervised)
  - Exact Net-Cost Backtest (daily & block_5d) under Screenshots 1-2 fee schedule
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge

import config as cfg
BASE_REPO = cfg.find_base_repo()
PROJ_DIR = cfg.PROJ_DIR
CACHE_DIR = cfg.CACHE_DIR
RES_DIR = cfg.RES_DIR

sys.path.insert(0, str(PROJ_DIR / "src"))
sys.path.insert(0, str(BASE_REPO / "src"))
rep = importlib.import_module("01_encode_bge512_and_replicate")
import calculate_factor as cf


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


class SemanticBottleneckMLP(nn.Module):
    """Compact 1-hidden-layer semantic bottleneck: e_i (R^d) -> h_i (R^k) -> s_i (R)."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.35):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.proj(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.encode(x))
        return self.head(h).squeeze(-1)


def train_bottleneck_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    hidden_dim: int = 32,
    dropout: float = 0.35,
    weight_decay: float = 5e-2,
    lr: float = 1e-3,
    batch_size: int = 1024,
    max_epochs: int = 40,
    patience: int = 6,
    seed: int = 42,
):
    """Train SemanticBottleneckMLP with strict chronological validation tail (last 15% of train)."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    n = len(X_tr)
    val_n = max(int(n * 0.15), 1000)
    tr_n = n - val_n

    # Standardize target on training split only (zero leakage)
    y_mu = float(np.mean(y_tr[:tr_n]))
    y_sd = float(np.std(y_tr[:tr_n]) + 1e-8)
    y_tr_n = ((y_tr[:tr_n] - y_mu) / y_sd).astype(np.float32)
    y_va_n = ((y_tr[tr_n:] - y_mu) / y_sd).astype(np.float32)

    X_tr_t = torch.from_numpy(X_tr[:tr_n].astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr_n).to(device)
    X_va_t = torch.from_numpy(X_tr[tr_n:].astype(np.float32)).to(device)
    y_va_np = y_tr[tr_n:]

    model = SemanticBottleneckMLP(X_tr.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.HuberLoss(delta=1.5)

    best_val = -1e9
    best_state = None
    no_imp = 0

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(tr_n, device=device)
        for s in range(0, tr_n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            pred = model(X_tr_t[idx])
            loss = loss_fn(pred, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            va_pred = model(X_va_t).cpu().numpy()
        # Early stopping by validation Spearman IC (monotonic, scale-free!)
        va_ic = float(np.corrcoef(rankdata(va_pred), rankdata(y_va_np))[0, 1])
        if va_ic > best_val + 1e-5:
            best_val = va_ic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Predict test + extract intermediate bottleneck h_i (R^k)
    X_te_t = torch.from_numpy(X_te.astype(np.float32)).to(device)
    with torch.inference_mode():
        te_h = model.encode(X_te_t).cpu().numpy().astype(np.float32)
        te_pred = model.head(torch.from_numpy(te_h).to(device)).squeeze(-1).cpu().numpy().astype(np.float32)
    return te_pred, te_h, best_val


def fama_macbeth_vs_nar8(factor_m: np.ndarray, nar8_m: np.ndarray, ret_m: np.ndarray, mask: np.ndarray, lag: int):
    """Exact replication of teammate's Table 5 bivariate Fama-MacBeth cross-sectional rank regression."""
    b_f, b_n, corrs = [], [], []
    for t in range(factor_m.shape[1]):
        a = mask[:, t] & np.isfinite(factor_m[:, t]) & np.isfinite(nar8_m[:, t]) & np.isfinite(ret_m[:, t])
        if a.sum() < 50:
            continue
        f = factor_m[a, t]
        n = nar8_m[a, t]
        y = ret_m[a, t]
        if np.std(f) == 0 or np.std(n) == 0 or np.std(y) == 0:
            continue
        rf = (rankdata(f) - 0.5) / len(f) - 0.5
        rn = (rankdata(n) - 0.5) / len(n) - 0.5
        ry = (rankdata(y) - 0.5) / len(y) - 0.5
        rf /= (np.std(rf) + 1e-12)
        rn /= (np.std(rn) + 1e-12)
        ry /= (np.std(ry) + 1e-12)
        corrs.append(float(np.corrcoef(rf, rn)[0, 1]))
        X = np.column_stack([np.ones(len(rf)), rf, rn])
        coef, *_ = np.linalg.lstsq(X, ry, rcond=None)
        b_f.append(float(coef[1]))
        b_n.append(float(coef[2]))
    bf = np.asarray(b_f)
    bn = np.asarray(b_n)
    return (
        float(np.mean(corrs)),
        float(bf.mean()),
        rep.nw_tstat(bf, lag),
        float(bn.mean()),
        rep.nw_tstat(bn, lag),
    )


def build_panel_from_scores(ev_sub: pd.DataFrame, scores: np.ndarray, codes: list[str], sd: pd.DatetimeIndex, agg_mode: str = "sum", ema_decay: float = 0.31, ema_gain: float = 0.9, demean_event: bool = False):
    sc = np.asarray(scores, dtype=np.float64).copy()
    if demean_event:
        # Cross-sectionally demean per day? No, expanding / global zero-center per day (or simple daily center if >=10 news, else expanding mean)
        # To keep strictly causal & simple: subtract expanding historical mean up to signal_date - 1 (computed per fold) OR cross-sectional daily zscore.
        # Better: daily cross-sectional centering only uses today's news already published before Open[D] (zero lookahead!).
        tmp_s = pd.Series(sc)
        mu_d = tmp_s.groupby(ev_sub["signal_date"].values).transform("mean")
        sc = (tmp_s - mu_d).to_numpy()

    tmp = pd.DataFrame({
        "Stkcd": ev_sub["Stkcd"].values,
        "signal_date": ev_sub["signal_date"].values,
        "v": sc,
    })
    if agg_mode == "sum":
        raw_m = tmp.groupby(["Stkcd", "signal_date"])["v"].sum().unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
    elif agg_mode == "mean":
        raw_m = tmp.groupby(["Stkcd", "signal_date"])["v"].mean().unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
    else:
        raise ValueError(agg_mode)

    ema_m = np.zeros_like(raw_m)
    ema_m[:, 0] = ema_gain * raw_m[:, 0]
    for t in range(1, raw_m.shape[1]):
        ema_m[:, t] = ema_decay * ema_m[:, t - 1] + ema_gain * raw_m[:, t]
    return raw_m, ema_m


def run_track_bge():
    print("\n" + "=" * 95)
    print("TRACK A: FULL 2023-2026 WALK-FORWARD OOS ON BGE-small-zh-v1.5 (512-dim)")
    print("=" * 95)

    ev = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    emb = np.load(cfg.find_bge_embeddings(BASE_REPO), mmap_mode="r")

    open_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)

    td = open_p.index
    codes = open_p.columns.tolist()
    code_set = set(codes)

    oos_sd = td[(td >= "2023-01-01") & (td <= "2026-08-08")]
    sd_warm = td[(td >= "2022-12-15") & (td <= "2026-08-08")]

    in_warm = ev["signal_date"].notna() & (ev["signal_date"] >= sd_warm[0]) & (ev["signal_date"] <= sd_warm[-1]) & ev["Stkcd"].isin(code_set)
    cnt_warm = (
        ev.loc[in_warm, ["Stkcd", "signal_date"]].assign(c=1.0)
        .groupby(["Stkcd", "signal_date"])["c"].sum()
        .unstack("signal_date").reindex(index=codes, columns=sd_warm).fillna(0.0)
    )
    active_oos = (cnt_warm.T.rolling(5, min_periods=1).sum().T > 0).reindex(columns=oos_sd).to_numpy()
    has_news_oos = (cnt_warm.reindex(columns=oos_sd).to_numpy() > 0)

    # NAR_8 on warm -> oos_sd
    logc = np.log1p(cnt_warm.to_numpy())
    nar8_w = np.zeros_like(logc)
    nar8_w[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar8_w[:, t] = 0.8 * nar8_w[:, t - 1] + 0.2 * logc[:, t]
    nar8_oos = pd.DataFrame(-nar8_w, index=codes, columns=sd_warm).reindex(columns=oos_sd).to_numpy()

    rets_oos = {
        "ON": (open_p / close_p.shift(1) - 1.0).reindex(oos_sd).to_numpy().T,
        "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O10D": (open_p.shift(-10) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
    }

    # Semi-annual expanding Walk-Forward folds
    folds = [
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-08-08"),
    ]

    # Zero-shot baseline vectors for comparison & cosine angle audit
    d_macro = np.load(BASE_REPO / "data/cache/jina_exp/bge_macro_syn128.npy")
    d_ashare = np.load(BASE_REPO / "data/cache/jina_exp/bge_ashare_syn128.npy")
    w_syn_macro = d_macro[:128].mean(0) - d_macro[128:].mean(0)
    w_syn_macro /= np.linalg.norm(w_syn_macro)
    w_syn_ashare = d_ashare[:128].mean(0) - d_ashare[128:].mean(0)
    w_syn_ashare /= np.linalg.norm(w_syn_ashare)

    scores_dict = {
        "M0_BGE|macro_syn128|mean_diff": cf.compute_total_interpretation(np.asarray(emb, dtype=np.float32), d_macro, "mean_diff"),
        "M0_BGE|ashare_syn128|mean_diff": cf.compute_total_interpretation(np.asarray(emb, dtype=np.float32), d_ashare, "mean_diff"),
    }

    # Test M1_Ridge (H=5D and H=10D) and M1_MLP (H=5D and H=10D) strictly Walk-Forward with Purge Gap!
    cosine_logs = []
    bottleneck_store = {}

    for H, col_y in [(5, "ret_O5D_ex"), (10, "ret_O10D_ex")]:
        pred_ridge = np.full(len(ev), np.nan, dtype=np.float32)
        pred_mlp = np.full(len(ev), np.nan, dtype=np.float32)
        h_mlp_oos = np.zeros((len(ev), 32), dtype=np.float32)
        w_folds = []

        for fi, (t_start, t_end) in enumerate(folds):
            ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
            # STRICT PURGE GAP: Open[D+H] must be strictly < Open[ts_idx], so D <= ts_idx - (H + 1)
            tr_mask = (ev["td_idx"] >= 0) & (ev["td_idx"] <= ts_idx - (H + 1)) & ev[col_y].notna()
            te_mask = (ev["signal_date"] >= t_start) & (ev["signal_date"] <= t_end)
            tr_idx = np.where(tr_mask.to_numpy())[0]
            te_idx = np.where(te_mask.to_numpy())[0]

            # Assert zero temporal leakage!
            assert int(ev["td_idx"].iloc[tr_idx].max()) + H < ts_idx, "PURGE GAP VIOLATED!"

            X_tr = np.asarray(emb[tr_idx], dtype=np.float32)
            # Cross-sectional rank-zscore target per day? Let's use winsorized excess return (directly economic!)
            y_tr = ev[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)
            X_te = np.asarray(emb[te_idx], dtype=np.float32)

            # 1. Ridge Linear Projection (exact market-supervised counterpart of mean_diff!)
            # Tune alpha cleanly ONLY on chronological val tail (last 15% of train)
            val_n = max(int(len(X_tr) * 0.15), 1000)
            best_a, best_ic = 500.0, -1e9
            for alpha in [50.0, 200.0, 500.0, 1500.0, 5000.0]:
                m_tmp = Ridge(alpha=alpha).fit(X_tr[:-val_n], y_tr[:-val_n])
                p_va = m_tmp.predict(X_tr[-val_n:])
                ic_va = float(np.corrcoef(rankdata(p_va), rankdata(y_tr[-val_n:]))[0, 1])
                if ic_va > best_ic:
                    best_ic, best_a = ic_va, alpha

            ridge = Ridge(alpha=best_a).fit(X_tr, y_tr)
            pred_ridge[te_idx] = ridge.predict(X_te).astype(np.float32)
            w_mkt = ridge.coef_.astype(np.float64)
            w_mkt /= (np.linalg.norm(w_mkt) + 1e-12)
            w_folds.append(w_mkt)
            cosine_logs.append({
                "horizon": H, "fold": f"{t_start[:7]}~{t_end[:7]}", "n_train": len(tr_idx),
                "best_alpha": best_a,
                "cos_with_macro_syn": round(float(np.dot(w_mkt, w_syn_macro)), 4),
                "cos_with_ashare_syn": round(float(np.dot(w_mkt, w_syn_ashare)), 4),
            })

            # 2. Compact Semantic Bottleneck MLP (512 -> 32 -> 1)
            # Average over 3 seeds (same single model architecture, just variance reduction of SGD init)
            p_seeds, h_seeds = [], []
            for sd_i in [42, 102, 202]:
                p_s, h_s, _ = train_bottleneck_mlp(
                    X_tr, y_tr, X_te,
                    hidden_dim=32, dropout=0.35, weight_decay=5e-2, lr=1e-3,
                    batch_size=1024, max_epochs=35, patience=6, seed=sd_i + fi * 10,
                )
                p_seeds.append(p_s)
                h_seeds.append(h_s)
            pred_mlp[te_idx] = np.mean(p_seeds, axis=0).astype(np.float32)
            h_mlp_oos[te_idx] = h_seeds[0]  # save seed-42 representation for diagnostics

        scores_dict[f"M1_Ridge_H{H}"] = pred_ridge
        scores_dict[f"M1_MLP32_H{H}"] = pred_mlp
        bottleneck_store[f"H{H}"] = h_mlp_oos

    # Save OOS predictions for Idea 2 & backtest reuse
    np.savez_compressed(CACHE_DIR / "idea1_bge_oos_scores.npz", **scores_dict)
    pd.DataFrame(cosine_logs).to_csv(RES_DIR / "idea1_weight_cosine_audit.csv", index=False)
    print("\n=== COSINE SIMILARITY: Zero-Shot Axis (w_syn) vs Market-Supervised Axis (w_mkt) ===")
    print(pd.DataFrame(cosine_logs).to_string(index=False))

    # Evaluate ALL models on strictly OOS 2023-01-01 ~ 2026-08-08!
    in_oos = ev["signal_date"].notna() & (ev["signal_date"] >= oos_sd[0]) & (ev["signal_date"] <= oos_sd[-1]) & ev["Stkcd"].isin(code_set)
    ev_oos = ev.loc[in_oos].reset_index(drop=True)
    oos_idx = np.where(in_oos.to_numpy())[0]

    rows_eval = []
    for name, sc_all in scores_dict.items():
        sc_oos = sc_all[oos_idx]
        # Test BOTH (a) baseline's exact sum+EMA(0.31,0.9) AND (b) de-counted mean+EMA(0.31,0.9)
        for agg_mode in ("sum", "mean"):
            raw_m, ema_m = build_panel_from_scores(ev_oos, sc_oos, codes, oos_sd, agg_mode=agg_mode, ema_decay=0.31, ema_gain=0.9)
            ic_on, _, _, sp_on, _ = rep.eval_ic_matrix(raw_m, rets_oos["ON"], has_news_oos, lag=1, min_n=20)
            ic_e5, t_e5, _, sp_e5, _ = rep.eval_ic_matrix(raw_m, rets_oos["O5D"], has_news_oos, lag=5, min_n=20)
            ic_a1, t_a1, ir_a1, sp_a1, _ = rep.eval_ic_matrix(ema_m, rets_oos["O1D"], active_oos, lag=1, min_n=50)
            ic_a5, t_a5, ir_a5, sp_a5, _ = rep.eval_ic_matrix(ema_m, rets_oos["O5D"], active_oos, lag=5, min_n=50)
            ic_a10, t_a10, ir_a10, sp_a10, _ = rep.eval_ic_matrix(ema_m, rets_oos["O10D"], active_oos, lag=10, min_n=50)
            corr_nar, fm_b, fm_t, nar_b, nar_t = fama_macbeth_vs_nar8(ema_m, nar8_oos, rets_oos["O5D"], active_oos, lag=5)
            bt5 = rep.run_net_backtest(ema_m, open_p, active_oos, oos_sd, freq="block_5d")
            bt1 = rep.run_net_backtest(ema_m, open_p, active_oos, oos_sd, freq="daily")
            rows_eval.append({
                "model": name, "agg": agg_mode,
                "ON_IC": round(ic_on, 4),
                "ev_O5D_IC": round(ic_e5, 4), "ev_O5D_tNW": round(t_e5, 2), "ev_O5D_sp": round(sp_e5, 1),
                "act_O1D_IC": round(ic_a1, 4), "act_O1D_tNW": round(t_a1, 2),
                "act_O5D_IC": round(ic_a5, 4), "act_O5D_tNW": round(t_a5, 2), "act_O5D_ICIR": round(ir_a5, 3),
                "act_O10D_IC": round(ic_a10, 4), "act_O10D_tNW": round(t_a10, 2),
                "corr_NAR8": round(corr_nar, 3), "FM_sent_b": round(fm_b, 4), "FM_sent_t": round(fm_t, 2),
                "d1_LS_gross": round(bt1["ls_gross_ann"], 4), "d1_LS_net": round(bt1["ls_net_ann"], 4),
                "b5_LS_gross": round(bt5["ls_gross_ann"], 4), "b5_LS_net": round(bt5["ls_net_ann"], 4),
                "b5_NetSharpe": round(bt5["net_sharpe"], 2), "b5_LE_net": round(bt5["le_net_ann"], 4),
            })

    df_res = pd.DataFrame(rows_eval)
    df_res.to_csv(RES_DIR / "idea1_bge_oos_2023_2026.csv", index=False)
    print("\n=== TRACK A RESULTS: IDEA 1 (BGE-512, STRICT OOS 2023-2026) ===")
    print(df_res[["model", "agg", "ON_IC", "ev_O5D_IC", "ev_O5D_tNW", "act_O1D_IC", "act_O5D_IC", "act_O5D_tNW", "act_O5D_ICIR", "corr_NAR8", "FM_sent_t", "b5_LS_gross", "b5_LS_net", "b5_NetSharpe"]].to_string(index=False))


def run_track_jina2025():
    print("\n" + "=" * 95)
    print("TRACK B: 2025 Q2-Q4 WALK-FORWARD OOS ON Jina-embeddings-v3 [classification] (1024-dim)")
    print("=" * 95)

    ev_all = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    idx_25 = np.load(BASE_REPO / "data/cache/jina_exp/news_2025_idx.npy")
    ev25 = ev_all.iloc[idx_25].reset_index(drop=True)
    emb_j = np.asarray(np.load(BASE_REPO / "data/cache/jina_exp/news_2025_jina_cls.npy"), dtype=np.float32)

    open_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)
    td = open_p.index
    codes = open_p.columns.tolist()
    code_set = set(codes)

    # Expanding quarterly Walk-Forward inside 2025: Train Q1 -> Test Q2; Train Q1-Q2 -> Test Q3; Train Q1-Q3 -> Test Q4!
    folds_25 = [
        ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"),
        ("2025-10-01", "2025-12-31"),
    ]
    d_ja = np.load(BASE_REPO / "data/cache/jina_exp/jina_classification_ashare_syn128.npy")
    d_jm = np.load(BASE_REPO / "data/cache/jina_exp/jina_classification_macro_syn128.npy")
    y128 = np.array([1] * 128 + [0] * 128)
    lr_ja = LogisticRegression(C=1.0, max_iter=1000).fit(d_ja, y128)

    scores_j = {
        "M0_Jina|ashare_syn128|mean_diff": cf.compute_total_interpretation(emb_j, d_ja, "mean_diff"),
        "M0_Jina|ashare_syn128|LR_C1": lr_ja.decision_function(emb_j).astype(np.float32),
        "M0_Jina|macro_syn128|mean_diff": cf.compute_total_interpretation(emb_j, d_jm, "mean_diff"),
    }

    for H, col_y in [(5, "ret_O5D_ex"), (10, "ret_O10D_ex")]:
        pred_r = np.full(len(ev25), np.nan, dtype=np.float32)
        pred_m = np.full(len(ev25), np.nan, dtype=np.float32)
        for fi, (t_start, t_end) in enumerate(folds_25):
            ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
            tr_mask = (ev25["td_idx"] >= 0) & (ev25["td_idx"] <= ts_idx - (H + 1)) & ev25[col_y].notna()
            te_mask = (ev25["signal_date"] >= t_start) & (ev25["signal_date"] <= t_end)
            tr_idx = np.where(tr_mask.to_numpy())[0]
            te_idx = np.where(te_mask.to_numpy())[0]
            assert int(ev25["td_idx"].iloc[tr_idx].max()) + H < ts_idx

            X_tr = emb_j[tr_idx]
            y_tr = ev25[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)
            X_te = emb_j[te_idx]

            ridge = Ridge(alpha=1500.0).fit(X_tr, y_tr)
            pred_r[te_idx] = ridge.predict(X_te).astype(np.float32)

            p_s, _, _ = train_bottleneck_mlp(
                X_tr, y_tr, X_te, hidden_dim=32, dropout=0.40, weight_decay=8e-2,
                lr=1e-3, batch_size=512, max_epochs=30, patience=6, seed=42 + fi * 10
            )
            pred_m[te_idx] = p_s

        scores_j[f"M1_Jina_Ridge_H{H}"] = pred_r
        scores_j[f"M1_Jina_MLP32_H{H}"] = pred_m

    np.savez_compressed(CACHE_DIR / "idea1_jina2025_oos_scores.npz", **scores_j)

    oos_sd = td[(td >= "2025-04-01") & (td <= "2025-12-31")]
    sd_warm = td[(td >= "2025-03-15") & (td <= "2025-12-31")]
    in_warm = ev25["signal_date"].notna() & (ev25["signal_date"] >= sd_warm[0]) & (ev25["signal_date"] <= sd_warm[-1]) & ev25["Stkcd"].isin(code_set)
    cnt_warm = (
        ev25.loc[in_warm, ["Stkcd", "signal_date"]].assign(c=1.0)
        .groupby(["Stkcd", "signal_date"])["c"].sum()
        .unstack("signal_date").reindex(index=codes, columns=sd_warm).fillna(0.0)
    )
    active_oos = (cnt_warm.T.rolling(5, min_periods=1).sum().T > 0).reindex(columns=oos_sd).to_numpy()
    has_news_oos = (cnt_warm.reindex(columns=oos_sd).to_numpy() > 0)
    logc = np.log1p(cnt_warm.to_numpy())
    nar8_w = np.zeros_like(logc)
    nar8_w[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar8_w[:, t] = 0.8 * nar8_w[:, t - 1] + 0.2 * logc[:, t]
    nar8_oos = pd.DataFrame(-nar8_w, index=codes, columns=sd_warm).reindex(columns=oos_sd).to_numpy()

    rets_oos = {
        "ON": (open_p / close_p.shift(1) - 1.0).reindex(oos_sd).to_numpy().T,
        "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
        "O10D": (open_p.shift(-10) / open_p - 1.0).reindex(oos_sd).to_numpy().T,
    }
    in_oos = ev25["signal_date"].notna() & (ev25["signal_date"] >= oos_sd[0]) & (ev25["signal_date"] <= oos_sd[-1]) & ev25["Stkcd"].isin(code_set)
    ev_oos = ev25.loc[in_oos].reset_index(drop=True)
    oos_idx = np.where(in_oos.to_numpy())[0]

    rows = []
    for name, sc_all in scores_j.items():
        sc_oos = sc_all[oos_idx]
        for agg_mode in ("sum", "mean"):
            raw_m, ema_m = build_panel_from_scores(ev_oos, sc_oos, codes, oos_sd, agg_mode=agg_mode)
            ic_on, _, _, _, _ = rep.eval_ic_matrix(raw_m, rets_oos["ON"], has_news_oos, lag=1, min_n=20)
            ic_e5, t_e5, _, _, _ = rep.eval_ic_matrix(raw_m, rets_oos["O5D"], has_news_oos, lag=5, min_n=20)
            ic_a1, t_a1, _, _, _ = rep.eval_ic_matrix(ema_m, rets_oos["O1D"], active_oos, lag=1, min_n=50)
            ic_a5, t_a5, ir_a5, _, _ = rep.eval_ic_matrix(ema_m, rets_oos["O5D"], active_oos, lag=5, min_n=50)
            corr_nar, _, fm_t, _, _ = fama_macbeth_vs_nar8(ema_m, nar8_oos, rets_oos["O5D"], active_oos, lag=5)
            bt5 = rep.run_net_backtest(ema_m, open_p, active_oos, oos_sd, freq="block_5d")
            rows.append({
                "model": name, "agg": agg_mode, "ON_IC": round(ic_on, 4),
                "ev_O5D_IC": round(ic_e5, 4), "ev_O5D_tNW": round(t_e5, 2),
                "act_O1D_IC": round(ic_a1, 4), "act_O1D_tNW": round(t_a1, 2),
                "act_O5D_IC": round(ic_a5, 4), "act_O5D_tNW": round(t_a5, 2), "act_O5D_ICIR": round(ir_a5, 3),
                "corr_NAR8": round(corr_nar, 3), "FM_sent_t": round(fm_t, 2),
                "b5_LS_gross": round(bt5["ls_gross_ann"], 4), "b5_LS_net": round(bt5["ls_net_ann"], 4),
                "b5_NetSharpe": round(bt5["net_sharpe"], 2),
            })

    df_j = pd.DataFrame(rows)
    df_j.to_csv(RES_DIR / "idea1_jina2025_oos.csv", index=False)
    print("\n=== TRACK B RESULTS: IDEA 1 (Jina-v3 1024-dim, STRICT OOS 2025 Q2-Q4) ===")
    print(df_j.to_string(index=False))


if __name__ == "__main__":
    run_track_bge()
    run_track_jina2025()
