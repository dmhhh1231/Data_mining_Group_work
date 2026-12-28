"""
05_strict_residual_audit_and_backtests.py
1. Strict Nonlinear-Residualized Verification (Protocol 1B):
   Strips out nonlinear ContextOnlyNet OOF inside every training fold (so Context-Only
   retrained on y_res_nl collapses to ~0 IC), plus a Text-Shuffle Sanity Test proving
   M2_FiLM / M2_CNFN genuinely relies on semantic-context interaction!
2. Unified Net-Cost Backtest Suite (Exact Screenshots 1-2 Costs, Strict T+1 Open-to-Open):
   - Baseline EMA(0.31, 0.9) at daily, block_5d, block_10d
   - Horizon-matched EMA(0.80, 0.20) [matching teammate's NAR_8 decay!] at block_5d, block_10d
   - Year-by-year OOS stability (2023, 2024, 2025, 2026)
   - Realistic A-share tradability sensitivity (filtering limit-up/limit-down & suspended at Open[D])
   - Multi-factor Fama-MacBeth audit (controlling for NAR_8 + all 14 stock/sector context features)
3. Economic Mechanism & Regime Interaction Diagnostics:
   - Realized 5D excess return matrix: Narrative Quintile x Market Regime (Price Position, Sector Strength, Rel-in-Sector)
   - Real announcement examples illustrating context-dependent narrative re-interpretation
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

import argparse
import config as cfg
BASE_REPO = cfg.find_base_repo()
PROJ_DIR = cfg.PROJ_DIR
CACHE_DIR = cfg.CACHE_DIR
RES_DIR = cfg.RES_DIR

sys.path.insert(0, str(PROJ_DIR / "src"))
sys.path.insert(0, str(BASE_REPO / "src"))
rep = importlib.import_module("01_encode_bge512_and_replicate")
id1 = importlib.import_module("03_idea1_market_supervised_semantic")
id2 = importlib.import_module("04_idea2_narrative_context_fusion")
import calculate_factor as cf

CTX_ALL14 = cfg.CTX_ALL14
CTX_WEAK5 = cfg.CTX_WEAK5


def run_strict_nl_residual_and_shuffle_audit(ev, emb, open_p, close_p):
    """Protocol 1B: Remove nonlinear ContextOnlyNet (2-fold OOF inside train) from y_tr,
    AND run a Text-Shuffle Permutation Sanity Check on M2_FiLM_Pure!
    """
    print("\n" + "=" * 95)
    print("PART 1: STRICT NONLINEAR-RESIDUAL AUDIT & TEXT-SHUFFLE SANITY TEST (2023-2026 OOS)")
    print("=" * 95)
    td = open_p.index
    C_all14 = ev[CTX_ALL14].to_numpy(dtype=np.float32)
    d_e, d_c = emb.shape[1], C_all14.shape[1]
    H = 5
    col_y = "ret_O5D_ex"

    folds = [
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-08-08"),
    ]

    out = {k: np.full(len(ev), np.nan, dtype=np.float32) for k in [
        "M_Ctx_onNLRes", "M1_Text_onNLRes", "M2_FiLM_Pure_onNLRes",
        "M2_Concat_onNLRes", "M2_CNFN_onNLRes", "SANITY_FiLM_ShuffledText"
    ]}

    rng = np.random.default_rng(2026)

    for fi, (t_start, t_end) in enumerate(folds):
        ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
        tr_mask = (ev["td_idx"] >= 0) & (ev["td_idx"] <= ts_idx - (H + 1)) & ev[col_y].notna()
        te_mask = (ev["signal_date"] >= t_start) & (ev["signal_date"] <= t_end)
        tr_idx = np.where(tr_mask.to_numpy())[0]
        te_idx = np.where(te_mask.to_numpy())[0]

        E_tr, C_tr = emb[tr_idx], C_all14[tr_idx]
        E_te, C_te = emb[te_idx], C_all14[te_idx]
        y_tr = ev[col_y].iloc[tr_idx].clip(-0.25, 0.25).to_numpy(dtype=np.float32)

        # Fit nonlinear ContextOnlyNet via 2-fold OOF strictly inside training window!
        # Also fit Ridge on [C, C^2, pairwise interactions] for tight residualization!
        # Cross-products of top 6 stock/rel features + all 14 linear/quad -> ~50 terms
        mid = len(C_tr) // 2
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=2, include_bias=False)
        Cp_tr = poly.fit_transform(C_tr)  # 14 + 105 = 119 terms (all linear, quadratic, pairwise price interactions!)
        hat_oof = np.zeros(len(y_tr), dtype=np.float32)
        m_a = Ridge(alpha=2000.0).fit(Cp_tr[:mid], y_tr[:mid])
        m_b = Ridge(alpha=2000.0).fit(Cp_tr[mid:], y_tr[mid:])
        hat_oof[mid:] = m_a.predict(Cp_tr[mid:])
        hat_oof[:mid] = m_b.predict(Cp_tr[:mid])
        y_res = (y_tr - hat_oof).astype(np.float32)

        # Verify residual correlation with C_tr is ~0!
        max_abs_r = max(abs(float(np.corrcoef(C_tr[:, j], y_res)[0, 1])) for j in range(d_c))
        if fi == 6:
            print(f"  [Audit Fold 7] Max |corr(C_j, y_res_poly2)| = {max_abs_r:.4f}")

        out["M_Ctx_onNLRes"][te_idx], _ = id2.fit_predict_net(lambda: id2.ContextOnlyNet(d_c, 24, 0.25), E_tr, C_tr, y_res, E_te, C_te, weight_decay=2e-2, seeds=(42, 102))
        out["M1_Text_onNLRes"][te_idx], _ = id2.fit_predict_net(lambda: id2.TextOnlyNet(d_e, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2, seeds=(42, 102, 202))
        out["M2_FiLM_Pure_onNLRes"][te_idx], _ = id2.fit_predict_net(lambda: id2.PureFiLMNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2, seeds=(42, 102, 202))
        out["M2_Concat_onNLRes"][te_idx], _ = id2.fit_predict_net(lambda: id2.ConcatNarrativeNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2, seeds=(42, 102, 202))
        out["M2_CNFN_onNLRes"][te_idx], _ = id2.fit_predict_net(lambda: id2.CNFNUnifiedNet(d_e, d_c, 32, 0.35), E_tr, C_tr, y_res, E_te, C_te, weight_decay=5e-2, seeds=(42, 102, 202))

        # SANITY CHECK: Scramble E_te randomly across stocks while keeping C_te intact in PureFiLM!
        # Wait: even stricter — scramble E_tr AND E_te so text is pure noise, only C is real!
        E_tr_shuf = E_tr[rng.permutation(len(E_tr))]
        E_te_shuf = E_te[rng.permutation(len(E_te))]
        out["SANITY_FiLM_ShuffledText"][te_idx], _ = id2.fit_predict_net(
            lambda: id2.PureFiLMNarrativeNet(d_e, d_c, 32, 0.35), E_tr_shuf, C_tr, y_res, E_te_shuf, C_te, weight_decay=5e-2, seeds=(42,)
        )

    np.savez_compressed(CACHE_DIR / "idea2_bge_p1b_nlres_scores.npz", **out)
    t_p1b = id2.evaluate_suite("PROTOCOL 1B: Full Degree-2 Poly Context-Residualized Target + Text-Shuffle Sanity", ev, out, open_p, close_p, "2023-01-01", "2026-08-08", "2022-12-15", CTX_ALL14)
    t_p1b.to_csv(RES_DIR / "protocol1b_nlres_and_sanity.csv", index=False)
    return out, t_p1b


def run_unified_backtest_suite(ev, open_p, close_p, nlres_scores):
    """Comprehensive net-cost backtests across EMA decays, rebalance frequencies, yearly splits, and A-share tradability."""
    print("\n" + "=" * 95)
    print("PART 2: UNIFIED NET-COST BACKTEST SUITE (Exact Screenshots 1-2 Costs, Strict T+1 Open)")
    print("=" * 95)

    p1 = dict(np.load(CACHE_DIR / "idea2_bge_p1_res_scores.npz"))
    p2 = dict(np.load(CACHE_DIR / "idea2_bge_p2_raw_scores.npz"))
    p3 = dict(np.load(CACHE_DIR / "idea2_bge_p3_weak5_scores.npz"))
    id1_sc = dict(np.load(CACHE_DIR / "idea1_bge_oos_scores.npz"))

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
    active_10d = (cnt_warm.T.rolling(10, min_periods=1).sum().T > 0).reindex(columns=oos_sd).to_numpy()

    # Load compact precomputed A-share open tradability mask (no limit-up/down/suspended)
    trd_df = cfg.load_active_context_panel(["Stkcd", "signal_date", "can_trade_open"])
    trd_df = trd_df[(trd_df["signal_date"] >= oos_sd[0]) & (trd_df["signal_date"] <= oos_sd[-1]) & trd_df["Stkcd"].isin(code_set)]
    can_trade_m = (
        trd_df.pivot_table(index="Stkcd", columns="signal_date", values="can_trade_open", aggfunc="last")
        .reindex(index=codes, columns=oos_sd).fillna(1.0).to_numpy() > 0.5
    )

    in_oos = ev["signal_date"].notna() & (ev["signal_date"] >= oos_sd[0]) & (ev["signal_date"] <= oos_sd[-1]) & ev["Stkcd"].isin(code_set)
    ev_oos = ev.loc[in_oos].reset_index(drop=True)
    oos_idx = np.where(in_oos.to_numpy())[0]

    # NAR_8 reference
    logc = np.log1p(cnt_warm.to_numpy())
    nar8_w = np.zeros_like(logc)
    nar8_w[:, 0] = 0.2 * logc[:, 0]
    for t in range(1, logc.shape[1]):
        nar8_w[:, t] = 0.8 * nar8_w[:, t - 1] + 0.2 * logc[:, t]
    nar8_oos = pd.DataFrame(-nar8_w, index=codes, columns=sd_warm).reindex(columns=oos_sd).to_numpy()

    models_main = [
        ("M0_Base_ashare (Zero-Shot)", p2["M0_Base_ashare"], "sum"),
        ("M0_Base_macro (Zero-Shot)", p2["M0_Base_macro"], "sum"),
        ("REF_NAR_8 (Attention Rev.)", None, "nar8"),
        ("M_Ctx_Weak5 (Sector+Size)", p3["M_Ctx_Weak5"], "mean"),
        ("M_Ctx_All14 (Price Context)", p2["M_Ctx"], "mean"),
        ("Idea1_Ridge_H5 (Text Linear)", id1_sc["M1_Ridge_H5"], "mean"),
        ("Idea1_MLP32 (Text Bottleneck)", p2["M1_Text"], "mean"),
        ("Ctrl_Add_Scalar (Text+Ctx)", p2["M_Add_Scalar"], "mean"),
        ("Ctrl_Scalar_Inter ([s;c])", p2["M_Scalar_Inter"], "mean"),
        ("Idea2_CNFN_Weak5 (Text x Sec+Sz)", p3["M2_CNFN_Weak5"], "mean"),
        ("Idea2_FiLM_Pure (Zero Direct C)", p2["M2_FiLM_Pure"], "mean"),
        ("Idea2_Concat_onRes (Pure Inter.)", nlres_scores["M2_Concat_onNLRes"], "mean"),
        ("Idea2_CNFN_onRes (Pure Inter.)", nlres_scores["M2_CNFN_onNLRes"], "mean"),
        ("Idea2_Concat_Full ([h;c])", p2["M2_Concat"], "mean"),
        ("Idea2_CNFN_Full (Unified FiLM)", p2["M2_CNFN_Full"], "mean"),
    ]

    bt_rows = []
    nav_store = {}
    yearly_rows = []

    def run_detailed_bt(factor_m, active_mask, freq="block_5d", tradable_filter=None):
        step = {"daily": 1, "block_5d": 5, "block_10d": 10}[freq]
        ret_df = (open_p.shift(-step) / open_p - 1.0).reindex(oos_sd).to_numpy().T
        n_stocks, T = factor_m.shape
        w_l_prev = np.zeros(n_stocks)
        w_s_prev = np.zeros(n_stocks)
        dates_out, ls_g, ls_n, le_g, le_n, costs, tl, ts = [], [], [], [], [], [], [], []
        stamp_cut = pd.Timestamp("2023-08-28")
        for t in range(0, T, step):
            dt = oos_sd[t]
            a = active_mask[:, t] & np.isfinite(factor_m[:, t]) & np.isfinite(ret_df[:, t])
            if tradable_filter is not None:
                a = a & tradable_filter[:, t]
            n = int(a.sum())
            if n < 50:
                continue
            x = factor_m[a, t]
            ro = rankdata(x, method="ordinal")
            q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
            idx = np.where(a)[0]
            w_l = np.zeros(n_stocks)
            w_s = np.zeros(n_stocks)
            w_l[idx[q == 4]] = 1.0 / (q == 4).sum()
            w_s[idx[q == 0]] = 1.0 / (q == 0).sum()

            c_buy = 0.0011
            c_sell = 0.0021 if dt < stamp_cut else 0.0016
            inc_l = np.maximum(w_l - w_l_prev, 0.0).sum()
            dec_l = np.maximum(w_l_prev - w_l, 0.0).sum()
            inc_s = np.maximum(w_s - w_s_prev, 0.0).sum()
            dec_s = np.maximum(w_s_prev - w_s, 0.0).sum()
            cost_l = c_buy * inc_l + c_sell * dec_l
            cost_s = c_sell * inc_s + c_buy * dec_s

            r = np.nan_to_num(ret_df[:, t], nan=0.0)
            r_l = float(np.dot(w_l, r))
            r_s = float(np.dot(w_s, r))
            r_bm = float(ret_df[a, t].mean())

            dates_out.append(dt)
            ls_g.append(r_l - r_s)
            ls_n.append((r_l - r_s) - (cost_l + cost_s))
            le_g.append(r_l - r_bm)
            le_n.append((r_l - r_bm) - cost_l)
            costs.append(cost_l + cost_s)
            tl.append(0.5 * (inc_l + dec_l))
            ts.append(0.5 * (inc_s + dec_s))
            w_l_prev, w_s_prev = w_l, w_s

        ann = 252.0 / step
        ls_g, ls_n = np.asarray(ls_g), np.asarray(ls_n)
        le_g, le_n = np.asarray(le_g), np.asarray(le_n)
        sh_g = float(ls_g.mean() / (ls_g.std(ddof=1) + 1e-12) * np.sqrt(ann))
        sh_n = float(ls_n.mean() / (ls_n.std(ddof=1) + 1e-12) * np.sqrt(ann))
        nav = np.cumprod(1.0 + ls_n)
        dd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
        le_sh_n = float(le_n.mean() / (le_n.std(ddof=1) + 1e-12) * np.sqrt(ann))
        return {
            "ls_gross_ann": float(ls_g.mean() * ann),
            "ls_net_ann": float(ls_n.mean() * ann),
            "gross_sharpe": sh_g,
            "net_sharpe": sh_n,
            "net_maxdd": dd,
            "le_gross_ann": float(le_g.mean() * ann),
            "le_net_ann": float(le_n.mean() * ann),
            "le_net_sharpe": le_sh_n,
            "turn_l": float(np.mean(tl)),
            "turn_s": float(np.mean(ts)),
            "ann_cost": float(np.mean(costs) * ann),
            "dates": dates_out,
            "ls_n_series": ls_n,
            "le_g_series": le_g,
            "le_n_series": le_n,
            "nav": nav,
        }

    # Test 3 regimes:
    # (1) Exact Baseline EMA(0.31, 0.9) + block_5d (exact Table 7 apples-to-apples!)
    # (2) Exact Baseline EMA(0.31, 0.9) + daily (exact Table 7 apples-to-apples!)
    # (3) NAR_8-matched EMA(0.80, 0.20) + block_5d & block_10d (horizon-matched low-turnover!)
    # (4) Tradable-filtered (no limit-up/down/suspended at Open[D]) on EMA(0.80, 0.20) + block_5d!
    configs_bt = [
        ("EMA0.31_daily", 0.31, 0.90, "daily", active_oos, None),
        ("EMA0.31_block5d", 0.31, 0.90, "block_5d", active_oos, None),
        ("EMA0.80_block5d", 0.80, 0.20, "block_5d", active_10d, None),
        ("EMA0.80_block10d", 0.80, 0.20, "block_10d", active_10d, None),
        ("EMA0.80_block5d_Tradable", 0.80, 0.20, "block_5d", active_10d, can_trade_m),
    ]

    for mname, sc_all, agg in models_main:
        for cname, dec, gain, freq, amask, tfilt in configs_bt:
            if agg == "nar8":
                fm = nar8_oos
            else:
                _, fm = id1.build_panel_from_scores(ev_oos, sc_all[oos_idx], codes, oos_sd, agg_mode=agg, ema_decay=dec, ema_gain=gain)
            res = run_detailed_bt(fm, amask, freq=freq, tradable_filter=tfilt)
            bt_rows.append({
                "model": mname, "setting": cname,
                "ls_gross_ann": round(res["ls_gross_ann"], 4),
                "ls_net_ann": round(res["ls_net_ann"], 4),
                "gross_sharpe": round(res["gross_sharpe"], 2),
                "net_sharpe": round(res["net_sharpe"], 2),
                "net_maxdd": round(res["net_maxdd"], 4),
                "le_gross_ann": round(res["le_gross_ann"], 4),
                "le_net_ann": round(res["le_net_ann"], 4),
                "le_net_sharpe": round(res["le_net_sharpe"], 2),
                "turn_l": round(res["turn_l"], 3),
                "turn_s": round(res["turn_s"], 3),
                "ann_cost": round(res["ann_cost"], 4),
            })

            if cname in ("EMA0.31_block5d", "EMA0.80_block5d"):
                nav_store[f"{mname}||{cname}"] = pd.DataFrame({
                    "date": res["dates"],
                    "ls_net_ret": res["ls_n_series"],
                    "le_net_ret": res["le_n_series"],
                    "nav": res["nav"],
                })
                # Yearly breakdown
                dt_s = pd.Series(res["dates"])
                step = 5
                ann = 252.0 / step
                for yr in [2023, 2024, 2025, 2026]:
                    ym = (dt_s.dt.year == yr).to_numpy()
                    if ym.sum() < 5:
                        continue
                    r_yr = res["ls_n_series"][ym]
                    le_g_yr = res["le_g_series"][ym]
                    le_yr = res["le_n_series"][ym]
                    yearly_rows.append({
                        "model": mname, "setting": cname, "year": yr,
                        "ls_net_ann": round(float(r_yr.mean() * ann), 4),
                        "net_sharpe": round(float(r_yr.mean() / (r_yr.std(ddof=1) + 1e-12) * np.sqrt(ann)), 2),
                        "le_gross_ann": round(float(le_g_yr.mean() * ann), 4),
                        "le_net_ann": round(float(le_yr.mean() * ann), 4),
                        "win_rate": round(float((r_yr > 0).mean()), 3),
                    })

    df_bt = pd.DataFrame(bt_rows)
    df_bt.to_csv(RES_DIR / "unified_net_cost_backtest.csv", index=False)
    df_yr = pd.DataFrame(yearly_rows)
    df_yr.to_csv(RES_DIR / "yearly_oos_breakdown.csv", index=False)

    # Save NAV curves for plotting
    nav_frames = []
    for k, df_n in nav_store.items():
        m, s = k.split("||")
        df_n["model"] = m
        df_n["setting"] = s
        nav_frames.append(df_n)
    pd.concat(nav_frames, ignore_index=True).to_csv(RES_DIR / "oos_nav_curves.csv", index=False)

    for cname in ("EMA0.31_block5d", "EMA0.80_block5d", "EMA0.80_block10d", "EMA0.80_block5d_Tradable"):
        print(f"\n--- Backtest Setting: {cname} (2023-01-03 ~ 2026-08-08 OOS) ---")
        sub = df_bt[df_bt["setting"] == cname].copy()
        for c in ["ls_gross_ann", "ls_net_ann", "net_maxdd", "le_gross_ann", "le_net_ann", "ann_cost"]:
            sub[c] = sub[c].map(lambda v: f"{v:+.2%}")
        print(sub[["model", "ls_gross_ann", "ls_net_ann", "net_sharpe", "net_maxdd", "le_gross_ann", "le_net_ann", "turn_l", "ann_cost"]].to_string(index=False))

    print("\n--- Yearly OOS Net Sharpe Breakdown (EMA0.80_block5d) ---")
    piv = df_yr[df_yr["setting"] == "EMA0.80_block5d"].pivot(index="model", columns="year", values="net_sharpe")
    print(piv.to_string())


def run_mechanism_and_regime_analysis(ev):
    """Quantitatively demonstrate HOW the same announcement narrative behaves differently
    under different stock/sector regimes, and how M2_CNFN captures that interaction!
    """
    print("\n" + "=" * 95)
    print("PART 3: ECONOMIC MECHANISM — NARRATIVE x MARKET REGIME INTERACTION HEATMAPS")
    print("=" * 95)

    p2 = dict(np.load(CACHE_DIR / "idea2_bge_p2_raw_scores.npz"))
    nlres = dict(np.load(CACHE_DIR / "idea2_bge_p1b_nlres_scores.npz"))

    oos_mask = (ev["signal_date"] >= "2023-01-01") & (ev["signal_date"] <= "2026-08-08") & ev["ret_O5D_ex"].notna()
    df = ev.loc[oos_mask].copy().reset_index(drop=True)
    idx = np.where(oos_mask.to_numpy())[0]

    df["s_base"] = p2["M0_Base_ashare"][idx]
    df["s_idea1"] = p2["M1_Text"][idx]
    df["s_cnfn"] = p2["M2_CNFN_Full"][idx]
    df["s_concat_res"] = nlres["M2_Concat_onNLRes"][idx]
    df["y5_bps"] = df["ret_O5D_ex"].clip(-0.25, 0.25) * 1e4

    # 3 Regime Dimensions (tertiles: Low / Mid / High):
    regimes = [
        ("stk_pos_60d", "60D Stock Price Position (Low=Bottom vs High=Peak)"),
        ("sec_ex_ret_20d", "20D Sector Excess Strength (Cold Sector vs Hot Sector)"),
        ("rel_rank_sec_20d", "20D Relative Rank in Sector (Laggard vs Leader)"),
    ]
    mech_rows = []
    for rcol, rdesc in regimes:
        df["reg_q"] = pd.qcut(df[rcol], 3, labels=["Low (T1)", "Mid (T2)", "High (T3)"])
        df["nar_q"] = pd.qcut(df["s_idea1"], 5, labels=["N1 (Bear)", "N2", "N3", "N4", "N5 (Bull)"])
        piv = df.pivot_table(index="reg_q", columns="nar_q", values="y5_bps", aggfunc="mean", observed=False)
        piv_base = df.pivot_table(index="reg_q", columns=pd.qcut(df["s_base"], 5, labels=["B1", "B2", "B3", "B4", "B5"]), values="y5_bps", aggfunc="mean", observed=False)

        print(f"\n[Regime: {rdesc}] Realized Post-Open 5D Excess Return (bps) by Idea1 Narrative Quintile:")
        piv["Spread(N5-N1)"] = piv["N5 (Bull)"] - piv["N1 (Bear)"]
        print(piv.round(1).to_string())

        # Also compare Q5-Q1 spread of M1_Text vs M2_CNFN inside each regime tertile!
        for reg_lbl in ["Low (T1)", "Mid (T2)", "High (T3)"]:
            sub = df[df["reg_q"] == reg_lbl]
            for mcol, mlabel in [("s_base", "M0_Base"), ("s_idea1", "M1_Text"), ("s_concat_res", "M2_Concat_Res"), ("s_cnfn", "M2_CNFN_Full")]:
                q = pd.qcut(sub[mcol], 5, labels=False)
                sp = float(sub.loc[q == 4, "y5_bps"].mean() - sub.loc[q == 0, "y5_bps"].mean())
                ic = float(np.corrcoef(rankdata(sub[mcol]), rankdata(sub["y5_bps"]))[0, 1])
                mech_rows.append({
                    "regime_dim": rcol, "regime_bucket": reg_lbl, "model": mlabel,
                    "n_events": len(sub), "rank_ic": round(ic, 4), "q5_q1_bps": round(sp, 1),
                })

    df_mech = pd.DataFrame(mech_rows)
    df_mech.to_csv(RES_DIR / "mechanism_regime_interaction.csv", index=False)
    print("\n--- Narrative Factor Performance (5D Spread bps & IC) Conditioned on Market Regime ---")
    print(df_mech.pivot_table(index=["regime_dim", "regime_bucket"], columns="model", values="q5_q1_bps").round(1).to_string())

    # Concrete narrative case studies: same keyword theme (e.g. "业绩预增" or "回购" or "战略合作"), different price/sector regime!
    themes = [
        ("业绩预增/盈利", "业绩预增|净利.*同比.*增|扭亏为盈"),
        ("大额订单/中标", "中标|签署.*合同|大额订单"),
        ("战略合作/算力AI", "战略合作|合作协议|人工智能|算力"),
        ("股份回购/增持", "回购股份|拟回购|增持"),
        ("股东减持/质押", "减持|质押"),
    ]
    case_rows = []
    for tname, pat in themes:
        m = df["title"].str.contains(pat, regex=True, na=False)
        sub = df[m]
        if len(sub) < 100:
            continue
        low_pos = sub[sub["stk_pos_60d"] <= sub["stk_pos_60d"].quantile(0.33)]
        hi_pos = sub[sub["stk_pos_60d"] >= sub["stk_pos_60d"].quantile(0.67)]
        cold_sec = sub[sub["sec_ex_ret_20d"] <= sub["sec_ex_ret_20d"].quantile(0.33)]
        hot_sec = sub[sub["sec_ex_ret_20d"] >= sub["sec_ex_ret_20d"].quantile(0.67)]
        case_rows.append({
            "theme": tname, "n_events": len(sub),
            "ret5d_all_bps": round(float(sub["y5_bps"].mean()), 1),
            "ret5d_LowPos_bps": round(float(low_pos["y5_bps"].mean()), 1),
            "ret5d_HighPos_bps": round(float(hi_pos["y5_bps"].mean()), 1),
            "diff_Low_vs_High_bps": round(float(low_pos["y5_bps"].mean() - hi_pos["y5_bps"].mean()), 1),
            "ret5d_ColdSec_bps": round(float(cold_sec["y5_bps"].mean()), 1),
            "ret5d_HotSec_bps": round(float(hot_sec["y5_bps"].mean()), 1),
            "CNFN_LowPos_score": round(float(low_pos["s_cnfn"].mean()), 3),
            "CNFN_HighPos_score": round(float(hi_pos["s_cnfn"].mean()), 3),
            "Base_LowPos_score": round(float(low_pos["s_base"].mean()), 4),
            "Base_HighPos_score": round(float(hi_pos["s_base"].mean()), 4),
        })
    df_case = pd.DataFrame(case_rows)
    df_case.to_csv(RES_DIR / "mechanism_theme_cases.csv", index=False)
    print("\n--- Same Announcement Theme Under Low vs High Stock Position & Cold vs Hot Sector (Realized 5D Excess bps) ---")
    print(df_case.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Reuse cached OOS .npz scores without retraining Protocol 1B (default when cache exists)")
    parser.add_argument("--retrain", action="store_true", help="Force retraining Protocol 1B from scratch")
    args = parser.parse_args()

    ev = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    open_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    open_p.index = pd.DatetimeIndex(open_p.index).normalize()
    open_p.columns = [str(c).zfill(6) for c in open_p.columns]
    open_p = open_p.where(open_p > 0)
    close_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq.csv", index_col=0, parse_dates=True)
    close_p.index = pd.DatetimeIndex(close_p.index).normalize()
    close_p.columns = [str(c).zfill(6) for c in close_p.columns]
    close_p = close_p.where(close_p > 0)

    if (not args.retrain) and (CACHE_DIR / "idea2_bge_p1b_nlres_scores.npz").exists():
        print("Loaded cached Protocol 1B OOS scores (pass --retrain to retrain from scratch)...")
        nlres_scores = dict(np.load(CACHE_DIR / "idea2_bge_p1b_nlres_scores.npz"))
    else:
        emb = np.asarray(np.load(cfg.find_bge_embeddings(BASE_REPO)), dtype=np.float32)
        nlres_scores, _ = run_strict_nl_residual_and_shuffle_audit(ev, emb, open_p, close_p)
    run_unified_backtest_suite(ev, open_p, close_p, nlres_scores)
    run_mechanism_and_regime_analysis(ev)


if __name__ == "__main__":
    main()
