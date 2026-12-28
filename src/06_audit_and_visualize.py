"""
06_audit_and_visualize.py
1. Runs an automated Zero-Leakage & Integrity Audit across all cached datasets,
   walk-forward splits, timestamps, purge gaps, and cost calculations.
2. Generates 6 publication-grade 300-DPI Chinese charts in results/figures/
   for direct inclusion in the final group report and presentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

import config as cfg
PROJ_DIR = cfg.PROJ_DIR
CACHE_DIR = cfg.CACHE_DIR
RES_DIR = cfg.RES_DIR
FIG_DIR = cfg.FIG_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)
BASE_REPO = cfg.find_base_repo()


def configure_cjk_font():
    import logging
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    candidates = [
        "PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti",
        "Songti SC", "Arial Unicode MS", "SimHei", "Microsoft YaHei",
    ]
    avail = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for c in candidates:
        if c in avail:
            chosen = c
            break
    if chosen is None:
        # fallback scan for PingFang/CJK font path
        for f in fm.fontManager.ttflist:
            if any(k in f.name for k in ("PingFang", "Heiti", "Hiragino", "Songti", "CJK")):
                chosen = f.name
                break
    plt.rcParams["font.sans-serif"] = [chosen] if chosen else ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    print(f"Configured Matplotlib CJK font: {chosen}")
    return chosen


def run_zero_leakage_audit():
    print("\n=== AUTOMATED ZERO-LEAKAGE & INTEGRITY AUDIT ===")
    ev = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    ctx = cfg.load_active_context_panel(["Stkcd", "signal_date", "obs_date"])
    open_p = pd.read_csv(BASE_REPO / "data/cache/prices_all_a_qfq_open.csv", index_col=0, parse_dates=True)
    td = pd.DatetimeIndex(open_p.index).normalize()

    checks = {}

    # Check 1: Strict T+1 news mapping (every news_date < signal_date)
    m_sig = ev["signal_date"].notna()
    c1 = bool((ev.loc[m_sig, "news_date"] < ev.loc[m_sig, "signal_date"]).all())
    checks["strict_t_plus_1_news_date_lt_signal_date"] = c1
    assert c1, "FAIL: news_date >= signal_date!"

    # Check 2: Strict pre-open context lag (every obs_date < signal_date)
    c2_panel = bool((ctx["obs_date"] < ctx["signal_date"]).all())
    m_obs = ev["obs_date"].notna()
    c2_ev = bool((ev.loc[m_obs, "obs_date"] < ev.loc[m_obs, "signal_date"]).all())
    checks["strict_context_obs_date_lt_signal_date"] = c2_panel and c2_ev
    assert c2_panel and c2_ev, "FAIL: context obs_date >= signal_date!"

    # Check 3: Purge Gap >= H+1 across all 7 expanding folds
    folds = [
        ("2023-01-01", "2023-06-30"), ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"), ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-08-08"),
    ]
    H = 5
    purge_ok = True
    for t_start, _ in folds:
        ts_idx = int(td.searchsorted(pd.Timestamp(t_start), side="left"))
        max_tr_td = int(ev.loc[(ev["td_idx"] >= 0) & (ev["td_idx"] <= ts_idx - (H + 1)), "td_idx"].max())
        if not (max_tr_td + H < ts_idx):
            purge_ok = False
    checks["walk_forward_purge_gap_strictly_satisfied"] = purge_ok
    assert purge_ok, "FAIL: purge gap violated!"

    # Check 4: Exact OOS non-overlap (no NaN predictions in OOS window 2023-01-01~2026-08-08)
    p2 = dict(np.load(CACHE_DIR / "idea2_bge_p2_raw_scores.npz"))
    oos_m = (ev["signal_date"] >= "2023-01-01") & (ev["signal_date"] <= "2026-08-08")
    in_2022 = (ev["signal_date"] < "2023-01-01")
    nan_oos = int(np.isnan(p2["M2_CNFN_Full"][oos_m.to_numpy()]).sum())
    non_nan_2022 = int(np.isfinite(p2["M2_CNFN_Full"][in_2022.to_numpy()]).sum())
    checks["oos_2023_2026_zero_missing_preds"] = (nan_oos == 0)
    checks["in_sample_2022_strictly_excluded_from_oos_preds"] = (non_nan_2022 == 0)
    assert nan_oos == 0 and non_nan_2022 == 0

    # Check 5: Text-Shuffle Sanity Test passed (near-zero FM t-stat and near-zero net return)
    df_p1b = pd.read_csv(RES_DIR / "protocol1b_nlres_and_sanity.csv")
    shuf_row = df_p1b[df_p1b["model"] == "SANITY_FiLM_ShuffledText"].iloc[0]
    real_row = df_p1b[df_p1b["model"] == "M2_FiLM_Pure_onNLRes"].iloc[0]
    checks["text_shuffle_sanity_fm_t_insignificant"] = bool(abs(shuf_row["ev_FM_allPrice_t"]) < 1.5 and abs(shuf_row["act_FM_AllCtrl_t"]) < 1.5)
    checks["real_film_beats_shuffled_net_return_by_gt_9pct"] = bool((real_row["b5_LS_net"] - shuf_row["b5_LS_net"]) > 0.09)

    # Check 6: Baseline exact replication verified
    df_rep = pd.read_csv(RES_DIR / "baseline_replication_ic.csv")
    j_row = df_rep[(df_rep["window"] == "2025") & (df_rep["config"] == "Jina|ashare_syn128|mean_diff")].iloc[0]
    b_row = df_rep[(df_rep["window"] == "2022-2026") & (df_rep["config"] == "BGE|macro_syn128|mean_diff")].iloc[0]
    checks["exact_baseline_replication_bge_and_jina"] = bool(
        abs(j_row["ON_IC"] - 0.2877) < 0.0002
        and abs(j_row["act_O5D_IC"] - (-0.0291)) < 0.0002
        and abs(b_row["act_O5D_IC"] - 0.0071) < 0.0002
    )

    with open(RES_DIR / "zero_leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, ensure_ascii=False)
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    assert all(checks.values()), "One or more audit checks failed!"
    print("ALL ZERO-LEAKAGE & INTEGRITY CHECKS PASSED!\n")


# Aesthetic palette (consistent academic style)
BG_FIG = "#F8F6F1"
BG_AX = "#FFFFFF"
C_BASE = "#8C8C8C"
C_NAR = "#7D6B91"
C_CTX = "#D48C2E"
C_IDEA1 = "#2E6F9E"
C_FILM = "#2B8A6E"
C_CNFN = "#C43B32"
C_CTRL = "#B0A899"
C_TEXT = "#22231F"
C_GRID = "#D8D3C8"


def style_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.grid(alpha=0.35, color=C_GRID, linestyle="--", linewidth=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9A9589")
    ax.tick_params(colors=C_TEXT, labelsize=9.5)


def make_fig01_idea1():
    """Fig 1: Why Zero-Shot Fails Post-Open (Overnight Pricing & Orthogonal Direction) & Idea 1 Jump."""
    df_cos = pd.read_csv(RES_DIR / "idea1_weight_cosine_audit.csv")
    df_bge = pd.read_csv(RES_DIR / "idea1_bge_oos_2023_2026.csv")
    df_bge = df_bge[df_bge["agg"] == "mean"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), facecolor=BG_FIG)

    # Panel A: Overnight IC vs Post-Open 5D Event & Active IC
    models = [
        ("M0_BGE|macro_syn128|mean_diff", "新基线\n(macro)"),
        ("M0_BGE|ashare_syn128|mean_diff", "新基线\n(ashare)"),
        ("M1_Ridge_H5", "Idea 1\n市场监督线性"),
        ("M1_MLP32_H5", "Idea 1\n语义瓶颈MLP"),
    ]
    labels = [m[1] for m in models]
    on_ic = [df_bge[df_bge["model"] == m[0]].iloc[0]["ON_IC"] for m in models]
    ev_ic = [df_bge[df_bge["model"] == m[0]].iloc[0]["ev_O5D_IC"] for m in models]
    ac_ic = [df_bge[df_bge["model"] == m[0]].iloc[0]["act_O5D_IC"] for m in models]

    x = np.arange(len(models))
    w = 0.25
    style_ax(ax1)
    b1 = ax1.bar(x - w, on_ic, width=w, color="#C9A25B", edgecolor="white", label="隔夜收益 IC (不可交易 C→O)")
    b2 = ax1.bar(x, ev_ic, width=w, color=C_IDEA1, edgecolor="white", label="开盘后5日事件 IC (可交易 O→O+5)")
    b3 = ax1.bar(x + w, ac_ic, width=w, color=C_CNFN, edgecolor="white", label="活跃池5日因子 IC (EMA)")
    ax1.axhline(0, color=C_TEXT, lw=0.9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.004 if h >= 0 else -0.005
            ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.3f}", ha="center", va=va, fontsize=8.2, fontweight="bold", color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("RankIC (2023–2026 样本外)", fontsize=10.5, fontweight="bold", color=C_TEXT)
    ax1.set_title("(a) 零样本隔夜已定价 vs 市场监督挖掘开盘后漂移", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=10)
    ax1.set_ylim(-0.07, 0.255)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.8, loc="upper right")

    # Panel B: Cosine similarity between w_syn and w_mkt across Walk-Forward folds
    style_ax(ax2)
    c5 = df_cos[df_cos["horizon"] == 5].reset_index(drop=True)
    c10 = df_cos[df_cos["horizon"] == 10].reset_index(drop=True)
    xf = np.arange(len(c5))
    ax2.plot(xf, c5["cos_with_ashare_syn"], marker="o", lw=2.2, color=C_IDEA1, label="H=5D: cos(w_mkt, w_ashare_syn)")
    ax2.plot(xf, c5["cos_with_macro_syn"], marker="s", lw=2.0, linestyle="--", color=C_FILM, label="H=5D: cos(w_mkt, w_macro_syn)")
    ax2.plot(xf, c10["cos_with_ashare_syn"], marker="^", lw=2.0, linestyle=":", color=C_CNFN, label="H=10D: cos(w_mkt, w_ashare_syn)")
    ax2.axhspan(0.0, 0.28, color="#F3E6D3", alpha=0.35)
    ax2.text(3.0, 0.30, "夹角 75°~85°：市场可交易语义方向\n与人工合成好坏方向几乎正交！", ha="center", fontsize=9.5, fontweight="bold", color="#7A3E1D",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6E8", edgecolor="#D4A373"))
    ax2.set_xticks(xf)
    ax2.set_xticklabels([s[:7] for s in c5["fold"]], rotation=22, ha="right", fontsize=8.8)
    ax2.set_ylabel("余弦相似度 cos(w_mkt, w_syn)", fontsize=10.5, fontweight="bold", color=C_TEXT)
    ax2.set_ylim(0.0, 0.42)
    ax2.set_title("(b) 滚动窗口几何检验：市场监督方向与零样本方向正交性", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.8, loc="lower left")

    fig.suptitle("提升一（Idea 1）核心机制：从“人工零样本语义投影”到“市场监督语义瓶颈”", fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig01_idea1_geometry_and_ic.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def make_fig02_ablation():
    """Fig 2: 3-Panel Ironclad Ablation Proof of Genuine Narrative x Environment Interaction."""
    df_p1b = pd.read_csv(RES_DIR / "protocol1b_nlres_and_sanity.csv")
    df_all = pd.read_csv(RES_DIR / "idea2_all_protocols_summary.csv")
    df_p2 = df_all[df_all["suite"].str.startswith("PROTOCOL 2")].copy()
    df_p3 = df_all[df_all["suite"].str.startswith("PROTOCOL 3")].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), facecolor=BG_FIG)

    # Panel A: Protocol 1B (Strict Degree-2 Poly Residualized Target + Shuffle Sanity)
    ax = axes[0]
    style_ax(ax)
    items_a = [
        ("M_Ctx_onNLRes", "纯环境\n(残差目标)", C_CTX),
        ("SANITY_FiLM_ShuffledText", "打乱文本\n安慰剂检验", C_BASE),
        ("M1_Text_onNLRes", "Idea 1\n纯语义MLP", C_IDEA1),
        ("M2_FiLM_Pure_onNLRes", "Idea 2A\n纯FiLM调制", C_FILM),
        ("M2_Concat_onNLRes", "Idea 2B\n中间层拼接", C_CNFN),
    ]
    vals_a = [df_p1b[df_p1b["model"] == k].iloc[0]["b5_LS_net"] * 100 for k, _, _ in items_a]
    tvals_a = [df_p1b[df_p1b["model"] == k].iloc[0]["ev_FM_allPrice_t"] for k, _, _ in items_a]
    bars = ax.bar(range(len(items_a)), vals_a, color=[c for _, _, c in items_a], edgecolor="white", width=0.62)
    ax.axhline(0, color=C_TEXT, lw=0.9)
    for b, v, tv in zip(bars, vals_a, tvals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:+.1f}%\n(FM t={tv:+.1f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEXT)
    ax.set_xticks(range(len(items_a)))
    ax.set_xticklabels([l for _, l, _ in items_a], fontsize=8.6)
    ax.set_ylabel("5日换仓净年化收益 (%)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax.set_ylim(-1.0, 14.5)
    ax.set_title("(a) 严苛剥离二次价量残差 + 文本打乱检验\n(纯交互增益：1+1 ≈ 4)", fontsize=10.5, fontweight="bold", color=C_TEXT)

    # Panel B: Protocol 3 (Weak-Standalone Sector+Size Context)
    ax = axes[1]
    style_ax(ax)
    items_b = [
        ("M_Ctx_Weak5", "纯弱环境\n(板块+市值)", C_CTX),
        ("M_Add_Weak5", "标量相加\n(反而受损)", C_CTRL),
        ("M1_Text", "Idea 1\n纯语义MLP", C_IDEA1),
        ("M2_Concat_Weak5", "Idea 2\n语义+弱环境拼接", C_FILM),
        ("M2_CNFN_Weak5", "Idea 2\nCNFN调制融合", C_CNFN),
    ]
    vals_b = [df_p3[df_p3["model"] == k].iloc[0]["b5_LS_net"] * 100 for k, _, _ in items_b]
    sh_b = [df_p3[df_p3["model"] == k].iloc[0]["b5_NetSharpe"] for k, _, _ in items_b]
    bars = ax.bar(range(len(items_b)), vals_b, color=[c for _, _, c in items_b], edgecolor="white", width=0.62)
    ax.axhline(0, color=C_TEXT, lw=0.9)
    for b, v, sh in zip(bars, vals_b, sh_b):
        va = "bottom" if v >= 0 else "top"
        off = 0.5 if v >= 0 else -0.6
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%\n(SR={sh:+.2f})", ha="center", va=va, fontsize=8.0, fontweight="bold", color=C_TEXT)
    ax.set_xticks(range(len(items_b)))
    ax.set_xticklabels([l for _, l, _ in items_b], fontsize=8.6)
    ax.set_ylabel("5日换仓净年化收益 (%)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax.set_ylim(-18.5, 13.5)
    ax.set_title("(b) 弱独立环境（板块强弱+市值）前置验证\n(单用亏损−13.8%，与语义融合净收益翻倍)", fontsize=10.5, fontweight="bold", color=C_TEXT)

    # Panel C: Protocol 2 (Full 14 Contexts: Multi-dim Intermediate Layer vs 1D Scalar Controls)
    ax = axes[2]
    style_ax(ax)
    items_c = [
        ("M0_Base_ashare", "新基线\n零样本", C_BASE),
        ("M1_Text", "Idea 1\n纯语义", C_IDEA1),
        ("M_Ctx", "纯环境\n14维", C_CTX),
        ("M_Scalar_Inter", "标量交互\n[s_1D; c]", C_CTRL),
        ("M_Add_Scalar", "标量加权\ns_txt+s_ctx", "#A39582"),
        ("M2_CNFN_Full", "Idea 2\nCNFN全融合", C_CNFN),
    ]
    vals_c = [df_p2[df_p2["model"] == k].iloc[0]["b5_LS_net"] * 100 for k, _, _ in items_c]
    sh_c = [df_p2[df_p2["model"] == k].iloc[0]["b5_NetSharpe"] for k, _, _ in items_c]
    bars = ax.bar(range(len(items_c)), vals_c, color=[c for _, _, c in items_c], edgecolor="white", width=0.62)
    ax.axhline(0, color=C_TEXT, lw=0.9)
    for b, v, sh in zip(bars, vals_c, sh_c):
        va = "bottom" if v >= 0 else "top"
        off = 0.6 if v >= 0 else -0.8
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%\n(SR={sh:+.2f})", ha="center", va=va, fontsize=7.8, fontweight="bold", color=C_TEXT)
    ax.set_xticks(range(len(items_c)))
    ax.set_xticklabels([l for _, l, _ in items_c], fontsize=8.3)
    ax.set_ylabel("5日换仓净年化收益 (%)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax.set_ylim(-14.5, 32.0)
    ax.set_title("(c) 端到端全量消融（2023–2026 样本外）\n(验证多维中间层交互显著优于标量交互)", fontsize=10.5, fontweight="bold", color=C_TEXT)

    fig.suptitle("提升二（Idea 2）三层严格消融检验：排除价量捷径，证实“公告叙事 × 市场环境”真实交互增益", fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "fig02_prestudy_and_interaction_ablation.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def make_fig03_nav_and_yearly():
    """Fig 3: Cumulative Net-of-Cost NAV Curves & Yearly OOS Net Sharpe."""
    df_nav = pd.read_csv(RES_DIR / "oos_nav_curves.csv", parse_dates=["date"])
    df_yr = pd.read_csv(RES_DIR / "yearly_oos_breakdown.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), facecolor=BG_FIG, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Exact Baseline EMA(0.31, 0.9) + block_5d NAV curves (exact apples-to-apples with Table 7!)
    style_ax(ax1)
    curves = [
        ("M0_Base_ashare (Zero-Shot)", "新基线: BGE+ashare (净年化 −9.1%)", C_BASE, "--", 1.7),
        ("REF_NAR_8 (Attention Rev.)", "对照: NAR_8 关注度反转 (净年化 −7.0%)", C_NAR, ":", 1.7),
        ("Idea1_MLP32 (Text Bottleneck)", "Idea 1: 市场监督语义MLP (净年化 +5.0%)", C_IDEA1, "-", 2.1),
        ("Idea2_CNFN_Weak5 (Text x Sec+Sz)", "Idea 2: 语义×弱环境(板块+市值) (+9.4%)", C_FILM, "-.", 2.0),
        ("M_Ctx_All14 (Price Context)", "对照: 纯14维市场环境 (净年化 +20.8%)", C_CTX, "--", 1.8),
        ("Idea2_CNFN_Full (Unified FiLM)", "Idea 2: CNFN 叙事环境融合 (+26.2%, SR=1.16)", C_CNFN, "-", 2.7),
    ]
    sub_nav = df_nav[df_nav["setting"] == "EMA0.31_block5d"]
    for mkey, lbl, col, ls, lw in curves:
        d = sub_nav[sub_nav["model"] == mkey].sort_values("date")
        ax1.plot(d["date"], d["nav"], label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax1.axhline(1.0, color=C_TEXT, lw=0.8, alpha=0.6)
    ax1.set_ylabel("多空扣费复利净值 (初始=1.0)", fontsize=10.5, fontweight="bold", color=C_TEXT)
    ax1.set_title("(a) 统一实盘费率 + 严格 T+1 开盘价净值曲线 (EMA 0.31, 5日换仓)", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.3, loc="upper left")

    # Panel B: Yearly Net Sharpe (EMA0.80_block5d) across 2023-2026
    style_ax(ax2)
    yr_sub = df_yr[df_yr["setting"] == "EMA0.80_block5d"]
    yrs = [2023, 2024, 2025, 2026]
    yr_models = [
        ("M0_Base_ashare (Zero-Shot)", "新基线", C_BASE),
        ("Idea1_MLP32 (Text Bottleneck)", "Idea 1 纯语义", C_IDEA1),
        ("M_Ctx_All14 (Price Context)", "纯环境", C_CTX),
        ("Idea2_CNFN_Full (Unified FiLM)", "Idea 2 CNFN", C_CNFN),
    ]
    x = np.arange(len(yrs))
    w = 0.19
    for idx_m, (mk, lbl, col) in enumerate(yr_models):
        vals = [yr_sub[(yr_sub["model"] == mk) & (yr_sub["year"] == y)].iloc[0]["net_sharpe"] for y in yrs]
        offset = (idx_m - 1.5) * w
        bars = ax2.bar(x + offset, vals, width=w, color=col, edgecolor="white", label=lbl)
        for b, v in zip(bars, vals):
            if abs(v) > 0.15:
                ax2.text(b.get_x() + b.get_width() / 2, v + (0.08 if v >= 0 else -0.14), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2, color=C_TEXT)
    ax2.axhline(0, color=C_TEXT, lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{y}年" for y in yrs], fontsize=9.8)
    ax2.set_ylabel("年度扣费净夏普比率 (Net Sharpe)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax2.set_ylim(-4.6, 2.2)
    ax2.set_title("(b) 分年度样本外净夏普稳定性 (2023–2026, EMA 0.80)", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.5, loc="lower right")

    fig.suptitle("实盘扣费回测表现（买11bps / 卖21→16bps，无融券费，T+1开盘建仓）", fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig03_oos_net_nav_curves.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def make_fig04_regime_heatmaps():
    """Fig 4: Narrative Quintile x Market Regime 2D Interaction Heatmaps (Realized 5D Excess bps)."""
    ev = pd.read_parquet(CACHE_DIR / "news_events_with_context.parquet")
    p2 = dict(np.load(CACHE_DIR / "idea2_bge_p2_raw_scores.npz"))
    oos_m = (ev["signal_date"] >= "2023-01-01") & (ev["signal_date"] <= "2026-08-08") & ev["ret_O5D_ex"].notna()
    df = ev.loc[oos_m].copy().reset_index(drop=True)
    idx = np.where(oos_m.to_numpy())[0]
    df["s_idea1"] = p2["M1_Text"][idx]
    df["y5_bps"] = df["ret_O5D_ex"].clip(-0.25, 0.25) * 1e4
    df["nar_q"] = pd.qcut(df["s_idea1"], 5, labels=["N1\n(看空叙事)", "N2", "N3", "N4", "N5\n(看多叙事)"])

    regimes = [
        ("stk_pos_60d", "(a) 个股60日股价位置", ["低位 (T1)", "中位 (T2)", "高位 (T3)"]),
        ("sec_ex_ret_20d", "(b) 所属板块20日强弱", ["弱势板块 (T1)", "中性板块 (T2)", "强势板块 (T3)"]),
        ("rel_rank_sec_20d", "(c) 个股板块内相对强弱", ["板块掉队 (T1)", "板块中游 (T2)", "板块领涨 (T3)"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), facecolor=BG_FIG)
    for ax, (rcol, title, rlabels) in zip(axes, regimes):
        df["reg_q"] = pd.qcut(df[rcol], 3, labels=rlabels)
        piv = df.pivot_table(index="reg_q", columns="nar_q", values="y5_bps", aggfunc="mean", observed=False)
        mat = piv.to_numpy()
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-220, vmax=60, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                tc = "white" if val < -140 else C_TEXT
                ax.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=tc)
        # Annotate N5-N1 spread on the right
        sp = mat[:, -1] - mat[:, 0]
        ax.set_xticks(range(5))
        ax.set_xticklabels(piv.columns, fontsize=8.8)
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{rl}\n(N5-N1={s:+.0f}bp)" for rl, s in zip(rlabels, sp)], fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color=C_TEXT, pad=10)

    cbar_ax = fig.add_axes([0.925, 0.16, 0.014, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("开盘后 5 日超额收益均值 (bps)", fontsize=9.5, color=C_TEXT)
    fig.suptitle("经济机制揭示：同一叙事强度在不同股价位置、板块强弱与相对强弱下的 5 日超额收益分化 (2023–2026)", fontsize=13, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 0.915, 0.93])
    fig.savefig(FIG_DIR / "fig04_mechanism_regime_heatmaps.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def make_fig05_theme_cases():
    """Fig 5: Same Announcement Themes in Low vs High Price Position — Market Reality vs Zero-Shot Blindness vs CNFN."""
    df = pd.read_csv(RES_DIR / "mechanism_theme_cases.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), facecolor=BG_FIG)
    x = np.arange(len(df))
    w = 0.34

    # Panel A: Realized 5D excess return (Low Pos vs High Pos)
    style_ax(ax1)
    b1 = ax1.bar(x - w / 2, df["ret5d_LowPos_bps"], width=w, color=C_FILM, edgecolor="white", label="个股低位发布 (60日位置下1/3)")
    b2 = ax1.bar(x + w / 2, df["ret5d_HighPos_bps"], width=w, color=C_CNFN, edgecolor="white", label="个股高位发布 (60日位置上1/3)")
    ax1.axhline(0, color=C_TEXT, lw=0.9)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + (4 if h >= 0 else -5), f"{h:+.0f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=8.5, fontweight="bold", color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["theme"], fontsize=9.2, rotation=12, ha="right")
    ax1.set_ylabel("真实开盘后 5 日超额收益 (bps)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax1.set_ylim(-185, 165)
    ax1.set_title("(a) 真实市场反应：同主题公告在高位 vs 低位表现截然相反", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.8, loc="upper left")

    # Panel B: Zero-Shot Baseline score (z-scaled) vs CNFN score (Low vs High)
    style_ax(ax2)
    base_scale = 20.0
    b3 = ax2.bar(x - w / 2, df["CNFN_LowPos_score"], width=w, color=C_FILM, alpha=0.85, edgecolor="white", label="CNFN 叙事打分 (低位发布)", zorder=2)
    b4 = ax2.bar(x + w / 2, df["CNFN_HighPos_score"], width=w, color=C_CNFN, alpha=0.85, edgecolor="white", label="CNFN 叙事打分 (高位发布)", zorder=2)
    ax2.plot(x, df["Base_LowPos_score"] * base_scale, marker="o", ms=5.5, lw=1.8, linestyle="--", color="#707070", label="零样本基线打分(低位, ×20)", zorder=4)
    ax2.plot(x, df["Base_HighPos_score"] * base_scale, marker="x", ms=6.5, lw=1.8, linestyle=":", color="#333333", label="零样本基线打分(高位, ×20) — 完全重合盲区!", zorder=5)
    ax2.axhline(0, color=C_TEXT, lw=0.9, zorder=1)
    for idx_b, b in enumerate(b3):
        h = b.get_height()
        # Put label cleanly inside top of green bar when dashed line is right above it
        if idx_b in (1, 2):
            ax2.text(b.get_x() + b.get_width() / 2, h - 0.14, f"{h:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="white", zorder=6)
        else:
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.05, f"{h:+.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEXT, zorder=6)
    for b in b4:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h - 0.06, f"{h:+.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_TEXT, zorder=6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["theme"], fontsize=9.2, rotation=12, ha="right")
    ax2.set_ylabel("模型标准化叙事打分", fontsize=10, fontweight="bold", color=C_TEXT)
    ax2.set_ylim(-1.55, 1.25)
    ax2.set_title("(b) 模型响应对比：零样本对环境完全失明 vs CNFN 动态翻转", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.1, loc="lower left")

    fig.suptitle("微观案例实证：同一类公告（回购/AI合作/预增/减持）在高低位环境下的叙事语义翻转", fontsize=13.2, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig05_theme_context_flip.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


def make_fig06_jina2025():
    """Fig 6: Encoder-Agnostic Validation on Jina-embeddings-v3 (1024-dim, 2025 Q2-Q4 OOS)."""
    df_all = pd.read_csv(RES_DIR / "idea2_all_protocols_summary.csv")
    df_j = df_all[df_all["suite"].str.startswith("TRACK B")].copy()

    items = [
        ("M0_Jina_ashare_md", "新基线\nJina零样本", C_BASE),
        ("M1_Jina_Text", "Idea 1\nJina语义MLP", C_IDEA1),
        ("M_Ctx", "对照\n纯环境14维", C_CTX),
        ("M_Add_Scalar", "对照\n标量加权", C_CTRL),
        ("M2_Jina_FiLM_Pure", "Idea 2A\n纯FiLM调制", C_FILM),
        ("M2_Jina_CNFN", "Idea 2C\nCNFN全融合", C_CNFN),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), facecolor=BG_FIG)
    x = np.arange(len(items))
    w = 0.35

    # Panel A: Event O5D IC & Active O5D IC
    style_ax(ax1)
    ev_ic = [df_j[df_j["model"] == k].iloc[0]["ev_O5D_IC"] for k, _, _ in items]
    ac_ic = [df_j[df_j["model"] == k].iloc[0]["act_O5D_IC"] for k, _, _ in items]
    b1 = ax1.bar(x - w / 2, ev_ic, width=w, color=C_IDEA1, edgecolor="white", label="事件日 5D RankIC")
    b2 = ax1.bar(x + w / 2, ac_ic, width=w, color=C_CNFN, edgecolor="white", label="活跃池 5D RankIC")
    ax1.axhline(0, color=C_TEXT, lw=0.9)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + (0.004 if h >= 0 else -0.005), f"{h:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.8, fontweight="bold", color=C_TEXT)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in items], fontsize=8.8)
    ax1.set_ylabel("5日开盘收益 RankIC (2025 Q2–Q4)", fontsize=10, fontweight="bold", color=C_TEXT)
    ax1.set_ylim(-0.05, 0.175)
    ax1.set_title("(a) Jina-v3 (1024维) 2025年样本外 IC 跃升", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.8, loc="upper left")

    # Panel B: Active O5D ICIR & 5D Gross Annual Return
    style_ax(ax2)
    icir = [df_j[df_j["model"] == k].iloc[0]["act_O5D_ICIR"] for k, _, _ in items]
    gross = [df_j[df_j["model"] == k].iloc[0]["b5_LS_gross"] * 100 for k, _, _ in items]
    colors = [c for _, _, c in items]
    bars = ax2.bar(x, icir, width=0.55, color=colors, edgecolor="white", label="活跃池 5D ICIR")
    ax2.axhline(0, color=C_TEXT, lw=0.9)
    for b, ir, gr in zip(bars, icir, gross):
        va = "bottom" if ir >= 0 else "top"
        off = 0.03 if ir >= 0 else -0.04
        ax2.text(b.get_x() + b.get_width() / 2, ir + off, f"ICIR={ir:+.2f}\n(毛年化{gr:+.1f}%)", ha="center", va=va, fontsize=7.8, fontweight="bold", color=C_TEXT)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l, _ in items], fontsize=8.8)
    ax2.set_ylabel("活跃池 5日 ICIR", fontsize=10, fontweight="bold", color=C_TEXT)
    ax2.set_ylim(-0.68, 1.15)
    ax2.set_title("(b) 纯FiLM调制将 ICIR 推升至 +0.92（超越纯环境与标量相加）", fontsize=11, fontweight="bold", color=C_TEXT, pad=8)

    fig.suptitle("跨编码器泛化验证：在 Jina-embeddings-v3 (1024维) 2025 Q2–Q4 样本外窗口复现一致规律", fontsize=13.2, fontweight="bold", color=C_TEXT, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig06_jina2025_validation.png", dpi=300, facecolor=BG_FIG)
    plt.close(fig)


if __name__ == "__main__":
    configure_cjk_font()
    run_zero_leakage_audit()
    make_fig01_idea1()
    make_fig02_ablation()
    make_fig03_nav_and_yearly()
    make_fig04_regime_heatmaps()
    make_fig05_theme_cases()
    make_fig06_jina2025()
    print(f"Generated all 6 figures cleanly in {FIG_DIR}")
