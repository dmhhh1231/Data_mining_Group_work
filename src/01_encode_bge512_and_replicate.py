"""
01_encode_bge512_and_replicate.py
1. Uses Apple Silicon MPS + local BAAI/bge-small-zh-v1.5 with exact baseline settings
   (do_lower_case=True, max_length=512, CLS pooling, L2 normalize) to encode all 220,544 news
   from the new baseline (2022-01-01 ~ 2026-08-08).
2. Replicates the teammate's new baseline tables (Table 3, Table 4, Table 5, Table 7)
   under the exact agreed strict T+1 timing (all day-T news -> strictly next trading day D > T,
   enter Open[D], exit Open[D+k]) and exact net-cost schedule (Buy 11 bps, Sell 21/16 bps).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import config as cfg
BASE_REPO = cfg.find_base_repo()
PROJ_DIR = cfg.PROJ_DIR
CACHE_DIR = cfg.CACHE_DIR
RES_DIR = cfg.RES_DIR
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_REPO / "src"))
import calculate_factor as cf


def load_news_all() -> pd.DataFrame:
    files = sorted(cf.PROCESSED_DATA_DIR.glob("*.csv"))
    dfs = [
        pd.read_csv(f, usecols=["title", "content", "time", "related_code"], dtype=str, keep_default_na=False)
        for f in files
    ]
    df = pd.concat(dfs, ignore_index=True)
    df["related_code"] = df["related_code"].str.strip()
    df = df[df["related_code"] != ""].reset_index(drop=True)
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df = df[(df["date"] >= cf.START_DATE) & (df["date"] <= cf.END_DATE)].reset_index(drop=True)
    return df


def encode_bge_512(texts: list[str], out_path: Path, batch_size: int = 256) -> np.ndarray:
    if out_path.exists():
        emb = np.load(out_path)
        if emb.shape == (len(texts), 512):
            print(f"Loaded cached exact BGE-512 embeddings: {out_path} {emb.shape}")
            return emb

    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Encoding {len(texts):,} news with BAAI/bge-small-zh-v1.5 (max_length=512, lower=True) on {device}...")
    model_path = snapshot_download("BAAI/bge-small-zh-v1.5", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, do_lower_case=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

    n = len(texts)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i].lower() for i in order]

    out_sorted = np.empty((n, 512), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = sorted_texts[start:end]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16) if device.type in ("cuda", "mps") else torch.no_grad():
                outputs = model(**enc)
                cls_emb = F.normalize(outputs.last_hidden_state[:, 0].float(), p=2, dim=-1)
            out_sorted[start:end] = cls_emb.cpu().numpy().astype(np.float32)
            if ((start // batch_size) % 150 == 0) or (end == n):
                el = time.time() - t0
                print(f"  {end:7,}/{n:,} ({end/n:5.1%}) | {end/max(el,1e-6):6.0f} docs/s | elapsed {el:5.1f}s", flush=True)

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    np.save(out_path, out)
    print(f"Saved {out_path} {out.shape} in {time.time()-t0:.1f}s")
    return out


def assign_strict_next_td(time_series: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Strict T+1 rule agreed in chat screenshot & final report Section 1.1:
    All news published on natural day T -> first trading day strictly > T.
    """
    d = pd.to_datetime(time_series).dt.normalize().to_numpy()
    pos = trading_days.searchsorted(d, side="right")
    out = pd.Series(pd.NaT, index=time_series.index, dtype="datetime64[ns]")
    valid = pos < len(trading_days)
    out.loc[valid] = trading_days[pos[valid]].to_numpy()
    return out


def nw_tstat(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return float("nan")
    mu = x.mean()
    xc = x - mu
    var = np.dot(xc, xc) / n
    for l in range(1, lag + 1):
        var += 2.0 * (1.0 - l / (lag + 1.0)) * (np.dot(xc[l:], xc[:-l]) / n)
    return float(mu / np.sqrt(max(var, 1e-18) / n))


def eval_ic_matrix(m: np.ndarray, rmat: np.ndarray, mask: np.ndarray, lag: int, min_n: int = 50):
    ics, sps = [], []
    for t in range(m.shape[1]):
        a = mask[:, t] & np.isfinite(m[:, t]) & np.isfinite(rmat[:, t])
        n = int(a.sum())
        if n < min_n:
            continue
        x, y = m[a, t], rmat[a, t]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        ic = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
        if np.isfinite(ic):
            ics.append(ic)
            ro = rankdata(x, method="ordinal")
            q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
            sps.append((y[q == 4].mean() - y[q == 0].mean()) * 1e4)
    arr = np.asarray(ics, dtype=float)
    ic_mean = float(arr.mean())
    icir = float(arr.mean() / arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    return ic_mean, nw_tstat(arr, lag), icir, float(np.mean(sps)), len(arr)


def run_net_backtest(factor_m: np.ndarray, open_p: pd.DataFrame, active_mask: np.ndarray, sig_dates: pd.DatetimeIndex, freq: str = "daily"):
    step = {"daily": 1, "block_5d": 5, "block_10d": 10}[freq]
    ret_df = (open_p.shift(-step) / open_p - 1.0).reindex(sig_dates).to_numpy().T
    n_stocks, T = factor_m.shape
    w_long_prev = np.zeros(n_stocks)
    w_short_prev = np.zeros(n_stocks)
    ls_gross, ls_net, le_gross, le_net, costs, turn_l, turn_s = [], [], [], [], [], [], []
    stamp_cut = pd.Timestamp("2023-08-28")
    for t in range(0, T, step):
        dt = sig_dates[t]
        a = active_mask[:, t] & np.isfinite(factor_m[:, t]) & np.isfinite(ret_df[:, t])
        n = int(a.sum())
        if n < 50:
            continue
        x = factor_m[a, t]
        ro = rankdata(x, method="ordinal")
        q = np.minimum(np.floor((ro - 1) * 5 / n).astype(int), 4)
        idx = np.where(a)[0]
        w_l = np.zeros(n_stocks)
        w_s = np.zeros(n_stocks)
        l_idx = idx[q == 4]
        s_idx = idx[q == 0]
        w_l[l_idx] = 1.0 / len(l_idx)
        w_s[s_idx] = 1.0 / len(s_idx)

        c_buy = 0.0011
        c_sell = 0.0021 if dt < stamp_cut else 0.0016
        inc_l = np.maximum(w_l - w_long_prev, 0.0).sum()
        dec_l = np.maximum(w_long_prev - w_l, 0.0).sum()
        inc_s = np.maximum(w_s - w_short_prev, 0.0).sum()
        dec_s = np.maximum(w_short_prev - w_s, 0.0).sum()
        cost_l = c_buy * inc_l + c_sell * dec_l
        cost_s = c_sell * inc_s + c_buy * dec_s

        r = np.nan_to_num(ret_df[:, t], nan=0.0)
        r_l = float(np.dot(w_l, r))
        r_s = float(np.dot(w_s, r))
        r_bm = float(ret_df[a, t].mean())

        ls_gross.append(r_l - r_s)
        ls_net.append((r_l - r_s) - (cost_l + cost_s))
        le_gross.append(r_l - r_bm)
        le_net.append((r_l - r_bm) - cost_l)
        costs.append(cost_l + cost_s)
        turn_l.append(0.5 * (inc_l + dec_l))
        turn_s.append(0.5 * (inc_s + dec_s))
        w_long_prev, w_short_prev = w_l, w_s

    ann = 252.0 / step
    ls_g, ls_n = np.asarray(ls_gross), np.asarray(ls_net)
    le_g, le_n = np.asarray(le_gross), np.asarray(le_net)
    sh_g = float(ls_g.mean() / ls_g.std(ddof=1) * np.sqrt(ann))
    sh_n = float(ls_n.mean() / ls_n.std(ddof=1) * np.sqrt(ann))
    nav = np.cumprod(1.0 + ls_n)
    dd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
    return {
        "freq": freq,
        "ls_gross_ann": float(ls_g.mean() * ann),
        "ls_net_ann": float(ls_n.mean() * ann),
        "gross_sharpe": sh_g,
        "net_sharpe": sh_n,
        "net_maxdd": dd,
        "le_gross_ann": float(le_g.mean() * ann),
        "le_net_ann": float(le_n.mean() * ann),
        "turn_l": float(np.mean(turn_l)),
        "turn_s": float(np.mean(turn_s)),
        "ann_cost": float(np.mean(costs) * ann),
        "n_periods": len(ls_n),
    }


def main():
    df_all = load_news_all()
    print(f"Loaded {len(df_all):,} news items ({df_all['date'].min().date()} ~ {df_all['date'].max().date()})")

    emb_bge = encode_bge_512(df_all["content"].tolist(), CACHE_DIR / "news_bge512.npy")

    # Load baseline prices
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

    def eval_window(window_name, df_sub, emb_sub, configs, d_start, d_end):
        sd = td[(td >= d_start) & (td <= d_end)]
        sig_d = assign_strict_next_td(df_sub["time"], td)
        in_ev = sig_d.notna() & (sig_d >= sd[0]) & (sig_d <= sd[-1]) & df_sub["related_code"].isin(code_set)
        ev_idx = np.where(in_ev.to_numpy())[0]
        base_df = pd.DataFrame({
            "Stkcd": df_sub["related_code"].to_numpy()[ev_idx],
            "signal_date": sig_d.to_numpy()[ev_idx],
        })
        cnt_m = (
            base_df.assign(c=1.0).groupby(["Stkcd", "signal_date"])["c"].sum()
            .unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
        )
        has_news = cnt_m > 0
        active = pd.DataFrame(cnt_m.T).rolling(5, min_periods=1).sum().T.to_numpy() > 0
        rets = {
            "ON": (open_p / close_p.shift(1) - 1.0).reindex(sd).to_numpy().T,
            "O1D": (open_p.shift(-1) / open_p - 1.0).reindex(sd).to_numpy().T,
            "O5D": (open_p.shift(-5) / open_p - 1.0).reindex(sd).to_numpy().T,
            "O10D": (open_p.shift(-10) / open_p - 1.0).reindex(sd).to_numpy().T,
        }

        ic_rows, bt_rows = [], []
        for name, sc in configs:
            if sc is None:
                # Special: NAR_8
                logc = np.log1p(cnt_m)
                ema_m = np.zeros_like(logc)
                ema_m[:, 0] = 0.2 * logc[:, 0]
                for t in range(1, logc.shape[1]):
                    ema_m[:, t] = 0.8 * ema_m[:, t - 1] + 0.2 * logc[:, t]
                ema_m = -ema_m
                ic_on, t_on, sp_on = np.nan, np.nan, np.nan
            else:
                raw_m = (
                    base_df.assign(v=sc[ev_idx]).groupby(["Stkcd", "signal_date"])["v"].sum()
                    .unstack("signal_date").reindex(index=codes, columns=sd).fillna(0.0).to_numpy()
                )
                ema_m = np.zeros_like(raw_m)
                ema_m[:, 0] = 0.9 * raw_m[:, 0]
                for t in range(1, raw_m.shape[1]):
                    ema_m[:, t] = 0.31 * ema_m[:, t - 1] + 0.9 * raw_m[:, t]
                ic_on, t_on, _, sp_on, _ = eval_ic_matrix(raw_m, rets["ON"], has_news, lag=1, min_n=20)

            ic1, t1, ir1, sp1, _ = eval_ic_matrix(ema_m, rets["O1D"], active, lag=1, min_n=50)
            ic5, t5, ir5, sp5, _ = eval_ic_matrix(ema_m, rets["O5D"], active, lag=5, min_n=50)
            ic10, t10, ir10, sp10, _ = eval_ic_matrix(ema_m, rets["O10D"], active, lag=10, min_n=50)
            ic_rows.append({
                "window": window_name, "config": name,
                "ON_IC": round(ic_on, 4) if np.isfinite(ic_on) else np.nan,
                "ON_sp_bps": round(sp_on, 1) if np.isfinite(sp_on) else np.nan,
                "act_O1D_IC": round(ic1, 4), "act_O1D_tNW": round(t1, 2), "act_O1D_ICIR": round(ir1, 3),
                "act_O5D_IC": round(ic5, 4), "act_O5D_tNW": round(t5, 2), "act_O5D_ICIR": round(ir5, 3),
                "act_O10D_IC": round(ic10, 4), "act_O10D_tNW": round(t10, 2), "act_O10D_ICIR": round(ir10, 3),
            })
            for freq in ("daily", "block_5d"):
                bt = run_net_backtest(ema_m, open_p, active, sd, freq=freq)
                bt["window"] = window_name
                bt["config"] = name
                bt_rows.append(bt)
        return ic_rows, bt_rows

    # 1. Full 2022-2026 BGE
    bge_dicts = {
        k: np.load(BASE_REPO / f"data/cache/jina_exp/bge_{k}.npy")
        for k in ["proto25", "macro_syn128", "ashare_syn128"]
    }
    bge_configs = [
        ("BGE|proto25|argmax_pair", cf.compute_total_interpretation(emb_bge, bge_dicts["proto25"], "argmax_pair")),
        ("BGE|macro_syn128|argmax_pair", cf.compute_total_interpretation(emb_bge, bge_dicts["macro_syn128"], "argmax_pair")),
        ("BGE|macro_syn128|mean_diff", cf.compute_total_interpretation(emb_bge, bge_dicts["macro_syn128"], "mean_diff")),
        ("BGE|ashare_syn128|mean_diff", cf.compute_total_interpretation(emb_bge, bge_dicts["ashare_syn128"], "mean_diff")),
        ("REF|NAR_8", None),
    ]
    ic_full, bt_full = eval_window("2022-2026", df_all, emb_bge, bge_configs, cf.START_DATE, cf.END_DATE)

    # 2. 2025 Jina-v3
    idx_25 = np.load(BASE_REPO / "data/cache/jina_exp/news_2025_idx.npy")
    df_25 = df_all.iloc[idx_25].reset_index(drop=True)
    emb_jina = np.asarray(np.load(BASE_REPO / "data/cache/jina_exp/news_2025_jina_cls.npy"), dtype=np.float32)
    jina_dicts = {
        k: np.load(BASE_REPO / f"data/cache/jina_exp/jina_classification_{k}.npy")
        for k in ["macro_syn128", "ashare_syn128"]
    }
    from sklearn.linear_model import LogisticRegression
    y128 = np.array([1] * 128 + [0] * 128)
    lr_ja = LogisticRegression(C=1.0, max_iter=1000).fit(jina_dicts["ashare_syn128"], y128)

    jina_configs = [
        ("Jina|macro_syn128|argmax_pair", cf.compute_total_interpretation(emb_jina, jina_dicts["macro_syn128"], "argmax_pair")),
        ("Jina|macro_syn128|mean_diff", cf.compute_total_interpretation(emb_jina, jina_dicts["macro_syn128"], "mean_diff")),
        ("Jina|ashare_syn128|mean_diff", cf.compute_total_interpretation(emb_jina, jina_dicts["ashare_syn128"], "mean_diff")),
        ("Jina|ashare_syn128|LR_C1", lr_ja.decision_function(emb_jina).astype(np.float32)),
        ("REF|NAR_8", None),
    ]
    ic_25, bt_25 = eval_window("2025", df_25, emb_jina, jina_configs, "2025-01-01", "2025-12-31")

    df_ic = pd.DataFrame(ic_full + ic_25)
    df_bt = pd.DataFrame(bt_full + bt_25)
    df_ic.to_csv(RES_DIR / "baseline_replication_ic.csv", index=False)
    df_bt.to_csv(RES_DIR / "baseline_replication_bt.csv", index=False)

    print("\n=== BASELINE REPLICATION: IC TABLE (Strict T+1) ===")
    print(df_ic.to_string(index=False))
    print("\n=== BASELINE REPLICATION: NET-COST BACKTEST TABLE (Strict T+1, Exact Costs) ===")
    bt_disp = df_bt.copy()
    for c in ["ls_gross_ann", "ls_net_ann", "net_maxdd", "le_gross_ann", "le_net_ann", "ann_cost"]:
        bt_disp[c] = bt_disp[c].map(lambda v: f"{v:+.2%}")
    bt_disp["net_sharpe"] = bt_disp["net_sharpe"].map(lambda v: f"{v:+.2f}")
    bt_disp["turn_l"] = bt_disp["turn_l"].map(lambda v: f"{v:.2f}")
    bt_disp["turn_s"] = bt_disp["turn_s"].map(lambda v: f"{v:.2f}")
    print(bt_disp[["window", "config", "freq", "ls_gross_ann", "ls_net_ann", "net_sharpe", "net_maxdd", "le_gross_ann", "le_net_ann", "turn_l", "turn_s", "ann_cost"]].to_string(index=False))


if __name__ == "__main__":
    main()
