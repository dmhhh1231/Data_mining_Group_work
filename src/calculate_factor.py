"""
因子构造流程：
1. 读取 data/processed_data 下的日频新闻，拼接成一个 DataFrame，并去掉 related_code 为空的行；
2. 用 BGE 中文句向量模型把每条新闻的 content 向量化，得到 df["embedding"]；
3. 从 data/synthetic_data 读取合成的利好/利空新闻样本（positive_news.csv / negative_news.csv 的 content 列），向量化为“字典向量”；
4. 每条新闻向量与每条字典向量求余弦距离 d，对应“解释度” = 1 / e^d；
5. 每条新闻的"总解释度"（相对情绪得分） = (利好解释度之和 - 利空解释度之和) / (利好解释度之和 + 利空解释度之和 + 1e-6)，收敛到 [-1, 1]；
6. 股票每天的"被哄抬度" = 当天与该股票有关新闻的总解释度之和（无新闻则为 0）；
7. 因子值按自然日递归：factor_t = 0.31 * factor_{t-1} + 0.9 * 被哄抬度_t，且 2022-01-01 当天所有股票的因子值为 0。

输出：data/factor 下按 {年}-{月}-{日}.csv 保存全市场股票每日因子值。
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "rawdata"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
FACTOR_DIR = DATA_DIR / "factor"
CACHE_DIR = DATA_DIR / "cache"
SYNTHETIC_DIR = DATA_DIR / "synthetic_data"

START_DATE = pd.Timestamp("2022-01-01")
END_DATE = pd.Timestamp("2026-08-08")

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")

# EMA 递归权重：factor_t = EMA_DECAY * factor_{t-1} + EMA_GAIN * 被哄抬度_t
EMA_DECAY = 0.31
EMA_GAIN = 0.9

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 从 data/synthetic_data 读取合成的利好/利空新闻样本作为情绪字典文本（用 content 列，与新闻 content 同语义空间）
def load_dict_texts():
    pos_df = pd.read_csv(SYNTHETIC_DIR / "positive_news.csv")
    neg_df = pd.read_csv(SYNTHETIC_DIR / "negative_news.csv")
    pos_texts = pos_df["content"].astype(str).tolist()
    neg_texts = neg_df["content"].astype(str).tolist()
    print(f"字典文本：利好 {len(pos_texts)} 条，利空 {len(neg_texts)} 条")
    return pos_texts, neg_texts


def _get_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device=EMBED_DEVICE)
    return model

def load_trade_dates():
    cache_path = CACHE_DIR / "trade_dates.csv"
    if cache_path.exists():
        td = pd.read_csv(cache_path, parse_dates=["trade_date"])["trade_date"]
    else:
        import akshare as ak

        td = pd.to_datetime(ak.calendar_trade_date_hist_sina()["trade_date"])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"trade_date": td}).to_csv(cache_path, index=False)
    return np.array(td.dt.normalize().values, dtype="datetime64[D]")


#去掉 related_code 为空的行
def read_news():
    files = sorted(PROCESSED_DATA_DIR.glob("*.csv"))
    dfs = []
    for f in files:
        dfs.append(
            pd.read_csv(
                f,
                usecols=["content", "time", "related_code"],
                dtype=str,
                keep_default_na=False,
            )
        )
    df = pd.concat(dfs, ignore_index=True)

    df["related_code"] = df["related_code"].str.strip()
    df = df[df["related_code"] != ""].reset_index(drop=True)

    # 前视偏差修复：收盘后(>=15:00)发布的新闻，最早下一交易日才可得，归到下一交易日
    times = pd.to_datetime(df["time"])
    trade_dates = load_trade_dates()
    base = times.dt.normalize()
    after_close = times.dt.hour >= 15
    base = base.where(~after_close, base + pd.Timedelta(days=1))
    pos = np.searchsorted(trade_dates, base.values.astype("datetime64[D]"), side="left")
    pos = np.clip(pos, 0, len(trade_dates) - 1)
    df["date"] = pd.to_datetime(trade_dates[pos])

    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].reset_index(drop=True)

    print(f"读取新闻完成：共 {len(df)} 条有效新闻（{START_DATE.date()} ~ {END_DATE.date()}）")
    return df


def _load_or_compute_news_embeddings(texts):
    cache_path = CACHE_DIR / "news_embeddings.npy"
    if cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == len(texts):
            print(f"加载缓存的新闻向量: {cache_path}")
            return cached
        print(f"缓存向量长度 {len(cached)} 与当前新闻 {len(texts)} 不匹配，重新向量化")

    print("开始向量化新闻 content ...")
    model = _get_model()
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    print(f"新闻向量已缓存到 {cache_path}，shape={emb.shape}")
    return emb


def _load_or_compute_dict_embeddings(pos_texts, neg_texts):
    cache_path = CACHE_DIR / "dict_embeddings.npy"
    expected = len(pos_texts) + len(neg_texts)
    if cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == expected:
            print(f"加载缓存的字典向量: {cache_path}")
            return cached
        print(f"缓存字典向量长度 {len(cached)} 与当前 {expected} 不匹配，重新向量化")

    model = _get_model()
    pos = model.encode(
        pos_texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    neg = model.encode(
        neg_texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    dict_emb = np.vstack([pos, neg]) 

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, dict_emb)
    print(f"字典向量已缓存到 {cache_path}，shape={dict_emb.shape}")
    return dict_emb

#每条新闻的总解释度（相对得分）：(利好和-利空和)/(利好和+利空和)，收敛到[-1,1]
def compute_total_interpretation(news_emb, dict_emb, n_pos):
    cos_sim = news_emb @ dict_emb.T
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    interp = np.exp(cos_sim - 1.0)
    pos_sum = interp[:, :n_pos].sum(axis=1)
    neg_sum = interp[:, n_pos:].sum(axis=1)
    total = (pos_sum - neg_sum) / (pos_sum + neg_sum + 1e-6)
    return total


def load_stock_universe():
    stock = pd.read_csv(RAW_DATA_DIR / "股票代码.csv", dtype={"Stkcd": str})
    codes = sorted(stock["Stkcd"].str.zfill(6).unique().tolist())
    return codes

#把每条新闻的总解释度聚合到 (股票, 自然日)，再做 EMA 递归
def build_factor_panel(news_df, total_interp):
    work = news_df[["related_code", "date"]].copy()
    work["hype"] = total_interp

    #被哄抬度 = 当天该股票相关新闻总解释度之和
    agg = work.groupby(["related_code", "date"], as_index=False)["hype"].sum()
    agg.columns = ["Stkcd", "date", "hype"]

    codes = load_stock_universe()
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    pivot = agg.pivot_table(index="Stkcd", columns="date", values="hype", aggfunc="sum")
    pivot = pivot.reindex(index=codes, columns=dates).fillna(0.0) # 无新闻的 (股票, 日期) 组合在 pivot_table 中为 NaN，需显式补 0，
    hype_matrix = pivot.values.astype(np.float64)  

    #2022-01-01 初始为 0
    factor = np.zeros_like(hype_matrix)
    for t in range(1, factor.shape[1]):
        factor[:, t] = EMA_DECAY * factor[:, t - 1] + EMA_GAIN * hype_matrix[:, t]

    return codes, dates, factor


def save_factor_files(codes, dates, factor):
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)
    n_days = len(dates)
    for i in range(n_days):
        out = pd.DataFrame({"Stkcd": codes, "factor_value": factor[:, i]})
        out.to_csv(FACTOR_DIR / f"{dates[i]:%Y-%m-%d}.csv", index=False)
    print(f"因子已保存：{n_days} 个文件 -> {FACTOR_DIR}")


def main():
    news_df = read_news()

    texts = news_df["content"].tolist()
    news_emb = _load_or_compute_news_embeddings(texts)
    pos_texts, neg_texts = load_dict_texts()
    dict_emb = _load_or_compute_dict_embeddings(pos_texts, neg_texts)

    total_interp = compute_total_interpretation(news_emb, dict_emb, len(pos_texts))
    codes, dates, factor = build_factor_panel(news_df, total_interp)
    save_factor_files(codes, dates, factor)


if __name__ == "__main__":
    main()
