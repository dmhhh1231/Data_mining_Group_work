"""
config.py — Portable path resolution for narrative_upgrade_github.

Automatically locates the teammate's `Datamining_groupwork-main` repository:
  1. Environment variable `BASE_REPO` (highest priority)
  2. Parent directory (when placed as a subfolder inside `Datamining_groupwork-main/`)
  3. Sibling `Datamining_groupwork-main/` directory
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJ_DIR / "cache"
RES_DIR = PROJ_DIR / "results"
FIG_DIR = RES_DIR / "figures"

CTX_ALL14 = [
    "stk_pos_60d", "stk_idio_ret_5d", "stk_idio_ret_20d",
    "stk_idio_vol_20d", "stk_abn_turn_5_20", "stk_log_mcap",
    "sec_ex_ret_5d", "sec_ex_ret_20d", "sec_ex_ret_60d", "sec_breadth_20d",
    "rel_rank_sec_5d", "rel_rank_sec_20d", "rel_rank_sec_60d", "rel_turn_sec_20d",
]
CTX_WEAK5 = ["sec_ex_ret_5d", "sec_ex_ret_20d", "sec_ex_ret_60d", "sec_breadth_20d", "stk_log_mcap"]


def find_base_repo() -> Path:
    candidates = []
    if os.environ.get("BASE_REPO"):
        candidates.append(Path(os.environ["BASE_REPO"]).expanduser().resolve())
    candidates.extend([
        PROJ_DIR.parent,
        PROJ_DIR.parent / "Datamining_groupwork-main",
        PROJ_DIR.parent / "dm_new_baseline" / "Datamining_groupwork-main",
    ])
    for p in candidates:
        if (p / "data" / "cache" / "prices_all_a_qfq_open.csv").exists():
            return p
    raise FileNotFoundError(
        "未找到 baseline by cyh (Datamining_groupwork-main) 仓库！\n"
        "请将本文件夹放入 Datamining_groupwork-main/ 内部或同级目录，或运行前设置环境变量：\n"
        "  export BASE_REPO=/path/to/Datamining_groupwork-main"
    )


def find_bge_embeddings(base_repo: Path) -> Path:
    """Locate valid (non-LFS-pointer) BGE-small-zh-v1.5 220,544x512 embeddings."""
    candidates = [
        CACHE_DIR / "news_bge512.npy",
        base_repo / "data" / "cache" / "news_embeddings.npy",
        PROJ_DIR.parent / "dm_narrative_upgrade" / "cache" / "news_bge512.npy",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    raise FileNotFoundError(
        "未找到有效的 BGE 向量文件（news_embeddings.npy 可能是未拉取的 Git LFS 指针）。\n"
        "请在 Datamining_groupwork-main 下运行 `git lfs pull`，或运行：\n"
        "  python src/01_encode_bge512_and_replicate.py"
    )


def load_active_context_panel(cols: list[str] | None = None) -> pd.DataFrame:
    """Load the compact int16-quantized active-pool context panel and dequantize cleanly."""
    p = CACHE_DIR / "market_context_panel_active.parquet"
    df = pd.read_parquet(p)
    for c in CTX_ALL14:
        if c in df.columns and np.issubdtype(df[c].dtype, np.integer):
            df[c] = (df[c].astype(np.float32) / 1000.0)
    if cols is not None:
        return df[cols]
    return df
