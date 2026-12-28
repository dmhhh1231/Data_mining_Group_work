# 从语义嵌入到情境定价：A 股公告叙事的因子构建与市场反应研究

**基于财联社公司电报的实证检验 · 数据挖掘课程小组作业**

晚间发布一条回购公告，等到次日开盘再买入，还有多少选股价值？我们把每日公司电报转成个股因子，区分开盘前已经发生的价格变化与开盘后可以参与的收益。

## 四个分支，三步研究

| 分支 | 研究内容 | 原始材料 |
| --- | --- | --- |
| [base](https://github.com/dmhhh1231/Data_mining_Group_work/tree/base) | 清洗电报、匹配股票，用 DeepSeek 生成 128 对正负参照文本，通过 BGE 相似度构建日频情绪因子。 | [因子构造说明](https://github.com/dmhhh1231/Data_mining_Group_work/blob/base/因子构造说明.md) |
| [initial-improvement](https://github.com/dmhhh1231/Data_mining_Group_work/tree/initial-improvement) | 加入公司事件原型和 A 股语料，统一从新闻发布日之后的首个交易日开盘计算收益。 | [Datamining_groupwork](https://github.com/njuyhcai-ops/Datamining_groupwork) |
| [sentiment-and-attention](https://github.com/dmhhh1231/Data_mining_Group_work/tree/sentiment-and-attention) | 固定股票池，对比词典情绪、弱监督分类和报道频率，检验新闻信号的来源。 | [2026_DataMining](https://github.com/ruonan-g/2026_DataMining) |
| [final-factor](https://github.com/dmhhh1231/Data_mining_Group_work/tree/final-factor) | 沿用初步改进版的语义向量，用历史五日超额收益训练文本网络，再用 14 项个股与行业特征调节 32 维语义表示。 | [narrative_upgrade_github](https://github.com/WhatcanIsayout/narrative_upgrade_github) |

**第一步，提取字面语义。** 公司事件原型的隔夜 ICIR 为 1.994，开盘至收盘降至 0.112。到次日开盘时，市场往往已消化了相当一部分字面情绪。

**第二步，拆分情绪和关注度。** 在同一活跃股票池中，反向关注度对未来五日收益的排序能力强于固定情绪标签，但单独交易仍难覆盖成本。

**第三步，结合行情解读公告。** 先让模型学习哪些语义与开盘后的相对收益相关，再根据发布前的股价位置和行业强弱，调整同类消息对不同股票的评分。

## 样本外结果

2023 年 1 月至 2026 年 8 月，使用 BGE 语义向量，每五个交易日换仓。下表沿用最终模型分支的统一回测口径。

| 方案 | 五日 ICIR | 多空 Sharpe | 扣费后多空年化价差 |
| --- | ---: | ---: | ---: |
| A 股字面语义基线 | 0.105 | −0.77 | −9.50% |
| Idea 1 · 市场监督纯文本模型 | 0.592 | 0.35 | 5.00% |
| Idea 2 · 情境调制模型 | **0.713** | **1.16** | **26.16%** |

多空价差来自最高分组与最低分组的收益差，已扣佣金、滑点和印花税，未计融券费及券源限制。最终模型的多头年化净超额仅为 **0.51%**，主要价值在于识别潜在落后股。[查看回测明细](https://github.com/dmhhh1231/Data_mining_Group_work/tree/final-factor/results)

## 如何查看

main 分支提供项目导航。各阶段的代码、数据和说明保存在对应分支中。完整下载大文件需安装 [Git LFS](https://git-lfs.com/)。如只需查看代码，可先在 GitHub 页面切换分支。

复现最终模型时，需同时准备初步改进版的数据。安装 Git LFS 后，在同一目录下执行以下命令，再按 [final-factor 的说明](https://github.com/dmhhh1231/Data_mining_Group_work/blob/final-factor/README.md) 安装依赖并运行回测。

```bash
git lfs install
git clone --single-branch -b initial-improvement https://github.com/dmhhh1231/Data_mining_Group_work.git Datamining_groupwork-main
git clone --single-branch -b final-factor https://github.com/dmhhh1231/Data_mining_Group_work.git final-factor
cd final-factor
```
