# 多因子选股与新闻风险控制 Agent

**Multi-Factor Stock Selection and News Risk Control for China A-Shares**

用五项因子构建月度选股组合，再用新闻证据、事件记忆和人工指令调整组合总敞口。项目来自 2026 年秋季「深度学习与大语言模型」课程。公开版从已生成的因子值开始。

## 策略怎么运行

1. **月末选股**。使用 `tension`、`attention`、`tide`、`peak`、`forest` 五项因子。取上一个交易日的完整因子截面，经 1%／99% 截尾、方向统一和标准化后等权合成。选取得分最高的 `⌊有效股票数 / 10⌋` 只股票，入选股票等权。
2. **每日风控**。对决策时点已取得的新闻提取风险级别、传导渠道和原文引文。事件记忆保留升级、缓解与解除记录。目标股票敞口由 Agent 系数和人工系数相乘，入选股票之间的相对目标权重保持等权。
3. **逐账户回测**。八个账户使用同一基础名单与交易约束，各自记录现金、持仓、订单和实际成交。对照覆盖纯因子、固定新闻提示、事件记忆、周度反思、人工干预和机械风控等设定。

## 课程报告结果

2025-03-28 至 2026-11-27，月度纯因子账户扣费后累计收益 **19.78%**，上证综指同期上涨 **7.61%**，两者净值比对应的累计超额收益为 **11.30%**。纯因子账户最大回撤为 **−17.37%**。19 个完整月度持有期的平均 Rank IC 为 **0.1017**。

![月度纯因子账户与上证综指收盘净值，共同起点为 1](docs/figures/monthly-nav.png)

严格按实际取得时间回放，新闻只有 **1 个候选日**。按发布时间重建时有 **26 个候选日**，事件记忆账户比固定提示账户多 **4.19 个百分点**的累计收益。两个口径均未观察到周度反思带来的额外累计收益。历史区间已用于策略开发，缺少独立样本外验证。完整口径见[研究设计与复现说明](docs/research.md)。

## 本地运行

在仓库根目录使用 Python 3.12 或 3.13。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python news_risk/demo.py
python -m unittest discover -s news_risk -p 'test_*.py'
```

演示为 40 只合成标的打分并选出 4 只股票。固定的模型样例给出一条可核对引文的高风险判断。同一条合成新闻在 14:45 才可取得，因此 14:40 和 14:50 的目标总敞口分别为 **80%** 和 **40%**。运行演示和公开测试无需课程账号、网络或模型密钥。测试自动跳过需要额外安装课程 SDK 或提供历史数据的用例。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| [`news_risk/demo.py`](news_risk/demo.py) | 合成截面、新闻时点和敞口的离线演示 |
| [`news_risk/portfolio.py`](news_risk/portfolio.py) | 已生成因子值的截面处理、综合排序和等权目标 |
| [`news_risk/submission/`](news_risk/submission/) | 课程平台 Agent、事件记忆、反馈与风险规则 |
| [`news_risk/daily_exchange.py`](news_risk/daily_exchange.py) | 将已生成的综合分与上一日状态写入课程平台计划 |
| [`news_risk/engine.py`](news_risk/engine.py) 与 [`news_risk/learning.py`](news_risk/learning.py) | 成交模拟、交易后评价与经验验证 |

公开仓库提供合成示例、因子后续处理与风控源码，以及课程报告的汇总图表。原始研究及历史复现材料保存在私有课程交付包中。
