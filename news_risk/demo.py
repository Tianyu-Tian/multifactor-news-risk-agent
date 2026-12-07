"""Run portfolio construction and news risk control on synthetic inputs."""

import numpy as np
import pandas as pd

from learning import POLICY
from portfolio import FACTOR_NAMES, standardize, top_decile_weights
from submission.event_memory import assess
from submission.risk_rules import final_exposure


def main():
    symbols = [f"SYN{i:03d}" for i in range(1, 41)]
    samples = np.random.default_rng(41).normal(size=(len(symbols), len(FACTOR_NAMES)))
    factors = pd.DataFrame(samples, index=symbols, columns=FACTOR_NAMES)
    scores = standardize(factors).mean(axis=1)
    basket = top_decile_weights(scores)
    print(f"合成因子截面：{len(scores)} 只标的，D10 入选 {len(basket)} 只")
    print("入选标的：" + "、".join(basket.index))

    evidence = "模拟航道暂停通行，多个行业的运输成本上升。"
    article = dict(
        document_id="synthetic-001",
        title="合成新闻：航道暂时关闭",
        text=evidence,
        published_at="2026-10-30T13:30:00+08:00",
        available_at="2026-10-30T14:45:00+08:00",
    )

    def sample_model(_prompt, _schema):
        return {"judgments": [dict(
            document_id=article["document_id"],
            event_key="synthetic-route-closure",
            event_type="macro",
            summary=article["title"],
            evidence=evidence,
            impact_channel="运输成本",
            risk_level="high",
            status="active",
            confidence=0.9,
        )]}

    human = 0.8
    for cutoff in ("14:40", "14:50"):
        _, decision = assess(
            [article], [], [], f"2026-10-30T{cutoff}:00+08:00",
            {"regime": "falling"}, 1.0, POLICY, generate=sample_model,
        )
        agent = decision["agent_exposure"]
        target = final_exposure(agent, human)
        print(f"{cutoff} | Agent {agent:.0%} × 人工 {human:.0%} = 目标总敞口 {target:.0%}"
              f" | 目标个股权重 {target / len(basket):.0%}")


if __name__ == "__main__":
    main()
