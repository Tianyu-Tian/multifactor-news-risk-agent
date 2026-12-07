"""Evaluate explicitly carried shadow marks and run at most one research-stage review per week."""

from datetime import date
import hashlib
import json
import math

try:
    from risk_rules import stamp
except ImportError:
    from .risk_rules import stamp


def evaluate_carry(rows, pending, cutoff):
    rows = sorted((r for r in rows if stamp(r["available_at"]) <= cutoff), key=lambda r: r["date"])
    if len({r["date"] for r in rows}) != len(rows):
        raise ValueError("duplicate session")
    idx = {r["date"]: i for i, r in enumerate(rows)}
    result = []
    for dec in pending:
        if stamp(dec["decision_at"]) > cutoff:
            continue
        i = idx.get(dec["decision_at"][:10])
        if i is None:
            continue
        for h in (1, 5, 10):
            if i + h >= len(rows):
                continue
            part = rows[i : i + h + 1]
            if any(a["session"] + 1 != b["session"] for a, b in zip(part, part[1:])):
                continue
            stats = {}
            for name in ("agent", "baseline"):
                nav = [part[0][name]["pretrade"]] + [x[name]["equity"] for x in part]
                if any(not math.isfinite(x) or x <= 0 for x in nav):
                    raise ValueError("bad marks")
                peak = nav[0]
                dd = 0.0
                for v in nav:
                    peak = max(peak, v)
                    dd = max(dd, 1 - v / peak)
                turnover = sum(x[name]["turnover"] for x in part) - part[0][name].get("morning_turnover", 0)
                r = nav[-1] / nav[0] - 1
                stats[name] = dict(net=r, drawdown=dd, turnover=turnover, J=r - 0.5 * dd - 0.001 * turnover)
            result.append(
                dict(
                    decision_id=dec["decision_id"],
                    event_ids=dec.get("event_ids", []),
                    horizon=h,
                    available_at=part[-1]["available_at"],
                    reward=stats["agent"]["J"] - stats["baseline"]["J"],
                    **stats,
                )
            )
    return result


def weekly(packet, cutoff, trading_date, lessons, generate):
    rows = packet.get("marks", [])
    ev = evaluate_carry(rows, packet.get("decisions", []), cutoff)
    visible = [r for r in rows if stamp(r["available_at"]) <= cutoff]
    if not visible:
        return lessons, None, ev
    last = max(r["date"] for r in visible)
    week = date.fromisoformat(last).isocalendar()[:2]
    if week == trading_date.isocalendar()[:2] or packet.get("reviewed_through", "") >= last:
        return lessons, None, ev
    mature = [e for e in ev if e["horizon"] == 5][-12:]
    if not mature:
        return lessons, dict(through=last, reason="no_mature_evaluations"), ev
    source = {e["decision_id"]: e for e in mature}
    schema = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in ("category", "observation", "review", "episode_id")},
        "required": ["category", "observation", "review", "episode_id"],
        "additionalProperties": False,
    }
    answer = generate(
        "用所给已成熟的定量评价提出一个可证伪的风险判断假设。用 episode_id 引用真实决策。"
        + json.dumps(mature, ensure_ascii=False),
        schema,
    )
    key = answer["episode_id"]
    if key not in source:
        raise ValueError("unverified episode")
    lesson = dict(
        lesson_id=hashlib.sha256((last + key).encode()).hexdigest()[:16],
        created_at=cutoff.isoformat(),
        event_category=answer["category"],
        applicable_conditions=[answer["category"]],
        observation=answer["observation"][:240],
        identified_error="待前向检验",
        proposed_improvement=answer["review"][:300],
        supporting_episode_ids=[key],
        contradicting_episode_ids=[],
        sample_size=1,
        confidence=0.0,
        status="hypothesis",
    )
    return lessons + [lesson], dict(through=last, review=lesson["proposed_improvement"]), ev
