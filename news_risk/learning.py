"""Deterministic feedback from independently financed shadow ledgers."""

from collections import defaultdict
from datetime import timedelta
import json
from pathlib import Path
import numpy as np
from submission.risk_rules import LEVELS, stamp
from submission.event_memory import digest

POLICY = dict(version=1, confidence=0.75, levels=dict(LEVELS), minimum_change=0.10)
PENALTIES = (0.5, 0.001)


def evaluate(rows, base, index, start, end):
    if not (0 <= start < end < len(rows) and end < len(base) and end < len(index)):
        raise ValueError("window not mature")

    def stats(seq):
        window = seq[start : end + 1]
        nav = np.array([window[0]["pretrade"], *[v["equity"] for v in window]], dtype=float)
        ret = nav[-1] / nav[0] - 1
        dd = float(np.max(1 - nav / np.maximum.accumulate(nav)))
        turnover = sum(v["turnover"] for v in window) - window[0].get("morning_turnover", 0)
        cost = sum(v["cost"] for v in window) - window[0]["morning_cost"]
        return float(ret), dd, turnover, cost

    r, dd, tr, cost = stats(rows)
    rb, db, tb, _ = stats(base)
    diff = r - rb
    return dict(
        base_return=rb,
        index_return=float(index[end] / index[start] - 1),
        base_drawdown=db,
        base_volatility=float(
            np.std(np.diff(np.log([v["equity"] for v in base[start : end + 1]])), ddof=1) * np.sqrt(252)
        )
        if end - start > 1
        else None,
        agent_return=r,
        increment=diff,
        opportunity_cost=max(0.0, -diff) if rows[start]["target"] < 1 else 0.0,
        risk_improvement=db - dd,
        drawdown=dd,
        turnover=tr,
        cost=cost,
        exposure_error=rows[start]["exposure"] - rows[start]["target"],
        reward=diff - PENALTIES[0] * (dd - db) - PENALTIES[1] * (tr - tb),
        sensitivity={
            f"{a}/{b}": diff - a * (dd - db) - b * (tr - tb)
            for a in (0.25, 0.5, 1.0)
            for b in (0, 0.001, 0.002)
        },
    )


def reflect(at, events, decisions, evaluations, lessons, feedback, policy, generate=None):
    """Use one mature five-session label per event for lesson proposals and forward tests."""
    cutoff = stamp(at)
    events = [r for r in events if stamp(r["available_at"]) <= cutoff]
    decisions = [r for r in decisions if r.get("decision_at") and stamp(r["decision_at"]) < cutoff]
    evaluations = [r for r in evaluations if stamp(r["available_at"]) < cutoff]
    lessons = [r for r in lessons if stamp(r["created_at"]) <= cutoff]
    feedback = [
        dict(h, evaluation_status="pending", evaluation=None)
        if h.get("evaluation") and stamp(h["evaluation"]["available_at"]) >= cutoff
        else h
        for h in feedback
        if stamp(h["timestamp"]) < cutoff
    ]
    by_id = {e["event_id"]: e for e in events}
    revisions = defaultdict(list)
    for e in events:
        revisions[e["event_id"]].append(e)
    episodes = defaultdict(dict)
    for ev in evaluations:
        if ev["horizon"] != 5:
            continue
        for eid in ev["event_ids"]:
            e = next(
                (r for r in reversed(revisions[eid]) if stamp(r["available_at"]) <= stamp(ev["decision_at"])),
                None,
            )
            if not e or not ev.get("prediction"):
                continue
            if e["status"] in ("active", "escalating", "easing") and ev["prediction"] != "low":
                episodes[e["event_type"]].setdefault(eid, ev)
            elif ev["prediction"] == "low" and e["event_type"] != "candidate":
                episodes["missed:" + e["event_type"]].setdefault(eid, ev)
    updated = []
    for category, group in episodes.items():
        old = next((x for x in reversed(lessons) if x["event_category"] == category), None)
        if old and old["status"] != "hypothesis":
            continue
        valid = {
            k: v for k, v in group.items() if not old or stamp(v["decision_at"]) > stamp(old["created_at"])
        }
        # Exclude overlapping event windows even for distinct article IDs.
        independent = {}
        last = None
        for k, v in sorted(valid.items(), key=lambda pair: stamp(pair[1]["decision_at"])):
            if last is None or stamp(v["decision_at"]) > last:
                independent[k] = v
                last = stamp(v["available_at"])
        if len(independent) < (4 if old else 1):
            continue
        missed = category.startswith("missed:")
        yes = [
            k for k, v in independent.items() if (v["base_return"] < 0 if missed else v["base_return"] >= 0)
        ]
        no = [k for k in independent if k not in yes]
        if not old and not yes:
            continue
        status = ("validated" if len(yes) / len(independent) >= 0.75 else "rejected") if old else "hypothesis"
        updated.append(
            dict(
                lesson_id=old["lesson_id"] if old else digest(category + at),
                created_at=at,
                event_category=category,
                tags=sorted({t for k in independent for t in by_id[k]["tags"]}),
                applicable_conditions=[category, "五日基础组合观察窗"],
                observation=f"{len(yes)} / {len(independent)} 个区间基础组合"
                + ("下跌" if missed else "未下跌"),
                identified_error="潜在风险漏判" if missed else "潜在过度预警",
                proposed_improvement="低风险判断应复核跨行业传导渠道"
                if missed
                else "相同类别出现高风险判断时要求额外证据",
                supporting_episode_ids=yes,
                contradicting_episode_ids=no,
                sample_size=len(independent),
                confidence=len(yes) / len(independent),
                status=status,
            )
        )
    mature_h = [
        h
        for h in feedback
        if h.get("evaluation_status") == "mature"
        and h.get("human_reason")
        and h.get("experiment") == "operator"
        and stamp(h["evaluation"]["available_at"]) < cutoff
    ]
    families = defaultdict(list)
    for h in mature_h:
        previous = h.get("previous_human_exposure", 0.0 if h["human_exposure"] == 1.0 else 1.0)
        if h["human_exposure"] == previous:
            continue
        restore = h["human_exposure"] > previous
        for category in {by_id[k]["event_type"] for k in h["related_event_ids"] if k in by_id}:
            families[(category, restore)].append(h)
    for (category, restore), records in sorted(families.items()):
        family = ("human_restore:" if restore else "human:") + category
        old = next((x for x in reversed(lessons) if x["event_category"] == family), None)
        if old and old["status"] != "hypothesis":
            continue
        cases = []
        end = stamp(old["created_at"]) if old else None
        for h in sorted(records, key=lambda h: stamp(h["timestamp"])):
            if end is not None and stamp(h["timestamp"]) <= end:
                continue
            cases.append(h)
            end = stamp(h["evaluation"]["available_at"])
        if len(cases) < (4 if old else 1):
            continue
        yes = []
        for h in cases:
            comparison = h["evaluation"].get("without_this_instruction", h["evaluation"])
            if comparison["increment"] > 0 and comparison["drawdown_improvement"] >= 0:
                yes.append(h["instruction_id"])
        no = [h["instruction_id"] for h in cases if h["instruction_id"] not in yes]
        updated.append(
            dict(
                lesson_id=old["lesson_id"] if old else digest(family + at),
                created_at=at,
                event_category=family,
                tags=sorted(
                    {t for h in cases for k in h["related_event_ids"] if k in by_id for t in by_id[k]["tags"]}
                ),
                applicable_conditions=[category, "人工恢复" if restore else "人工降仓"],
                observation=f"{len(yes)}/{len(cases)} 次干预提高收益且回撤未扩大",
                identified_error="恢复仓位可能偏晚" if restore else "可能低估该类风险",
                proposed_improvement="复核缓解证据与恢复时机"
                if restore
                else "结合已验证人工反馈重新核查传导渠道",
                supporting_episode_ids=yes,
                contradicting_episode_ids=no,
                sample_size=len(cases),
                confidence=len(yes) / len(cases),
                status=("validated" if len(yes) / len(cases) >= 0.75 else "rejected")
                if old
                else "hypothesis",
            )
        )
    anchor = (
        stamp(decisions[-1]["decision_at"]) if decisions else cutoff - timedelta(days=cutoff.weekday() + 1)
    )
    week = anchor.isocalendar()[:2]

    def in_week(value):
        return stamp(value).isocalendar()[:2] == week

    summary = dict(
        created_at=at,
        week_ending=str((anchor.date() + timedelta(days=6 - anchor.weekday()))),
        policy=policy,
        recent_decisions=[r for r in decisions if in_week(r["decision_at"])],
        mature_evaluations=[r for r in evaluations if in_week(r["available_at"])],
        recent_events=[r for r in events if in_week(r["available_at"])],
        prior_lessons=lessons[-6:],
        lessons=updated,
        feedback=[
            h
            for h in feedback
            if in_week(h["timestamp"]) or (h.get("evaluation") and in_week(h["evaluation"]["available_at"]))
        ],
    )
    narrative = "确定性周评。经验按事件去重，重叠五日窗口只计一次。"
    has_evidence = (
        summary["recent_events"]
        or any(e["event_ids"] for e in summary["mature_evaluations"])
        or summary["feedback"]
    )
    if generate and has_evidence:
        try:
            obj = generate(
                "根据给定已成熟评价写周评。引用事件ID，讨论误警、漏判、恢复时机、执行偏差和人工效果。"
                "给本周新生成的 hypothesis 补充适用情形及下次判断需核查的证据；保持其预设检验目标。"
                "按 lesson_id 返回 notes，没有新假设则为空数组。不重算绩效，不改变验证状态。"
                + json.dumps(summary, ensure_ascii=False),
                {
                    "type": "object",
                    "properties": {
                        "review": {"type": "string"},
                        "notes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    k: {"type": "string"}
                                    for k in ("lesson_id", "condition", "evidence_check")
                                },
                                "required": ["lesson_id", "condition", "evidence_check"],
                            },
                        },
                    },
                    "required": ["review", "notes"],
                },
            )
            narrative = str(obj["review"])[:4000]
            notes = {
                x["lesson_id"]: x for x in obj.get("notes", []) if isinstance(x, dict) and x.get("lesson_id")
            }
            for lesson in updated:
                note = notes.get(lesson["lesson_id"])
                if note and lesson["status"] == "hypothesis":
                    lesson["applicable_conditions"].append(str(note["condition"])[:350])
                    lesson["proposed_improvement"] += "。" + str(note["evidence_check"])[:400]
        except Exception:
            narrative += " 模型不可用。"
    elif generate:
        narrative += " 本周没有新增事件证据或已成熟的事件反馈。"
    return updated, narrative, summary


class PolicyManager:
    def __init__(self):
        self.active = dict(POLICY)
        self.history = []
        self.versions = [self.active.copy()]

    def propose(self, changes, at):
        bounds = {
            "confidence": (0.65, 0.95),
            "minimum_change": (0.05, 0.30),
            "followup_days": (1, 30),
            "recovery_reports": (1, 5),
            "duplicate_days": (1, 30),
        }
        if not changes or any(
            k != "levels"
            and (k not in bounds or type(v) not in (float, int) or not bounds[k][0] <= v <= bounds[k][1])
            for k, v in changes.items()
        ):
            raise ValueError("out of policy bounds")
        if any(
            type(changes[k]) is not int
            for k in ("followup_days", "recovery_reports", "duplicate_days")
            if k in changes
        ):
            raise ValueError("review days and report counts must be integers")
        if "levels" in changes:
            levels = changes["levels"]
            if (
                not isinstance(levels, dict)
                or set(levels) != set(LEVELS)
                or any(type(v) not in (int, float) for v in levels.values())
                or not 0 <= levels["critical"] <= levels["high"] <= levels["moderate"] <= levels["low"] <= 1
            ):
                raise ValueError("invalid risk mapping")
        c = dict(
            parent=self.active["version"],
            changes=changes,
            proposed_at=at,
            status="candidate",
            candidate_id=digest(at + str(sorted(changes.items()))),
        )
        self.history.append(c)
        return c

    def validate(self, candidate, pairs, at):
        # Paired forward windows from candidate and incumbent shadow accounts, fixed at proposal.
        if (
            candidate not in self.history
            or candidate["status"] != "candidate"
            or candidate["parent"] != self.active["version"]
        ):
            raise ValueError("stale candidate")
        last = stamp(candidate["proposed_at"])
        cutoff = stamp(at)
        selected = []
        for row in sorted(pairs, key=lambda x: stamp(x["start"])):
            begin, finish = stamp(row["start"]), stamp(row["end"])
            if (
                row["candidate_id"] == candidate["candidate_id"]
                and last < begin < finish <= cutoff
                and row["episode"] not in {r["episode"] for r in selected}
            ):
                selected.append(row)
                last = finish
        passed = (
            len(selected) >= 12
            and np.mean([r["reward_delta"] for r in selected]) > 0
            and np.mean([r["net_delta"] for r in selected]) > 0
            and np.mean([r["drawdown_delta"] for r in selected]) <= 0
            and np.mean([r["cost_delta"] for r in selected]) <= 0
        )
        self.history.append(
            dict(
                at=at,
                candidate_id=candidate["candidate_id"],
                forward_episodes=len(selected),
                passed=bool(passed),
                validation=selected,
            )
        )
        if passed:
            self.active = dict(self.active, **candidate["changes"])
            self.active["version"] = len(self.versions) + 1
            self.versions.append(self.active.copy())
            candidate["status"] = "promoted"
            self.history.append(
                dict(
                    status="activated",
                    at=at,
                    version=self.active["version"],
                    parent=candidate["parent"],
                    candidate_id=candidate["candidate_id"],
                    policy=self.active.copy(),
                )
            )
        return bool(passed)

    def rollback(self, version, at):
        previous = next(v for v in self.versions if v["version"] == version)
        self.active = dict(previous, version=len(self.versions) + 1)
        self.versions.append(self.active.copy())
        self.history.append(dict(at=at, rollback_to=version, version=self.active["version"]))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def write_lines(path, items):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in items), encoding="utf8"
    )
    tmp.replace(path)
