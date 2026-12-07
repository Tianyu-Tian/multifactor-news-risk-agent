"""CUFEL three-method adapter. Exchange supplies dated factor weights and prior state."""

import json
from datetime import date, timedelta
from pathlib import Path
import re
from arena_sdk.agent import ArenaAgent, ExecutionContext, ExecutionInitializationContext, StrategyContext
from arena_sdk.data import DataRequest
from arena_sdk.exchange import PLANNING_MESSAGE_PATH, INITIALIZATION_PARAMETERS_PATH, PLANNING_FEEDBACK_PATH
from arena_sdk.execution import ExecutionResult
from arena_sdk.market import MarketUpdateBatch
from arena_sdk.payload import DailyPlan, ExecutionState

try:
    from risk_rules import CN, LEVELS, parse_command, stamp, unit
    from event_memory import assess, compact_memory, exposure_level
    from planning_review import weekly
except ImportError:
    from .risk_rules import CN, LEVELS, parse_command, stamp, unit
    from .event_memory import assess, compact_memory, exposure_level
    from .planning_review import weekly


FINAL_ALPHA = "diagnostic_mean"


class Plan(DailyPlan):
    ready: bool = False
    normal: bool = False
    old_base: str = "{}"
    new_base: str = "{}"
    old_agent: float = 1.0
    next_agent: float = 1.0
    effective_risk_level: str = ""
    human: float = 1.0
    note: str = "missing_daily_exchange"
    carry: str = "{}"


class State(ExecutionState):
    human: float = 1.0
    changed: bool = False
    morning_done: bool = False
    afternoon_done: bool = False
    note: str = ""
    feedback_id: str = ""
    feedback_status: str = ""
    feedback_at: str = ""
    execution_details: str = "{}"
    human_reason: str = ""
    last_request: str = ""


def weights(value):
    if not isinstance(value, dict) or any(not re.fullmatch(r"[0-9]{6}", k) for k in value):
        raise ValueError("invalid_weights")
    w = {k: unit(v) for k, v in value.items()}
    if sum(w.values()) > 1 + 1e-9:
        raise ValueError("overinvested")
    return json.dumps(w, separators=(",", ":"))


def is_month_end(context):
    today = context.trading_date
    following = today + timedelta(days=1)
    while following.weekday() >= 5:
        following += timedelta(days=1)
    if following.month != today.month:
        return True
    q = DataRequest(
        resource_id="reference.market.trading_calendar", fields=("exchange", "cal_date", "is_open")
    )
    frame = context.data.query(q).read_all()
    dates = sorted(
        date.fromisoformat(str(d)[:10])
        for d in frame.loc[(frame.exchange == "SSE") & (frame.is_open == "1"), "cal_date"]
    )
    nxt = next((d for d in dates if d > today), None)
    return today in dates and nxt is not None and nxt.month != today.month


class Agent(ArenaAgent):
    def prepare_daily(self, context: StrategyContext) -> DailyPlan:
        plan = Plan()
        review = None
        evaluations = []
        try:
            path = Path(PLANNING_MESSAGE_PATH)
            if not path.is_file():
                return plan
            x = json.loads(path.read_text(encoding="utf-8-sig"))
            day = context.trading_date
            if x["trading_date"] != day.isoformat() or date.fromisoformat(x["signal_asof"]) >= day:
                raise ValueError("stale_or_future_plan")
            cutoff = context.data_cutoff.astimezone(CN)
            if stamp(x["state_asof"]) > cutoff:
                raise ValueError("future_carry")
            if type(x["normal"]) is not bool:
                raise ValueError("invalid_schedule")
            plan.normal = x["normal"] and is_month_end(context)
            if x.get("alpha", FINAL_ALPHA if not plan.normal else None) != FINAL_ALPHA:
                raise ValueError("incompatible_alpha")
            if plan.normal:
                target = json.loads(weights(x["new_base"]))
                if not target or any(abs(w - 1 / len(target)) > 1e-9 for w in target.values()):
                    raise ValueError("invalid_monthly_equal_weights")
            plan.old_base = weights(x["old_base"])
            plan.new_base = weights(x["new_base"] if plan.normal else x["old_base"])
            plan.old_agent = plan.next_agent = unit(x["agent_exposure"])
            plan.human = unit(x["human_exposure"])
            plan.effective_risk_level = exposure_level(plan.next_agent, LEVELS) or ""
            plan.note = "hold_previous"
            plan.ready = True
            if plan.ready:
                start = stamp(x["window_start"])
                proof = x.get("published_evidence", {})
                rows = []
                memory = x.get("memory", {})
                episodes = memory.get("events", [])
                lessons = memory.get("lessons", [])
                for record in episodes + lessons:
                    if stamp(record.get("created_at") or record["available_at"]) > cutoff:
                        raise ValueError("future_memory")
                overflow = bool(memory.get("active_overflow", False))
                plan.carry = json.dumps(
                    compact_memory(episodes, lessons, overflow), ensure_ascii=False, separators=(",", ":")
                )

                def generate(prompt, schema):
                    return context.llm.generate_json(prompt, schema, max_output_tokens=4096).content

                try:
                    lessons, review, evaluations = weekly(
                        x.get("reflection", {}), cutoff, day, lessons, generate
                    )
                except (ValueError, TypeError, KeyError, RuntimeError):
                    review = {"status": "deferred"}
                plan.carry = json.dumps(
                    compact_memory(episodes, lessons, overflow), ensure_ascii=False, separators=(",", ":")
                )
                market = x.get("market", {"regime": "unknown"})
                if "asof" in market and stamp(market["asof"]) > cutoff:
                    raise ValueError("future_market")
                observed = context.run_time.astimezone(CN)
                dates = {
                    date.fromisoformat(r["published_date"])
                    for r in proof.values()
                    if stamp(r["verified_at"]) <= cutoff and start < stamp(r["available_at"]) <= cutoff
                }
                dates.update(
                    cutoff.date() - timedelta(days=n)
                    for n in range(1, 8)
                    if cutoff.date() - timedelta(days=n) >= start.date()
                )
                complete = True
                for d in sorted(dates):
                    if d >= cutoff.date():
                        continue
                    q = DataRequest(
                        resource_id="text.news.eastmoney_articles",
                        fields=("published_date", "document_id", "title", "url", "content"),
                        start_date=d,
                        end_date=d,
                    )
                    found = False
                    with context.data.query(q).iter_batches() as batches:
                        for frame in batches:
                            for item in frame.itertuples():
                                found = True
                                record = proof.get(str(item.document_id))
                                if not record:
                                    from_terms = (
                                        "央行",
                                        "美联储",
                                        "国务院",
                                        "关税",
                                        "霍尔木兹",
                                        "流动性",
                                        "金融市场",
                                    )
                                    if (
                                        not any(k in str(item.title) for k in from_terms)
                                        or not isinstance(item.content, str)
                                        or not item.content.strip()
                                    ):
                                        continue
                                    rows.append(
                                        dict(
                                            document_id=str(item.document_id),
                                            title=str(item.title),
                                            text=item.content[:600],
                                            published_date=str(d),
                                            url=str(item.url),
                                            published_at=str(d) + "T23:59:59+08:00",
                                            available_at=observed.isoformat(),
                                            verified_at=observed.isoformat(),
                                            publication_precision="date",
                                        )
                                    )
                                    continue
                                if str(item.url).replace("http://", "https://") != record["url"]:
                                    continue
                                if (
                                    stamp(record["verified_at"]) > cutoff
                                    or str(item.title) != record["title"]
                                ):
                                    continue
                                if (
                                    record.get("archive_retrieved_at")
                                    and stamp(record["archive_retrieved_at"]) > cutoff
                                ):
                                    continue
                                rows.append(
                                    dict(
                                        document_id=str(item.document_id),
                                        title=str(item.title),
                                        text=record["text"][:800],
                                        url=record["url"],
                                        published_date=str(d),
                                        published_at=record["published_at"],
                                        verified_at=record["verified_at"],
                                        archive_retrieved_at=record.get("archive_retrieved_at"),
                                        sha256=record.get("sha256"),
                                        publication_precision=record.get("publication_precision", "minute"),
                                        available_at=max(
                                            stamp(record["available_at"]),
                                            stamp(record["verified_at"]),
                                            stamp(
                                                record.get("archive_retrieved_at") or record["verified_at"]
                                            ),
                                        ).isoformat(),
                                    )
                                )
                    complete = complete and found
                policy = {
                    "version": 1,
                    "confidence": 0.75,
                    "levels": {"low": 1.0, "moderate": 0.8, "high": 0.5, "critical": 0.2},
                    "minimum_change": 0.10,
                }
                seen = {key for e in episodes for key in e["source_news_ids"]}
                rows = [
                    r
                    for r in rows
                    if r["document_id"] not in seen and start < stamp(r["available_at"]) <= observed
                ]
                rows = sorted(rows, key=lambda r: (r["published_at"], r["document_id"]), reverse=True)
                changes, dec = assess(
                    rows[:6],
                    episodes,
                    lessons,
                    observed.isoformat(),
                    market,
                    plan.old_agent,
                    policy,
                    generate,
                    complete=complete and len(rows) <= 6 and not overflow,
                )
                plan.carry = json.dumps(
                    compact_memory(episodes + changes, lessons, overflow),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                plan.next_agent = dec["agent_exposure"]
                plan.note = dec["reason"]
                plan.effective_risk_level = dec["effective_risk_level"] or ""
        except Exception as e:
            plan.note = "hold_previous:" + type(e).__name__
        try:
            p = Path(PLANNING_FEEDBACK_PATH)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.parent.is_dir():
                feedback = {
                    "alpha": FINAL_ALPHA,
                    "ready": plan.ready,
                    "reason": plan.note,
                    "agent_exposure": plan.next_agent,
                    "effective_risk_level": plan.effective_risk_level,
                    "memory": json.loads(plan.carry),
                    "review": review,
                    "evaluations": evaluations[-6:],
                }
                encoded = json.dumps(feedback, ensure_ascii=False, separators=(",", ":")).encode()
                if len(encoded) <= 65536:
                    p.write_bytes(encoded)
        except OSError:
            pass
        return plan

    def initialize_execution(self, context: ExecutionInitializationContext, plan: DailyPlan) -> ExecutionState:
        state = State(human=plan.human)
        try:
            path = Path(INITIALIZATION_PARAMETERS_PATH)
            if path.is_file():
                p = json.loads(path.read_text(encoding="utf-8-sig"))
                if p["trading_date"] != context.trading_date.isoformat():
                    raise ValueError("wrong_day")
                received = stamp(p["received_at"])
                if received > context.run_time.astimezone(CN):
                    raise ValueError("future_command")
                kind, v = parse_command(p["command"])
                if kind == "set":
                    state.changed = v != state.human
                    state.human = v
                    state.human_reason = str(p.get("human_reason") or "")[:300]
        except (OSError, ValueError, KeyError, TypeError):
            state.note = "invalid_parameters"
        return state

    def on_market_update(
        self, update: MarketUpdateBatch, context: ExecutionContext, plan: DailyPlan, state: ExecutionState
    ) -> ExecutionResult:
        def hold():
            return ExecutionResult.hold(state=state)

        fb = context.execution_feedback
        if fb is not None and fb.request_id != state.feedback_id:
            state.feedback_id = fb.request_id
            state.feedback_status = fb.status.value
            state.feedback_at = fb.executed_at.isoformat() if fb.executed_at else ""
            state.execution_details = json.dumps(
                {
                    "prices": dict(fb.execution_prices or {}),
                    "applied_weights": dict(fb.applied_portfolio.weights)
                    if fb.applied_portfolio is not None
                    else None,
                    "rejection": fb.rejection.code if fb.rejection else None,
                },
                separators=(",", ":"),
            )
            if state.last_request == "human" and fb.status.value == "REJECTED":
                state.morning_done = False
        t = context.decision_time.astimezone(CN).strftime("%H:%M")
        if not plan.ready:
            return hold()
        if t == "14:55" and (plan.normal or plan.old_agent != plan.next_agent) and not state.afternoon_done:
            source = "plan"
            base = json.loads(plan.new_base if plan.normal else plan.old_base)
            agent = plan.next_agent
        elif t >= "09:35" and state.changed and not state.morning_done:
            source = "human"
            base = json.loads(plan.old_base)
            agent = plan.old_agent
        else:
            return hold()
        if not context.rebalance_policy.can_rebalance or context.rebalance_policy.remaining_rebalances <= 0:
            return hold()
        target = {s: w * agent * state.human for s, w in base.items()}
        acc = context.account
        if acc.equity <= 0:
            return hold()
        # An omitted holding means "sell". Its reference price is required too.
        required = set(target) | set(acc.positions)
        seq = update.last_sequence
        if any((seq, s) in update.data_gaps or (seq, s) in update.bar_absences for s in required):
            return hold()
        frame = update.bars
        quotes = frame.loc[(frame.sequence == seq) & frame.symbol.isin(required), ["symbol", "close"]]
        bars = dict(quotes.itertuples(index=False, name=None))
        actionable = False
        for s in required:
            status = update.instrument_statuses.get((seq, s))
            if s not in bars or not bars[s] > 0 or status is None:
                return hold()
            pos = acc.positions.get(s)
            held = pos.quantity if pos else 0
            qty = int(target.get(s, 0) * acc.equity / bars[s] / 100) * 100
            delta = qty - held
            if delta > 0 and status.buy_allowed is not True:
                return hold()
            if delta < 0 and (
                status.sell_allowed is not True
                or pos.sellable_quantity is None
                or -delta > pos.sellable_quantity
            ):
                return hold()
            actionable |= delta != 0
        if source == "human":
            state.morning_done = True
        else:
            state.afternoon_done = True
        if not actionable:
            return hold()
        state.last_request = source
        return ExecutionResult.rebalance_to(target_weights=target, state=state)
