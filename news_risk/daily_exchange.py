"""Build a planning message from dated composite scores and actual prior carry."""

import argparse
import json
import re
from pathlib import Path
import pandas as pd
from portfolio import top_decile_weights
from submission.risk_rules import stamp, unit, CN, parse_command
from submission.agent import FINAL_ALPHA, weights
from submission.event_memory import compact_memory


def export(day, carry, permitted, dest, command=None, *, calendar_path, scores_path):
    if permitted is not None and (
        not isinstance(permitted, list)
        or any(not isinstance(s, str) or not re.fullmatch(r"[0-9]{6}", s) for s in permitted)
    ):
        raise ValueError("optional batch universe must be a list of six-digit symbols")
    day = pd.Timestamp(day)
    cutoff = day.tz_localize(CN)
    prev = stamp(carry["state_asof"])
    if prev >= cutoff:
        raise ValueError("prior carry must predate the freeze")
    old = json.loads(weights(carry["old_base"]))
    a, h = unit(carry["agent_exposure"]), unit(carry["human_exposure"])
    cal = pd.read_parquet(calendar_path)
    days = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str) == "1", "cal_date"]).unique()).sort_values()
    i = days.get_loc(day)
    if not 0 < i < len(days) - 1:
        raise ValueError("the calendar must include the adjacent trading sessions")
    signal = days[i - 1]
    if prev.date() < signal.date():
        raise ValueError("stale carry")
    normal = day.month != days[i + 1].month
    base = old
    if normal:
        scores = pd.read_parquet(scores_path)
        eligible = (pd.to_datetime(scores.trade) == day) & (pd.to_datetime(scores.signal) == signal)
        s = scores.loc[eligible].set_index("symbol")[FINAL_ALPHA]
        if permitted is not None:
            s = s[s.index.isin(permitted)]
        targets = top_decile_weights(s)
        normal = not targets.empty
        if normal:
            base = targets.to_dict()
    memory = carry.get("memory", {})
    for rec in memory.get("events", []) + memory.get("lessons", []):
        if stamp(rec.get("created_at") or rec["available_at"]) > cutoff:
            raise ValueError("future memory")
    reflection = carry.get("reflection", {}).copy()
    for key, field, limit in (("marks", "available_at", 21), ("decisions", "decision_at", 20)):
        if key in reflection:
            rows = [r for r in reflection[key] if stamp(r[field]) < cutoff]
            reflection[key] = sorted(rows, key=lambda r: stamp(r[field]))[-limit:]
    packet = dict(
        trading_date=str(day.date()),
        signal_asof=str(signal.date()),
        normal=normal,
        old_base=old,
        new_base=base,
        agent_exposure=a,
        human_exposure=h,
        state_asof=prev.isoformat(),
        window_start=carry.get("last_news_at", prev.isoformat()),
        memory={},
        market=carry.get("market", {"regime": "unknown"}),
        alpha=FINAL_ALPHA,
        reflection=reflection,
    )
    remaining = 65536 - len(
        json.dumps(packet, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    )
    packet["memory"] = compact_memory(
        memory.get("events", []),
        memory.get("lessons", []),
        memory.get("active_overflow", False),
        budget=min(36000, remaining),
    )
    encoded = json.dumps(packet, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > 65536:
        raise ValueError("compressed carry exceeds 64 KiB")
    dest.mkdir(parents=True, exist_ok=True)
    if command:
        parse_command(command["command"])
        if stamp(command["received_at"]) >= cutoff + pd.Timedelta(hours=8, minutes=30):
            raise ValueError("after JSON freeze")
        (dest / "parameters.json").write_text(
            json.dumps(dict(command, trading_date=str(day.date())), ensure_ascii=False), encoding="utf8"
        )
    elif (dest / "parameters.json").exists():
        raise ValueError("destination contains a stale human instruction")
    (dest / "message.md").write_bytes(encoded)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("carry")
    p.add_argument("universe", nargs="?", help="optional dated batch universe JSON")
    p.add_argument("dest")
    p.add_argument("--calendar", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--command")
    opt = p.parse_args()
    read = lambda name: json.loads(Path(name).read_text("utf-8-sig"))
    export(
        opt.day,
        read(opt.carry),
        read(opt.universe) if opt.universe else None,
        Path(opt.dest),
        read(opt.command) if opt.command else None,
        calendar_path=opt.calendar,
        scores_path=opt.scores,
    )
