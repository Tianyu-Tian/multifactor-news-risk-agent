import unittest
from datetime import datetime, timedelta
from importlib.util import find_spec

import pandas as pd

from learning import POLICY, PolicyManager, evaluate, reflect
from submission.event_memory import assess, retrieve, compact_memory
from submission.planning_review import evaluate_carry
from submission.risk_rules import CN

HAS_SDK = find_spec("arena_sdk") is not None


class LearningChecks(unittest.TestCase):
    at = "2026-10-19T14:50:00+08:00"

    @unittest.skipUnless(HAS_SDK, "requires the course SDK")
    def test_exchange_uses_course_market_with_optional_batch_subset(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from daily_exchange import export

        symbols = [f"600{i:03}" for i in range(40)]
        cal = pd.DataFrame(dict(cal_date=["2026-10-29", "2026-10-30", "2026-11-02"], is_open=["1"] * 3))
        scores = pd.DataFrame(
            dict(
                symbol=symbols,
                trade=pd.Timestamp("2026-10-30"),
                signal=pd.Timestamp("2026-10-29"),
                diagnostic_mean=range(40),
            )
        )
        carry = dict(
            state_asof="2026-10-29T16:00:00+08:00", agent_exposure=1.0, human_exposure=1.0, old_base={symbols[0]: 1.0}
        )
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for roster, expected in ((None, {s: 0.25 for s in symbols[-4:]}), (symbols[:3], carry["old_base"])):
                with patch("daily_exchange.pd.read_parquet", side_effect=[cal, scores]):
                    export("2026-10-30", carry, roster, dest,
                           calendar_path=dest / "calendar.parquet", scores_path=dest / "scores.parquet")
                packet = json.loads((dest / "message.md").read_text("utf8"))
                self.assertEqual(packet["new_base"], expected)
                self.assertEqual(packet["normal"], roster is None)

    @unittest.skipUnless(HAS_SDK, "requires the course SDK")
    def test_course_model_schema(self):
        from arena_sdk.llm._validation import validate_schema, ValidationLimits
        from submission.event_memory import SCHEMA

        validate_schema(SCHEMA, ValidationLimits())

    def row(self, title):
        return dict(document_id=title, title=title, text=title, published_at=self.at, available_at=self.at)

    def test_pit_failure_resolution_and_rejected_candidate(self):
        market = {"regime": "falling"}
        r = self.row("霍尔木兹海峡封锁")
        ev, d = assess([r], [], [], self.at, market, 1.0, POLICY)
        self.assertEqual(d["agent_exposure"], 0.5)
        dup, d = assess([r], ev, [], self.at, market, 0.5, POLICY)
        self.assertFalse(dup)
        for rows in ([], [dict(r, available_at="2027-01-01T00:00:00+08:00")]):
            held = assess(rows, ev, [], self.at, market, 0.5, POLICY)[1]
            self.assertEqual(held["agent_exposure"], 0.5)
            self.assertEqual(held["effective_risk_level"], "high")
            self.assertIsNone(held["risk_level"])
        nxt, d = assess([self.row("霍尔木兹恢复通航")], ev, [], self.at, market, 0.5, POLICY)
        self.assertEqual(nxt[0]["event_id"], ev[0]["event_id"])
        self.assertEqual(d["agent_exposure"], 1)
        reject, d = assess([self.row("公司新产品发布")], ev, [], self.at, market, 0.5, POLICY)
        self.assertEqual(reject[0]["status"], "rejected")
        self.assertEqual(d["agent_exposure"], 0.5)

        def fail(p, s):
            raise RuntimeError()

        self.assertEqual(assess([r], [], [], self.at, market, 0.5, POLICY, fail)[1]["agent_exposure"], 0.5)

    def test_case_retrieval_and_duration_outside_known_topic_dictionary(self):
        r = self.row("清算系统维护持续3天")
        judgment = dict(
            document_id=r["document_id"],
            event_key="clearing",
            event_type="market_liquidity",
            status="active",
            summary=r["title"],
            evidence=r["title"],
            impact_channel="跨行结算",
            risk_level="high",
            confidence=0.9,
            reason="清算中断",
            tags=["清算系统"],
            resolution_conditions=["恢复清算"],
            duration_days=3,
        )
        generate = lambda prompt, schema: {"judgments": [judgment]}
        cases, _ = assess([r], [], [], self.at, dict(regime="falling"), 1.0, POLICY, generate)
        self.assertEqual(cases[0]["expected_duration_days"], 3)
        self.assertEqual(cases[0]["resolution_conditions"], ["恢复清算"])
        self.assertEqual(
            retrieve(cases, [], "清算系统维护进展", "rising", self.at)[0]["event_id"], cases[0]["event_id"]
        )
        judgment["duration_days"] = 10
        uncited, _ = assess([r], [], [], self.at, dict(regime="falling"), 1.0, POLICY, generate)
        self.assertIsNone(uncited[0]["expected_duration_days"])

        def partial(prompt, schema):
            if r["title"] not in prompt:
                raise RuntimeError("unavailable batch")
            return {"judgments": [judgment]}

        rows = [self.row("未能读取的候选" + str(i)) for i in range(5)] + [r]
        _, decision = assess(rows, [], [], self.at, dict(regime="falling"), 1.0, POLICY, partial)
        self.assertEqual(
            (decision["classifier_status"], len(decision["failed_news_ids"]), decision["agent_exposure"]),
            ("partial", 5, 0.5),
        )
        _, held = assess(rows, [], [], self.at, dict(regime="falling"), 0.2, POLICY, partial)
        self.assertEqual(held["agent_exposure"], 0.2)

    def test_validated_lessons_change_only_later_decisions(self):
        article = self.row("美联储宣布加息")
        ctx = dict(regime="falling")
        lesson = dict(
            lesson_id="prior",
            created_at=self.at,
            event_category="monetary_policy",
            status="validated",
            tags=["rates"],
        )
        d = assess([article], [], [lesson], self.at, ctx, 1.0, POLICY)[1]
        self.assertEqual(d["agent_exposure"], 0.8)
        lesson["created_at"] = "2027-01-01T00:00:00+08:00"
        self.assertEqual(assess([article], [], [lesson], self.at, ctx, 1.0, POLICY)[1]["agent_exposure"], 0.5)

    def test_missed_risk_requires_new_nonoverlapping_outcomes(self):
        days = pd.date_range("2026-01-05", periods=5, freq="14D", tz=CN).to_pydatetime()
        events = []
        evaluations = []
        for n, day in enumerate(days):
            key = str(n)
            ts = day.isoformat()
            events.append(
                dict(
                    event_id=key,
                    event_type="monetary_policy",
                    status="rejected",
                    tags=["rates"],
                    available_at=ts,
                )
            )
            evaluations.append(
                dict(
                    decision_at=ts,
                    available_at=(day + timedelta(days=7)).isoformat(),
                    horizon=5,
                    event_ids=[key],
                    prediction="low",
                    base_return=-0.03,
                )
            )
        first = (days[0] + timedelta(days=8)).isoformat()
        final = (days[-1] + timedelta(days=8)).isoformat()
        hyp = reflect(first, events[:1], [], evaluations[:1], [], [], POLICY)[0]
        self.assertEqual(
            (hyp[0]["event_category"], hyp[0]["status"]), ("missed:monetary_policy", "hypothesis")
        )
        self.assertEqual(reflect(first, events[:1], [], evaluations[:1], hyp, [], POLICY)[0], [])
        update = reflect(final, events, [], evaluations, hyp, [], POLICY)[0]
        self.assertEqual((update[0]["status"], update[0]["sample_size"]), ("validated", 4))
        self.assertNotIn("0", update[0]["supporting_episode_ids"])
        self.assertEqual(retrieve([], hyp + update, "美联储", "falling", first), hyp)
        self.assertEqual(retrieve([], hyp + update, "美联储", "falling", final), update)

    def test_platform_carry_prioritizes_open_cases_and_signals_omissions(self):
        import json

        rows = [
            dict(
                event_id=str(i),
                available_at=self.at,
                status="active",
                summary="甲" * 500,
                source_news_ids=[str(i)],
            )
            for i in range(20)
        ]
        rows.append(dict(rows[-1], event_id="new", status="resolved"))
        carry = compact_memory(rows, [], budget=2400)
        self.assertLessEqual(len(json.dumps(carry, ensure_ascii=False, separators=(",", ":")).encode()), 2400)
        self.assertTrue(carry["active_overflow"])
        self.assertTrue(carry["events"])
        self.assertTrue(all(e["status"] == "active" for e in carry["events"]))

    def test_evaluation_maturity_and_fee_reward(self):
        r = dict(
            equity=100.0, pretrade=100.0, turnover=0.0, cost=0.0, morning_cost=0.0, target=0.5, exposure=0.5
        )
        a = [r, dict(r, equity=95.0)]
        b = [r, dict(r, equity=90.0)]
        ev = evaluate(a, b, [1.0, 0.98], 0, 1)
        self.assertAlmostEqual(ev["reward"], 0.075)
        with self.assertRaises(ValueError):
            evaluate(a, b, [1.0, 0.98], 0, 5)
        marks = [
            dict(
                date=f"2026-10-{19 + i}",
                session=i,
                available_at=f"2026-10-{19 + i}T15:00:00+08:00",
                agent=v,
                baseline=b[i],
            )
            for i, v in enumerate(a)
        ]
        dec = [dict(decision_at=self.at, decision_id="sample")]
        self.assertEqual(evaluate_carry(marks, dec, datetime(2026, 10, 20, 14, tzinfo=CN)), [])
        self.assertAlmostEqual(
            evaluate_carry(marks, dec, datetime(2026, 10, 21, tzinfo=CN))[0]["reward"], 0.075
        )

    def test_policy_forward_and_rollback(self):
        pm = PolicyManager()
        c = pm.propose({"confidence": 0.8}, self.at)
        with self.assertRaises(ValueError):
            pm.propose({"confidence": 0.1}, self.at)
        cutoff = "2027-12-31T15:00:00+08:00"
        rows = [
            dict(
                start="2026-10-01T15:00:00+08:00",
                end="2026-10-15T15:00:00+08:00",
                episode="past",
                reward_delta=1.0,
                cost_delta=0.0,
                net_delta=1.0,
                drawdown_delta=0.0,
                candidate_id=c["candidate_id"],
            )
        ]
        self.assertFalse(pm.validate(c, rows, cutoff))
        for i, d in enumerate(pd.date_range("2026-11-01", periods=12, freq="7D", tz=CN).to_pydatetime()):
            rows.append(
                dict(rows[0], start=d.isoformat(), end=(d + timedelta(days=5)).isoformat(), episode=str(i))
            )
        self.assertTrue(pm.validate(c, rows, cutoff))
        pm.rollback(1, "2028-01-01")
        self.assertEqual(pm.active["confidence"], 0.75)


if __name__ == "__main__":
    unittest.main()
