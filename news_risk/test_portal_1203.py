"""Regression cases for the portal's full-market intraday feed."""
import json
import unittest
from datetime import datetime
from importlib.util import find_spec
from types import SimpleNamespace as NS

import pandas as pd
from submission.risk_rules import CN


@unittest.skipUnless(find_spec("arena_sdk") is not None, "requires the course SDK")
class MarketScopeTests(unittest.TestCase):
    def setUp(self):
        from submission.agent import Plan

        self.target, self.holding, self.unrelated = "600000", "600519", "600010"
        self.plan = Plan(ready=True, normal=True, new_base=json.dumps({self.target: 1.0}))
        self.context = NS(
            execution_feedback=None,
            decision_time=datetime(2026, 10, 30, 14, 55, tzinfo=CN),
            rebalance_policy=NS(can_rebalance=True, remaining_rebalances=46),
            account=NS(equity=100_000, positions={self.holding: NS(quantity=100, sellable_quantity=100)}),
        )
        self.update = NS(
            last_sequence=8, data_gaps={}, bar_absences={},
            instrument_statuses={(8, s): NS(buy_allowed=True, sell_allowed=True)
                                 for s in (self.target, self.holding)},
            bars=pd.DataFrame([(8, self.target, 10.), (8, self.holding, 12.)],
                              columns=["sequence", "symbol", "close"]),
        )

    def action(self):
        from submission.agent import Agent, State

        return Agent().on_market_update(self.update, self.context, self.plan, State()).action

    def test_unrelated_gaps_and_earlier_minutes_do_not_block_last_reference(self):
        self.update.data_gaps = {(8, self.unrelated): "missing", (7, self.target): "missing"}
        self.assertEqual(self.action(), "REBALANCE")

    def test_relevant_gaps_and_suspension_hold_whole_account(self):
        for stock in (self.target, self.holding):
            for field in ("data_gaps", "bar_absences"):
                with self.subTest(stock=stock, field=field):
                    getattr(self.update, field)[(8, stock)] = "missing"
                    self.assertEqual(self.action(), "HOLD")
                    getattr(self.update, field).clear()

    def test_missing_holding_quote_even_on_complete_batch(self):
        self.update.bars = self.update.bars.iloc[:1]
        self.assertEqual(self.action(), "HOLD")

    def test_direction_and_sellable_quantity(self):
        self.update.instrument_statuses[8, self.target].buy_allowed = None
        self.assertEqual(self.action(), "HOLD")
        self.update.instrument_statuses[8, self.target].buy_allowed = True
        self.update.instrument_statuses[8, self.holding].sell_allowed = False
        self.assertEqual(self.action(), "HOLD")
        self.update.instrument_statuses[8, self.holding].sell_allowed = True
        self.context.account.positions[self.holding].sellable_quantity = 0
        self.assertEqual(self.action(), "HOLD")
