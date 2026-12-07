import json
from datetime import date
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
import numpy as np
from human import Inbox

ROOT = Path(__file__).resolve().parent
HAS_SDK = find_spec("arena_sdk") is not None


class ReplayTests(unittest.TestCase):
    def test_missing_minute_and_t1(self):
        from engine import execute

        raw=np.array([10.]);u=np.array([0.]);locked=u.copy()
        def trade(c,w,p,v):
            return execute(c,u,locked,np.array([w]),raw,np.array([p]),np.array([v]),np.ones(1),raw*1.1,raw*.9,raw)
        c,rec,amt,_=trade(10000,1.,float("nan"),0);self.assertEqual(amt,0)
        self.assertEqual(rec[0][-1],"minute_missing_or_zero_volume")
        c,_,amt,_=trade(c,.5,10.,10000);self.assertGreater(amt,0)
        c,_,amt,_=trade(c,0.,10.,10000);self.assertEqual(amt,0)
        locked[:]=0;c,_,amt,_=trade(c,0.,10.,10000);self.assertGreater(amt,0)
        self.assertAlmostEqual(c,10000-2*5000*.0006)

    def test_sqlite_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"paper.db";h=Inbox(path)
            h.receive("SET_HUMAN_EXPOSURE 0.2","2026-04-07T08:00:00+08:00","x")
            h.apply("2026-04-07T09:35:00+08:00");h.db.close()
            h=Inbox(path);self.assertEqual(h.status()["human"],.2)
            self.assertFalse(h.apply("2026-04-08T09:35:00+08:00")[0]);h.db.close()

    @unittest.skipUnless(HAS_SDK, "requires the course SDK")
    def test_sdk_active_day(self):
        from arena_sdk.daycheck import run_day_simulation

        d=date(2026,10,30)
        exchange=dict(trading_date=str(d),signal_asof="2026-10-29",normal=True,alpha="diagnostic_mean",
                      state_asof="2026-10-29T16:00:00+08:00",old_base={},new_base={"600000":1.},
                      agent_exposure=.8,human_exposure=.5,window_start="2026-10-22T00:00:00+08:00")
        report=run_day_simulation(ROOT/"submission",trading_date=d,universe=("600000","000001","600519"),
             seed=42,message=json.dumps(exchange).encode(),out_dir=ROOT/"results"/"sdk_active")
        self.assertEqual(report.overall,"PASS");self.assertFalse(report.rejections)
        self.assertEqual(len(report.decisions),46)
        self.assertTrue(any(row.action=="REBALANCE" for row in report.decisions))

    @unittest.skipUnless(HAS_SDK, "requires the course SDK")
    def test_final_month_rejects_wrong_alpha_or_weights(self):
        from arena_sdk.daycheck import run_day_simulation

        packet = dict(trading_date="2026-10-30", signal_asof="2026-10-29", normal=True,
                      state_asof="2026-10-29T16:00:00+08:00", old_base={}, agent_exposure=1.0,
                      human_exposure=1.0, window_start="2026-10-29T14:50:00+08:00")
        stock = {"600000": 1.0}
        variants = [{"new_base": stock}, {"alpha": "diagnostic_orth", "new_base": stock},
                    {"alpha": "diagnostic_mean", "new_base": {"600000": 0.7, "000001": 0.3}}]
        for variant in variants:
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as folder:
                report = run_day_simulation(
                    ROOT/"submission", trading_date=date(2026, 10, 30), universe=("600000","000001","600519"),
                    seed=42, message=json.dumps(dict(packet, **variant)).encode(), out_dir=Path(folder))
                self.assertEqual(report.overall, "PASS")
                self.assertEqual(len(report.decisions), 46)
                self.assertTrue(all(row.action == "HOLD" for row in report.decisions))

if __name__=="__main__":unittest.main()
