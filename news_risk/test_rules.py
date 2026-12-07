import unittest
from datetime import date,timedelta
from human import Inbox,execution_day
from submission.risk_rules import LEVELS,final_exposure,decide,parse_command,stamp

START="2026-04-01T14:50:00+08:00"
END="2026-04-30T14:50:00+08:00"
ROW=dict(document_id="1",title="测试公告",text="测试证据",url="https://example.org/test",
         published_at="2026-04-15T11:15:00+08:00",available_at="2026-04-15T11:20:00+08:00")


class Rules(unittest.TestCase):
    def test_risk_and_dedupe(self):
        for level,expected in zip(LEVELS,[1,.8,.5,.2]):
            event=dict(document_id="1",event_type="monetary_policy",event_key="同一事件",event_summary="测试",
                       market_scope="broad_market",risk_level=level,confidence=.9,evidence="测试证据",reason="测试机制")
            out=decide(START,END,END,[ROW],1,lambda *_:{"events":[event,event]})
            self.assertEqual((out["agent_exposure"],len(out["events"])),(expected,1))

    def test_state(self):
        h=Inbox(":memory:");h.agent(.8,"test")
        h.receive("SET_HUMAN_EXPOSURE 0.5",START,"once")
        h.receive("SET_HUMAN_EXPOSURE 0.5",START,"once")
        for d,expected in [("02",.5),("03",.5),("07",1.)]:
            if d=="07": h.receive("RESTORE_HUMAN_EXPOSURE","2026-04-06T12:00:00+08:00","twice")
            h.apply("2026-04-"+d+"T09:35:00+08:00")
            self.assertEqual(h.status()["human"],expected);self.assertEqual(h.status()["agent"],.8)
        self.assertEqual(final_exposure(.8,.5),.4)
        with self.assertRaises(ValueError):parse_command("少买点")

    def test_time(self):
        future=dict(ROW,published_at="2026-04-30T14:51:00+08:00",available_at="2026-04-30T14:51:00+08:00")
        for rows in [[],[future],[dict(ROW,available_at=START)]]:
            self.assertEqual(decide(START,END,END,rows,.5,None)["agent_exposure"],.5)
        for source,fn in [("failed",None),("ok",lambda *_:{"wrong":1})]:
            self.assertEqual(decide(START,END,END,[ROW],.8,fn,source)["status"],"hold_previous")
        self.assertEqual(execution_day("2026-04-03T09:35:00+08:00",[date(2026,4,3),date(2026,4,7)]).day,7)

if __name__=="__main__": unittest.main()
