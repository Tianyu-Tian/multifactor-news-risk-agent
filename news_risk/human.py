"""Persistent local paper-control inbox. SQLite serializes receipt and idempotent updates."""
import argparse
from datetime import datetime, time
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from submission.risk_rules import CN, final_exposure, parse_command, stamp, unit

ROOT=Path(__file__).resolve().parent


def execution_day(received,days):
    received=stamp(received)
    for day in days:
        at=datetime.combine(day,time(9,35),CN)
        if received<at: return at
    return None


class Inbox:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY, raw TEXT, received TEXT,
            kind TEXT, factor REAL, status TEXT, executed TEXT);
        CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1),
            agent REAL, human REAL, note TEXT);
        INSERT OR IGNORE INTO state VALUES(1,1,1,'initial');
        CREATE TABLE IF NOT EXISTS replay_meta(id INTEGER PRIMARY KEY CHECK(id=1), asof TEXT, frequency TEXT);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if "human_reason" not in {r["name"] for r in self.db.execute("PRAGMA table_info(commands)")}:
                self.db.execute("ALTER TABLE commands ADD COLUMN human_reason TEXT")

    def status(self):
        s=dict(self.db.execute("SELECT agent,human,note FROM state").fetchone())
        return dict(s,final=final_exposure(s['agent'],s['human']))

    def receive(self,raw,received,identifier,human_reason=None):
        try: kind,value=parse_command(raw)
        except ValueError: kind,value="invalid",None
        status="pending" if kind=="set" else "rejected" if kind=="invalid" else "query"
        with self.db:
            old=self.db.execute("SELECT raw FROM commands WHERE id=?",(identifier,)).fetchone()
            if old and old['raw']!=raw: raise ValueError("message_id_conflict")
            self.db.execute("INSERT OR IGNORE INTO commands(id,raw,received,kind,factor,status,human_reason) VALUES(?,?,?,?,?,?,?)",
                (identifier,raw,stamp(received).isoformat(),kind,value,status,human_reason))
        return dict(self.db.execute("SELECT * FROM commands WHERE id=?",(identifier,)).fetchone())

    def apply(self,at):
        at=stamp(at)
        if at.time()!=time(9,35): raise ValueError("not_0935")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows=self.db.execute("SELECT * FROM commands WHERE status='pending' AND received<? ORDER BY received,rowid",
                                 (at.isoformat(),)).fetchall()
            before=self.status()["human"]
            for row in rows:
                self.db.execute("UPDATE commands SET status='applied',executed=? WHERE id=?",(at.isoformat(),row["id"]))
            if rows: self.db.execute("UPDATE state SET human=? WHERE id=1",(rows[-1]["factor"],))
        return before!=self.status()["human"],[r["id"] for r in rows]

    def agent(self,value,note):
        with self.db: self.db.execute("UPDATE state SET agent=?,note=? WHERE id=1",(unit(value),note))

    def sync_replay(self,messages,agent,human,reason,asof,frequency):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            last=self.db.execute("SELECT asof,frequency FROM replay_meta WHERE id=1").fetchone()
            if last and (last["asof"]>asof or last["frequency"]!=frequency):raise ValueError("incompatible_replay_state")
            for msg in messages:
                if msg["status"]=="applied":
                    self.db.execute("UPDATE commands SET status='applied',executed=? WHERE id=?",(msg["executed"],msg["id"]))
            self.db.execute("UPDATE state SET agent=?,human=?,note=? WHERE id=1",(unit(agent),unit(human),reason))
            self.db.execute("INSERT OR REPLACE INTO replay_meta VALUES(1,?,?)",(asof,frequency))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command");parser.add_argument("--id");parser.add_argument("--db",type=Path,default=ROOT/"cache"/"human.sqlite")
    parser.add_argument("--reason")
    args=parser.parse_args();args.db.parent.mkdir(parents=True,exist_ok=True)
    inbox=Inbox(args.db)
    msg=inbox.receive(args.command,datetime.now(CN),args.id or uuid4().hex,args.reason)
    meta=inbox.db.execute("SELECT asof,frequency FROM replay_meta WHERE id=1").fetchone()
    print(json.dumps({"message":msg,"state":inbox.status(),"paper_snapshot":dict(meta) if meta else None},ensure_ascii=False))
