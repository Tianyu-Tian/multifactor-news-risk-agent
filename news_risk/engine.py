"""Two-clock historical ledger using raw minute prints, round lots and T+1."""
from datetime import datetime,time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from human import Inbox
from submission.risk_rules import CN

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text(encoding="utf-8"))


def execute(cash,units,locked,weights,mark,raw,volume,scale,up,down,reference):
    fee,slip,lot=(SETTINGS[k] for k in ("fee","slippage","lot"))
    value=units*mark
    equity=cash+value.sum()
    valid=np.isfinite(raw)&(raw>0)&np.isfinite(volume)&(volume>0)
    # Use a restrictive 5% band only when the official limit is missing and a pre-close exists.
    upper=np.where(np.isfinite(up),up,np.round(reference*1.05,2))
    lower=np.where(np.isfinite(down),down,np.round(reference*.95,2))
    buy=valid&(raw<upper-1e-6);sell=valid&(raw>lower+1e-6)
    want=weights*equity-value
    unit_price=np.where(valid,raw,1.)
    buy_qty=np.floor(np.maximum(want,0)/unit_price/lot)*lot
    sell_qty=np.floor(np.maximum(-want,0)/unit_price/lot)*lot
    available=np.maximum(units-locked,0)*scale
    sell_qty=np.where(weights==0,available,np.minimum(sell_qty,np.floor(available/lot)*lot))
    sold=np.where(sell,sell_qty,0.)
    bought=np.where(buy,buy_qty,0.)
    proceeds=(sold*unit_price).sum()
    cash_room=cash+proceeds*(1-fee-slip)
    buy_cost=(bought*unit_price).sum()*(1+fee+slip)
    if buy_cost>cash_room and buy_cost>0:
        bought=np.floor(bought*(max(cash_room,0)/buy_cost)/lot)*lot
    quantities=bought-sold
    amount=np.abs(quantities)*unit_price
    cash-=np.dot(quantities,unit_price)+amount.sum()*(fee+slip)
    units+=quantities/scale
    units[np.abs(units)<1e-10]=0
    locked+=bought/scale
    if cash<-.0001 or (units< -1e-8).any():raise ValueError("account_constraint")
    np.testing.assert_allclose(cash+(units*mark).sum(),equity-amount.sum()*(fee+slip),atol=1e-6)
    rows=[]
    for j in np.flatnonzero(np.abs(want)>.01):
        reason="filled"
        if not valid[j]:reason="minute_missing_or_zero_volume"
        elif not np.isfinite(upper[j] if want[j]>0 else lower[j]):reason="unknown_limit"
        elif (want[j]>0 and not buy[j]) or (want[j]<0 and not sell[j]):reason="price_limit"
        elif want[j]<0 and locked[j]>0 and abs(quantities[j]*unit_price[j]-want[j])>.01:reason="T+1_or_lot"
        elif quantities[j]==0:reason="lot_or_cash"
        rows.append((j,want[j],raw[j],quantities[j],amount[j],amount[j]*fee,amount[j]*slip,reason))
    return cash,rows,amount.sum(),equity


def simulate(
    label, m, schedule, decisions, commands=(), human_db=":memory:", on_close=None,
    through=None, *, morning_quotes=None,
):
    """Run a ledger on provided prices and target dates. Morning quotes are optional."""
    inbox=Inbox(human_db)
    for received,raw,identifier in commands:inbox.receive(raw,received,identifier)
    n=len(m.names);units=np.zeros(n);base=np.zeros(n);cash=float(SETTINGS["initial_cash"])
    daily=[];orders=[];timeline=[]
    days=m.days if through is None else m.days[:through+1]
    for i,day in enumerate(days):
        locked=np.zeros(n)
        for kind,j,new,factor in m.events.get(i,[]):
            if kind=="换股":units[new]+=units[j]*m.scale[i,j]*factor/m.scale[i,new]
            else:cash+=units[j]*m.scale[i,j]*factor
            units[j]=0
        traded=turnover=0.;num=0
        entry_equity=cash+np.dot(units,m.mark[i])
        morning_cost=morning_turnover=0.
        for clock in (SETTINGS["human_execution"], SETTINGS["normal_execution"]):
            at=datetime.combine(day.date(),time.fromisoformat(clock),CN)
            if clock == SETTINGS["human_execution"]:
                changed,ids=inbox.apply(at)
                if not changed:
                    if ids:timeline.append((label,at,"human_no_change",*inbox.status().values(),",".join(ids)))
                    continue
                raw,vol = morning_quotes(day, m) if morning_quotes else (np.full(n, np.nan), np.zeros(n))
                mark=np.where(np.isfinite(raw)&(raw>0),raw*m.scale[i],m.close[i-1] if i else 0.)
                source="human";note=",".join(ids)
            else:
                entry_equity=cash+np.dot(units,m.mark[i])
                block=schedule.get(i)
                if block is not None:
                    base[:]=0
                    base[block["members"]]=1/len(block["members"])
                if callable(decisions):
                    visible_base=base.copy()
                    visible_base.setflags(write=False)
                    dec=decisions(i,day,inbox.status(),visible_base)
                elif i in decisions:
                    dec=decisions[i]
                else:
                    continue
                if block is None and dec["agent_exposure"]==inbox.status()["agent"]:continue
                inbox.agent(dec["agent_exposure"],dec["reason"])
                raw,vol=m.raw[i],m.volume[i];mark=m.mark[i]
                source="normal" if block else "risk"
                note=block["signal"].date().isoformat() if block else dec["reason"]
            state=inbox.status()
            timeline.append((label,at,source,state["agent"],state["human"],state["note"],state["final"],note))
            cash,records,amount,equity=execute(cash,units,locked,base*state["final"],mark,raw,vol,m.scale[i],
                                               m.upper[i],m.lower[i],m.reference[i])
            traded+=amount;turnover+=amount/equity;num+=int(amount>0)
            if clock == SETTINGS["human_execution"]:
                morning_cost=amount*(SETTINGS["fee"]+SETTINGS["slippage"])
                morning_turnover=amount/equity
            orders.extend((label,at,m.names[row[0]],*row[1:]) for row in records)
        eq=(units*m.close[i]).sum();nav=cash+eq;state=inbox.status()
        daily.append((day,label,nav,cash,eq/nav,traded,turnover,traded*SETTINGS["fee"],traded*SETTINGS["slippage"],
                      state["agent"],state["human"],state["final"],num))
        if on_close:
            on_close(i,dict(date=str(day.date()),equity=nav,pretrade=entry_equity,exposure=eq/nav,target=state["final"],
                            turnover=turnover,cost=traded*(SETTINGS["fee"]+SETTINGS["slippage"]),morning_cost=morning_cost,
                            morning_turnover=morning_turnover,executions=num,traded=traded))
    messages=[dict(r) for r in inbox.db.execute("SELECT * FROM commands ORDER BY received,id")]
    inbox.db.close()
    return (pd.DataFrame(daily,columns="date book equity cash exposure traded turnover fees slippage agent human target executions".split()),
            pd.DataFrame(orders,columns="book time symbol requested_value minute_price signed_shares notional fees slippage reason".split()),
            pd.DataFrame(timeline,columns="book time trigger agent human reason final reference".split()),messages)
