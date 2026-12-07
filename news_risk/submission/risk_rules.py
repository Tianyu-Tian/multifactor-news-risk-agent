"""Pure rules shared by the offline replay and the course submission."""
import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone

CN = timezone(timedelta(hours=8))
LEVELS = {"low":1.0, "moderate":0.8, "high":0.5, "critical":0.2}
MIN_CONFIDENCE = .75
CATEGORIES = ("macro","monetary_policy","financial_system","geopolitics","regulation","market_liquidity")
SCOPES = ("broad_market","multi_sector")
PROPERTIES = {"document_id":{"type":"string"}, "event_key":{"type":"string"},
              "event_type":{"type":"string","enum":list(CATEGORIES)},
              "event_summary":{"type":"string"}, "market_scope":{"type":"string","enum":list(SCOPES)},
              "risk_level":{"type":"string","enum":list(LEVELS)}, "confidence":{"type":"number"},
              "evidence":{"type":"string"}, "reason":{"type":"string"}}
SCHEMA = {"type":"object","properties":{"events":{"type":"array","items":{"type":"object","properties":PROPERTIES,
          "required":list(PROPERTIES),"additionalProperties":False}}},"required":["events"],"additionalProperties":False}


def unit(value):
    if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError("invalid_exposure_or_confidence")
    return float(value)


def final_exposure(agent,human):
    return unit(agent)*unit(human)


def parse_command(raw):
    if not isinstance(raw,str): raise ValueError("invalid_command")
    s=raw.strip()
    if s in ("GET_CURRENT_EXPOSURE","GET_RISK_STATUS"): return s,None
    if s in ("RESTORE_HUMAN_EXPOSURE","恢复人工仓位","恢复人工仓位到100%"): return "set",1.
    s=re.sub(r"^(?:今天市场可能出现黑天鹅事件|风险已经缓解)[，,]\s*","",s)
    m=re.fullmatch(r"SET_HUMAN_EXPOSURE\s+(0(?:\.\d+)?|1(?:\.0+)?)",s)
    if m: return "set",unit(float(m[1]))
    m=re.fullmatch(r"(?:紧急)?(?:将|把)?(?:人工)?仓位(?:降至|降到|调至|设为|恢复到)\s*(\d+(?:\.\d+)?)\s*[%％][。！]?",s)
    if m: return "set",unit(float(m[1])/100)
    if re.fullmatch(r"恢复人工仓位到\s*100\s*[%％][。！]?",s):return "set",1.
    raise ValueError("invalid_command")


def stamp(value):
    d=datetime.fromisoformat(str(value))
    if d.tzinfo is None: raise ValueError("timezone_required")
    return d.astimezone(CN)


def prompt(rows):
    evidence=[{k:r[k] for k in ("document_id","title","text","published_at")} for r in rows]
    return ("你是 A 股组合风控研究员。仅依据下列原文识别已发生的跨行业或全市场风险，"
            "排除传闻、单公司、仅有情绪用词和事后知识。低风险或无事件返回空数组。"
            "解释影响渠道，evidence 必须逐字引用，event_key 用主体、事实与发生日组成，同一事件共用。"
            "不输出股票、仓位或交易。每事件关联一个 document_id。资料："+
            json.dumps(evidence,ensure_ascii=False))

def evidence_spans(source,quote):
    if len(quote.strip())<4:return []
    if quote in source:
        i=source.index(quote);return [[i,i+len(quote)]]
    parts=[p.strip() for p in re.split(r"(?:…+|\.{3,})",quote) if p.strip()]
    if len(parts)<2 or any(len(p)<4 for p in parts):return []
    spans=[];end=0
    for part in parts:
        i=source.find(part,end)
        if i<0:return []
        end=i+len(part);spans.append([i,end])
    return spans


def classify(rows, generate):
    events=[]
    # Keep individual calls comfortably below the course's 64KB budget.
    for pos in range(0,len(rows),8):
        batch=rows[pos:pos+8]
        by_id={r["document_id"]:r for r in batch}
        data=generate(prompt(batch),SCHEMA)
        if isinstance(data,dict) and isinstance(data.get("events"),list):
            def bad_citation(e):
                if not isinstance(e,dict) or not isinstance(e.get("evidence"),str):return True
                r=by_id.get(e.get("document_id"))
                return r is None or not evidence_spans(r["title"]+" "+r["text"],e["evidence"])
            if any(bad_citation(e) for e in data["events"]):
                data=generate(prompt(batch)+"\n引用校验未通过。每条 evidence 只复制一段连续、逐字相同的原文，勿补标点、勿拼接、不加引号。不能给出原文证据的事件请省略。",SCHEMA)
        if not isinstance(data,dict) or set(data)!={"events"} or not isinstance(data["events"],list):
            raise ValueError("invalid_model_schema")
        for e in data["events"]:
            if not isinstance(e,dict) or set(e)!=set(PROPERTIES): raise ValueError("invalid_event_schema")
            if any(not isinstance(e[k],str) or not e[k].strip() for k in PROPERTIES if k!="confidence"):
                raise ValueError("empty_event_field")
            r=by_id.get(e["document_id"])
            spans=evidence_spans(r["title"]+" "+r["text"],e["evidence"]) if r else []
            if not spans: raise ValueError("ungrounded_evidence")
            if e["event_type"] not in CATEGORIES or e["market_scope"] not in SCOPES or e["risk_level"] not in LEVELS:
                raise ValueError("invalid_event_label")
            confidence=unit(e["confidence"])
            if confidence<MIN_CONFIDENCE: continue
            key=re.sub(r"\W+","",e["event_key"].casefold())
            if not key: raise ValueError("empty_key")
            events.append(dict(e,event_id=hashlib.sha256(key.encode()).hexdigest()[:16],source="东方财富",evidence_spans=spans,
                               source_url=r["url"],published_at=r["published_at"],available_at=r["available_at"]))
    merged={}
    for e in sorted(events,key=lambda item:(LEVELS[item["risk_level"]],-item["confidence"],item["document_id"])):
        merged.setdefault(e["event_id"],e)
    return list(merged.values())


def decide(start,end,decision_time,rows,previous,generate,source_status="ok"):
    start,end,at=map(stamp,(start,end,decision_time))
    if not start<end<=at: raise ValueError("invalid_news_window")
    visible={}
    for r in rows:
        published,available=stamp(r["published_at"]),stamp(r["available_at"])
        if published<=available and start<available<=end and published<=end:
            visible.setdefault(r["document_id"],r)
    result=dict(window_start=start.isoformat(),window_end=end.isoformat(),decision_time=at.isoformat(),
                events=[],aggregate_risk_level=None,agent_exposure=unit(previous),source_status=source_status,
                articles=len(visible),status="hold_previous",reason=source_status)
    if source_status not in ("ok","archive_partial") or not visible:
        if source_status=="ok": result["reason"]="empty_window"
        return result
    try: events=classify(sorted(visible.values(),key=lambda r:r["document_id"]),generate)
    except Exception as err:
        detail=str(err)
        safe=detail if re.fullmatch(r"(?:MODEL_[A-Za-z0-9_]+|[a-z_]{1,48})",detail) else type(err).__name__
        result["reason"]="classifier_failed:"+safe
        return result
    level=min((e["risk_level"] for e in events),key=LEVELS.get,default="low")
    if source_status=="archive_partial" and LEVELS[level]>=previous:
        result.update(events=events,aggregate_risk_level=level,reason="partial_archive_no_increase")
        return result
    result.update(events=events,aggregate_risk_level=level,agent_exposure=LEVELS[level],status="classified",
                  reason="最高可信系统性事件等级" if events else "已审阅材料中无达阈值的系统性事件")
    return result
