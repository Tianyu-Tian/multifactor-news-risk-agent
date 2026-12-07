"""Course archive selector and original publisher timestamp verification."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx
import pandas as pd
from submission.risk_rules import CN,stamp

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
SUBJECTS=re.compile(r"央行|人民银行|美联储|证监会|国务院|财政部|银行体系|全球市场|国际油价|中东局势|霍尔木兹|关税|金融市场|流动性|资本市场|A股市场|宏观经济")
ACTIONS=re.compile(r"发布|宣布|实施|升级|中断|封锁|停火|制裁|上调|下调|加息|降息|降准|逆回购|违约|发行|暂停|增长|下滑|下跌|上涨|紧缩|宽松")
MAX_PER_DAY=3


def original_url(url):
    p=urlsplit(str(url))
    if p.hostname not in {"finance.eastmoney.com","stock.eastmoney.com","money.eastmoney.com","global.eastmoney.com",
                          "fund.eastmoney.com","futures.eastmoney.com","bond.eastmoney.com"}: return None
    if not re.fullmatch(r"/a/\d+\.html",p.path): return None
    return "https://"+p.hostname+p.path


def select():
    selected=[]; coverage={}
    for path in sorted((CACHE/"news").glob("*.parquet")):
        a,b=path.stem.split("_")
        missing_file=path.with_suffix(".missing.json")
        missing=set(json.loads(missing_file.read_text()) if missing_file.exists() else [])
        f=pd.read_parquet(path)
        for day in pd.date_range(a,b):
            coverage[str(day.date())]=None if str(day.date()) in missing or f.empty else 0
        if f.empty: continue
        for day,group in f.groupby("published_date"):
            key=str(day);coverage[key]=len(group)
            ranked=[]
            for row in group.itertuples():
                title=str(row.title);url=original_url(row.url)
                if not url:continue
                subjects=set(SUBJECTS.findall(title));actions=set(ACTIONS.findall(title))
                if subjects and actions:
                    ranked.append((-(len(subjects)+len(actions)),str(row.document_id),url,title,
                                   row.content if isinstance(row.content,str) else "",getattr(row,"retrieved_at",None)))
            seen=set()
            for _,identifier,url,title,text,receipt in sorted(ranked):
                if title in seen: continue
                seen.add(title)
                selected.append(dict(document_id=identifier,published_date=key,url=url,title=title,text=text[:800],
                                     archive_retrieved_at=str(receipt) if pd.notna(receipt) else None))
                if len(seen)==MAX_PER_DAY:break
    return selected,coverage


def verify(row):
    url=row["url"]
    out=CACHE/"publisher"/(sha256(url.encode()).hexdigest()+".json")
    if out.exists():
        cached=json.loads(out.read_text(encoding="utf8"))
        if cached.get("parser")==2:return cached
    out.parent.mkdir(exist_ok=True,parents=True)
    try:
        r=httpx.get(url,timeout=12,follow_redirects=False);r.raise_for_status()
        page=r.content.decode("utf-8",errors="replace")
        if "charset=gb" in page[:1100].lower() or 'charset="gb' in page[:1100].lower():
            page=r.content.decode("gb18030",errors="replace")
        head=re.search(r"<title[^>]*>(.*?)</title>",page,re.I|re.S)
        canonical=re.sub(r"[\W_]+","",row["title"])
        if not head or canonical not in re.sub(r"[\W_]+","",unescape(head[1])): raise ValueError("title_mismatch")
        # Publisher's labelled publication-time element; never infer from the URL or body anecdotes.
        match=re.search(r'<div[^>]+class=["\x27]\s*(?:time|item)\s*["\x27][^>]*>\s*(\d{4})年(\d{1,2})月(\d{1,2})日\s*(\d{1,2}):(\d{2})',page,re.I)
        if not match: raise ValueError("publisher_time_missing")
        dt=datetime(*map(int,match.groups()),tzinfo=CN)
        receipt=datetime.now(CN).isoformat()
        # Inclusive end-of-minute plus conservative archive day-end and five minutes transport margin.
        next_day=datetime.combine(datetime.fromisoformat(row["published_date"]).date()+timedelta(days=1),time.min,CN)
        article=re.search(r'id=["\x27]ContentBody["\x27][^>]*>(.*?)(?:</div>|$)',page,re.I|re.S)
        paragraphs=re.findall(r'<p[^>]*>(.*?)</p>',article[1],re.I|re.S) if article else []
        article_text=re.sub(r'\s+',' ',unescape(re.sub(r'<[^>]*>','',' '.join(paragraphs)))).strip()
        if not row["text"] and not article_text:raise ValueError("missing_body")
        answer=dict(status="verified",published_at=dt.isoformat(),available_at=max(next_day,dt+timedelta(minutes=6)).isoformat(),
                    verified_at=receipt,sha256=sha256(r.content).hexdigest(),text=row["text"] or article_text[:800])
    except (httpx.HTTPError,ValueError) as e:
        answer=dict(status=type(e).__name__,detail=str(e)[:130])
    answer["parser"]=2
    out.write_text(json.dumps(answer,ensure_ascii=False),encoding="utf8")
    return answer


def catalog(fetch=False):
    selected,coverage=select()
    if fetch:
        with ThreadPoolExecutor(3) as pool: meta=list(pool.map(verify,selected))
    else:
        meta=[]
        for row in selected:
            path=CACHE/"publisher"/(sha256(row["url"].encode()).hexdigest()+".json")
            meta.append(json.loads(path.read_text(encoding="utf8")) if path.exists() else {"status":"not_checked"})
    return [dict(r,**s) for r,s in zip(selected,meta)],coverage

if __name__=="__main__":
    import collections
    rows,cov=catalog(True)
    print("source_days",len(cov),"archive_rows",sum(n or 0 for n in cov.values()),"candidates",len(rows),
          "verification",dict(collections.Counter(r["status"] for r in rows)))
