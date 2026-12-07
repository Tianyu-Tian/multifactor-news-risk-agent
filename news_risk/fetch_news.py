"""Cache the course's date-stamped archive per week; never infer publication times."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import os
import sys
import json
import pandas as pd
from arena_remote import RemoteResources
from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError

ROOT = Path(__file__).resolve().parent
PACK = ROOT.parent / "student-pack-20261104"
CACHE = ROOT / "cache" / "news"
RESOURCE = "text.news.eastmoney_articles"
FIELDS = ("published_date","document_id","title","url","content")


def fetch(start, end):
    CACHE.mkdir(parents=True, exist_ok=True)
    os.chdir(PACK)
    with RemoteResources.from_env(PACK/".env") as port:
        def week(a,b):
            fields=tuple(f for f in FIELDS if f!="content") if a>=date(2026,10,1) else FIELDS
            try:
                with port.data.query(DataRequest(resource_id=RESOURCE,fields=fields,start_date=a,end_date=b)).iter_batches() as batches:
                    frames=list(batches)
                table=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=FIELDS)
                if "content" not in table:table["content"]=None
                return table
            except DataClientError as exc:
                if exc.error_info.code=="DATA_RESULT_TOO_LARGE" and a<b:
                    m=a+(b-a)//2
                    return pd.concat([week(a,m),week(m+timedelta(days=1),b)],ignore_index=True)
                if a==b and exc.error_info.code in ("DATA_RESULT_TOO_LARGE","DATA_STREAM_INTERRUPTED"):
                    fields=tuple(f for f in FIELDS if f!="content")
                    rows=port.data.query(DataRequest(resource_id=RESOURCE,fields=fields,start_date=a,end_date=b)).read_all()
                    return rows.assign(content=None)
                raise
        while start<=end:
            stop=min(start+timedelta(days=6 if start<date(2026,10,1) else 0),end)
            path=CACHE/f"{start}_{stop}.parquet"
            if not path.exists():
                try:
                    rows=week(start,stop)
                except DataClientError as exc:
                    if exc.error_info.code not in ("DATA_NOT_AVAILABLE","DATA_ACCESS_DENIED"): raise
                    print(start,stop,exc.error_info.code,flush=True)
                    if exc.error_info.code=="DATA_ACCESS_DENIED":
                        path.with_suffix(".status").write_text("DATA_ACCESS_DENIED",encoding="utf8")
                        start=stop+timedelta(days=1)
                        continue
                    # Retry smaller queries: a week can straddle the snapshot horizon.
                    parts=[];missing=[]
                    for day in (pd.date_range(start,stop) if stop>=date(2026,10,1) else []):
                        try: parts.append(week(day.date(),day.date()))
                        except DataClientError as err:
                            if err.error_info.code not in ("DATA_NOT_AVAILABLE","DATA_ACCESS_DENIED"): raise
                            missing.append(str(day.date()))
                    if not parts and not missing: missing=[str(d.date()) for d in pd.date_range(start,stop)]
                    (path.with_suffix(".missing.json")).write_text(json.dumps(missing),encoding="utf8")
                    rows=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=FIELDS)
                rows["retrieved_at"]=datetime.now(timezone.utc).isoformat()
                tmp=path.with_suffix(".part")
                rows.to_parquet(tmp,index=False,compression="zstd");tmp.replace(path)
                print(start,stop,len(rows),flush=True)
            start=stop+timedelta(days=1)


if __name__=="__main__":
    fetch(*(date.fromisoformat(arg) for arg in sys.argv[1:]))
