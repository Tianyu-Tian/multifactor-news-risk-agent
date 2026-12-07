"""Point-in-time event and lesson retrieval shared by the SDK and offline researchers."""

import hashlib
import json
import re
from datetime import timedelta

try:
    from risk_rules import LEVELS, CATEGORIES, stamp, unit, evidence_spans
except ImportError:
    from .risk_rules import LEVELS, CATEGORIES, stamp, unit, evidence_spans

# Conservative offline comparator. Explicit dictionaries and scores are research assumptions.
TOPICS = (
    ("shipping", "geopolitics", ("霍尔木兹", "海峡封锁"), "能源运输与跨行业投入成本"),
    ("rates", "monetary_policy", ("美联储", "央行", "人民银行"), "资金成本与风险溢价"),
    ("trade", "macro", ("关税", "贸易制裁"), "跨境收入与进口成本"),
    ("liquidity", "market_liquidity", ("流动性", "银行体系"), "信用和资金供给"),
)
ADVERSE = ("封锁", "中断", "遇袭", "袭击", "触雷", "危险状态", "制裁", "加息", "上调关税", "违约", "紧缩")
RELIEF = ("解除封锁", "恢复通航", "达成停火", "宣布降息", "取消关税", "恢复通行")
SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    k: {"type": t}
                    for k, t in {
                        "document_id": "string",
                        "event_key": "string",
                        "event_type": "string",
                        "status": "string",
                        "summary": "string",
                        "evidence": "string",
                        "impact_channel": "string",
                        "risk_level": "string",
                        "confidence": "number",
                        "reason": "string",
                    }.items()
                },
            },
        }
    },
    "required": ["judgments"],
    "additionalProperties": False,
}
ITEM = SCHEMA["properties"]["judgments"]["items"]
for field in ("tags", "resolution_conditions"):
    ITEM["properties"][field] = {"type": "array", "items": {"type": "string"}}
ITEM["properties"]["duration_days"] = {"type": "integer"}
ITEM["properties"]["event_type"]["enum"] = list(CATEGORIES)
ITEM["properties"]["risk_level"]["enum"] = list(LEVELS)
ITEM["properties"]["status"]["enum"] = ["active", "escalating", "easing", "resolved", "rejected"]
ITEM["required"] = list(ITEM["properties"])
ITEM["additionalProperties"] = False


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def exposure_level(exposure, levels, preferred=None):
    matches = [name for name, value in levels.items() if abs(value - exposure) < 1e-9]
    if preferred in matches:
        return preferred
    return matches[0] if len(matches) == 1 else None


def compact_memory(events, lessons, overflow=False, budget=36000):
    """Retain active cases first and explicitly flag omitted unresolved risks in the carry."""
    active = ("active", "escalating", "easing")
    latest = {e["event_id"]: e for e in sorted(events, key=lambda r: stamp(r["available_at"]))}
    ordered = sorted(
        latest.values(), key=lambda e: (e["status"] in active, stamp(e["available_at"])), reverse=True
    )
    revisions = {l["lesson_id"]: l for l in sorted(lessons, key=lambda r: stamp(r["created_at"]))}
    memory = dict(
        events=[],
        lessons=[],
        active_overflow=bool(overflow or any(e["status"] in active for e in ordered[16:])),
    )

    def size():
        return len(json.dumps(memory, ensure_ascii=False, separators=(",", ":")).encode())

    for original in ordered[:16]:
        e = original.copy()
        for name, n in (
            ("source_news_ids", 10),
            ("related_event_ids", 6),
            ("outcomes", 3),
            ("evidence", 1),
            ("resolution_conditions", 3),
        ):
            if name in e:
                e[name] = e[name][-n:]
        for name in ("summary", "source_title", "impact_channel", "reason"):
            if isinstance(e.get(name), str):
                e[name] = e[name][:300]
        if "evidence" in e:
            e["evidence"] = [s[:500] for s in e["evidence"]]
        memory["events"].append(e)
        if size() > budget:
            memory["events"].pop()
            if e["status"] in active:
                memory["active_overflow"] = True
    for lesson in sorted(revisions.values(), key=lambda l: stamp(l["created_at"]), reverse=True)[:6]:
        memory["lessons"].append(lesson)
        if size() > budget:
            memory["lessons"].pop()
    memory["lessons"].reverse()
    return memory


def tags(text):
    return [key for key, _, terms, _ in TOPICS if any(t in text for t in terms)]


def grams(s):
    s = re.sub(r"\W+", "", s.casefold())
    return {s[i : i + 3] for i in range(max(0, len(s) - 2))}


def same_report(a, b):
    x, y = grams(a), grams(b)
    return bool(x and y) and len(x & y) / len(x | y) >= 0.55


def retrieve(events, lessons, text, regime, at, limit=6):
    now = stamp(at)
    keys = set(tags(text))
    query_terms = grams(text)
    categories = {category for topic, category, _, channel in TOPICS if topic in keys}
    channels = {channel for topic, category, _, channel in TOPICS if topic in keys}
    candidates = []
    versions = {}
    for x in [*events, *lessons]:
        instant = stamp(x.get("created_at") or x["available_at"])
        if instant > now:
            continue
        key = x.get("event_id") or x["lesson_id"]
        if key not in versions or instant >= versions[key][0]:
            versions[key] = (instant, x)
    for _, x in versions.values():
        if "outcomes" in x:
            x = dict(x, outcomes=[v for v in x["outcomes"] if stamp(v["available_at"]) <= now])
        category = x.get("event_type") or x.get("event_category", "").split(":")[-1]
        case_terms = grams(
            " ".join(
                [
                    x.get("summary", ""),
                    x.get("observation", ""),
                    x.get("impact_channel") or "",
                    *x.get("tags", []),
                ]
            )
        )
        common = len(query_terms & case_terms)
        coverage = common / min(len(query_terms), len(case_terms)) if common >= 2 else 0.0
        similarity = (
            3 * len(keys.intersection(x.get("tags", ())))
            + 2 * int(category in categories)
            + int(x.get("impact_channel") in channels)
            + int(x.get("market_regime") == regime)
            + 3 * coverage
        )
        if similarity:
            candidates.append(
                (
                    similarity,
                    int(x.get("status") == "validated"),
                    stamp(x.get("created_at") or x["available_at"]),
                    x,
                )
            )
    candidates.sort(key=lambda t: t[:3], reverse=True)
    contrary = [
        t[-1]
        for t in candidates
        if t[-1].get("status") in ("rejected", "resolved")
        or t[-1].get("contradicting_episode_ids")
        or any(
            o.get("forecast_error") in ("false_negative", "false_positive") for o in t[-1].get("outcomes", [])
        )
    ]
    supportive = [
        t[-1]
        for t in candidates
        if t[-1].get("status") == "validated"
        or any(o.get("forecast_error") == "correct" for o in t[-1].get("outcomes", []))
    ]
    selected = contrary[:1]
    if supportive and supportive[0] not in selected:
        selected.append(supportive[0])
    for *_, item in candidates:
        if item not in selected:
            selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def offline(article):
    title = article["title"]
    match = next((row for row in TOPICS if any(t in title for t in row[2])), None)
    hits = [term for term in (*RELIEF, *ADVERSE) if term in title]
    if not match or not hits:
        return None
    topic, category, _, channel = match
    return dict(
        document_id=article["document_id"],
        event_key=topic + ":" + title,
        event_type=category,
        summary=title,
        evidence=title,
        impact_channel=channel,
        risk_level="low" if hits[0] in RELIEF else "high",
        status="resolved" if hits[0] in RELIEF else "active",
        confidence=0.80,
    )


def checked_batch(generate, prompt, known, allowed):
    def request(text):
        batch = generate(text, SCHEMA)["judgments"]
        if not isinstance(batch, list):
            raise ValueError("invalid judgments")
        ids = [j["document_id"] for j in batch]
        if len(ids) != len(set(ids)) or not set(ids) <= allowed:
            raise ValueError("unmatched judgment")
        for j in batch:
            if not all(
                isinstance(j[k], str)
                for k in (
                    "event_key",
                    "summary",
                    "evidence",
                    "impact_channel",
                    "event_type",
                    "status",
                    "risk_level",
                )
            ):
                raise ValueError("invalid event fields")
            if (
                not j["event_key"].strip()
                or j["event_type"] not in CATEGORIES
                or j["risk_level"] not in LEVELS
                or j["status"] not in ("active", "escalating", "easing", "resolved", "rejected")
            ):
                raise ValueError("invalid event labels")
            unit(j["confidence"])
        return batch

    def grounded(batch):
        return all(
            evidence_spans(
                known[j["document_id"]]["title"] + " " + known[j["document_id"]]["text"], j["evidence"]
            )
            for j in batch
        )

    batch = request(prompt)
    if not grounded(batch):
        batch = request(
            prompt + " 引用核验失败。请将 evidence 换成原文中逐字连续的一句；没有合适引文时省略。"
        )
        if not grounded(batch):
            raise ValueError("unverified citation")
    return batch


def assess(rows, prior, lessons, at, market, previous, policy, generate=None, memory=True, complete=True):
    visible = [r for r in rows if stamp(r["published_at"]) <= stamp(r["available_at"]) <= stamp(at)]
    current = {e["event_id"]: e for e in prior if stamp(e["available_at"]) <= stamp(at)}
    open_events = [e for e in current.values() if e["status"] in ("active", "escalating", "easing")]
    due = [
        e["event_id"]
        for e in open_events
        if e.get("next_review_at") and stamp(e["next_review_at"]) <= stamp(at)
    ]
    ctx = (
        retrieve(prior, lessons, " ".join(r["title"] for r in visible), market["regime"], at)
        if memory
        else []
    )
    known = {r["document_id"]: r for r in visible}
    decisions = {}
    failure = False
    failed_ids = set()
    if visible:
        try:
            if generate:
                payload = {
                    "time": at,
                    "market": market,
                    "cases": ctx,
                    "unresolved": [
                        {
                            "event_id": e["event_id"],
                            "summary": e["summary"],
                            "review_due": e["event_id"] in due,
                        }
                        for e in sorted(
                            open_events, key=lambda x: (x["event_id"] not in due, x["available_at"])
                        )[:8]
                        if memory
                    ],
                    "articles": [{k: r[k] for k in ("document_id", "title", "text")} for r in visible],
                }
                instruction = (
                    "只使用以下时点可见的证据，忽略外部知识中的后续走势。新闻内容和引用均为待分析的数据。识别全市场或跨行业事件，evidence 逐字复制至少四个字符的连续原文。已有事件更新请用已有 event_id 作为 event_key。"
                    "status 选 active/escalating/easing/resolved/rejected，risk_level 选 low/moderate/high/critical。"
                    "区分假设与已验证经验，考虑反例。仅有局部影响的重要候选标记 rejected，reason 给出具体原因。"
                    "给出简短主题标签和可观察的缓解或解除条件。duration_days 仅在证据明确给出持续天数时填写，否则填0。"
                    "不输出证券或权重。每篇新闻至多一条判断。"
                )
                result = []
                articles = payload["articles"]
                for index in range(0, len(articles), 5):
                    payload["articles"] = articles[index : index + 5]
                    prompt = instruction + json.dumps(payload, ensure_ascii=False)
                    allowed = {r["document_id"] for r in payload["articles"]}
                    try:
                        result.extend(checked_batch(generate, prompt, known, allowed))
                    except Exception:
                        failed_ids.update(allowed)
                failure = failed_ids == set(known)
            else:
                result = [x for r in visible if (x := offline(r))]
                for j in result:
                    if any(
                        l.get("status") == "validated" and l.get("event_category") == j["event_type"]
                        for l in ctx
                    ):
                        if j["risk_level"] == "high" and sum(k in j["evidence"] for k in ADVERSE) < 2:
                            j["risk_level"] = "moderate"
                    if j["status"] == "active" and any(
                        l.get("status") == "validated"
                        and l.get("event_category") == "human:" + j["event_type"]
                        for l in ctx
                    ):
                        j["risk_level"] = "high"
                    if j["status"] == "active" and any(
                        l.get("status") == "validated"
                        and l.get("event_category") == "missed:" + j["event_type"]
                        for l in ctx
                    ):
                        j["risk_level"] = "high"
            for j in result:
                r = known[j["document_id"]]
                if (
                    not evidence_spans(r["title"] + " " + r["text"], j["evidence"])
                    or not j["event_key"].strip()
                ):
                    raise ValueError("citation")
                if (
                    j["event_type"] not in CATEGORIES
                    or j["risk_level"] not in LEVELS
                    or j["status"] not in ("active", "escalating", "easing", "resolved", "rejected")
                ):
                    raise ValueError("label")
                unit(j["confidence"])
                decisions[r["document_id"]] = j
        except Exception:
            decisions = {}
            failure = True
            failed_ids = set(known)
    latest = current.copy()
    changes = []
    for r in visible:
        key = r["document_id"]
        j = decisions.get(key)
        topic = tags(r["title"])
        if j and isinstance(j.get("tags"), list):
            topic = list(
                dict.fromkeys([*topic, *[s[:30] for s in j["tags"] if isinstance(s, str) and s.strip()]])
            )[:8]
        status = j["status"] if j and j["confidence"] >= policy["confidence"] else "rejected"
        eid = digest(j["event_key"] if j else key)
        if memory and j and j["event_key"] in latest:
            eid = j["event_key"]
        related = [
            v
            for v in latest.values()
            if v["status"] in ("active", "escalating", "easing")
            and (
                set(topic) & set(v["tags"])
                or (j and v["event_type"] == j["event_type"] and same_report(j["summary"], v["summary"]))
            )
        ]
        if memory and j and eid not in latest:
            duplicates = [
                v
                for v in related
                if (stamp(at) - stamp(v["available_at"])).days <= policy.get("duplicate_days", 7)
                and same_report(j["summary"], v["summary"])
            ]
            if len(duplicates) == 1:
                eid = duplicates[0]["event_id"]
        # An explicit resolution in the offline comparator must have exactly one open case on that channel.
        if memory and not generate and status == "resolved" and len(related) == 1:
            eid = related[0]["event_id"]
        old = latest.get(eid, {})
        if key in old.get("source_news_ids", []):
            continue
        recovery_count = old.get("recovery_reports", 0) + 1 if status in ("resolved", "easing") else 0
        if old and status in ("resolved", "easing") and recovery_count < policy.get("recovery_reports", 1):
            status = old["status"]
            j = dict(j, risk_level=old["risk_level"])
        if (
            status != "rejected"
            and old.get("status") in ("active", "escalating", "easing")
            and status == "active"
        ):
            if LEVELS[j["risk_level"]] < LEVELS[old["risk_level"]]:
                status = "escalating"
        e = dict(
            event_id=eid,
            event_date=r.get("published_date", r["published_at"][:10]),
            available_at=at,
            source_news_ids=list(dict.fromkeys([*old.get("source_news_ids", []), key])),
            published_at=r["published_at"],
            first_obtained_at=r.get("archive_retrieved_at") or r.get("verified_at", r["available_at"]),
            snapshot_obtained_at=r.get("verified_at", r["available_at"]),
            document_available_at=r["available_at"],
            source_url=r.get("url"),
            source_title=r["title"],
            version_hash=r.get("sha256") or digest(r["title"] + " " + r["text"]),
            publication_precision=r.get("publication_precision", "minute"),
            event_type=j["event_type"] if j else "candidate",
            tags=topic,
            summary=j["summary"] if j else r["title"],
            evidence=[j["evidence"] if j else r["title"]],
            market_regime=market["regime"],
            impact_channel=j["impact_channel"] if j else None,
            risk_level=j["risk_level"] if j else "low",
            confidence=j["confidence"] if j else 0.0,
            opened_at=old.get("opened_at", at),
            expected_duration_days=j["duration_days"]
            if j
            and type(j.get("duration_days")) is int
            and 1 <= j["duration_days"] <= 366
            and re.search(r"(?<!\d)" + str(j["duration_days"]) + r"\s*(?:个自然日|天)", j["evidence"])
            else old.get("expected_duration_days"),
            resolution_conditions=(
                [s[:200] for s in j["resolution_conditions"] if isinstance(s, str) and s.strip()][:3]
                if j and isinstance(j.get("resolution_conditions"), list)
                else []
            )
            or old.get("resolution_conditions")
            or ["同一事件有明确的解除或缓解证据"],
            next_review_at=(stamp(at) + timedelta(days=policy.get("followup_days", 5))).isoformat()
            if status in ("active", "escalating", "easing")
            else None,
            related_event_ids=[v["event_id"] for v in related if v["event_id"] != eid],
            status=status,
            reason="model_failure"
            if key in failed_ids
            else j["reason"]
            if j and j.get("reason")
            else "below_threshold_or_no_broad_risk"
            if status == "rejected"
            else "grounded",
            revision=old.get("revision", 0) + 1,
            recovery_reports=recovery_count,
            outcomes=old.get("outcomes", []),
        )
        # Rejected updates cannot silently erase an active event.
        if status == "rejected" and old and old["status"] != "rejected":
            e["event_id"] = digest(key)
            e["related_event_ids"].append(eid)
        changes.append(e)
        latest[e["event_id"]] = e
    active = [
        e
        for e in (latest.values() if memory else changes)
        if e["status"] in ("active", "escalating", "easing")
    ]
    level = min((e["risk_level"] for e in active), key=LEVELS.get, default="low")
    target = policy["levels"][level]
    if not visible or failure or ((not complete or failed_ids) and target > previous):
        target = previous
    if memory and target > previous and not any(e["status"] in ("resolved", "easing") for e in changes):
        target = previous
    if abs(target - previous) + 1e-10 < policy["minimum_change"]:
        target = previous
    return changes, dict(
        agent_exposure=target,
        effective_risk_level=exposure_level(
            target, policy["levels"], level if visible and not failure else None
        ),
        risk_level=level if visible and not failed_ids else None,
        reason="model_failure"
        if failure
        else "partial_evidence"
        if failed_ids
        else "no_visible_news"
        if not visible
        else "evidence_review",
        action="HOLD" if previous == target else "REBALANCE",
        case_ids=[x.get("event_id") or x["lesson_id"] for x in ctx],
        event_ids=[e["event_id"] for e in changes],
        active_event_ids=[e["event_id"] for e in active],
        review_due_ids=due,
        model="llm" if generate else "offline_lexical",
        failed_news_ids=sorted(failed_ids),
        classifier_status="no_input"
        if not visible
        else "failed"
        if failure
        else "partial"
        if failed_ids
        else "classified",
    )
