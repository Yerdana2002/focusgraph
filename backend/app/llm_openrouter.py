from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional

import httpx

from .config import get_settings

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "what", "which", "when", "where", "how", "why", "into",
    "over", "under", "about", "your", "their", "they", "them", "then", "than", "also",
    "can", "could", "should", "would", "will", "does", "did", "done", "use", "using",
    "used", "section", "page", "paper", "read", "reading", "code", "coding", "task",
    "notes", "note", "next", "step", "need", "want", "more", "some", "each", "only",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


async def _call_openrouter_json(
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: float = 35.0,
) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    if not settings.openrouter_api_key:
        return None
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://127.0.0.1:7420",
        "X-Title": "FocusGraph Local Assistant",
    }
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return _extract_json_block(content)
    except Exception:
        return None


def _parse_user_tasks_fallback(
    tasks_text: str,
    total_budget_minutes: int,
    feedback: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Parse user-provided tasks & user-devoted minutes without inventing AI time guesses."""
    combined = (tasks_text or "").strip()
    if not combined:
        combined = "Focused Deep Work Session"
    raw_items = [p.strip(" -*\t") for p in re.split(r"[\n,;]+", combined) if p.strip(" -*\t")]
    if feedback:
        fb_low = feedback.lower()
        drop_match = re.findall(r"(?:drop|remove|skip)\s+([a-zA-Z0-9_\s]+?)(?:$|,|;|\.)", fb_low)
        for d in drop_match:
            kw = d.strip()
            if kw:
                raw_items = [item for item in raw_items if kw not in item.lower()]
        add_match = re.findall(r"(?:add|include)\s+([^\.,;]+)", feedback, flags=re.I)
        for a in add_match:
            if a.strip():
                raw_items.append(a.strip())

    if not raw_items:
        raw_items = ["Focused Study & Implementation"]

    parsed_nodes: List[Dict[str, Any]] = []
    explicit_sum = 0
    unspecified_indices: List[int] = []

    for idx, item in enumerate(raw_items):
        # Detect explicit user-specified minutes like "(45m)", "45 min", "1.5h"
        mins: Optional[int] = None
        m_min = re.search(r"\(?(\d+)\s*(?:m|min|mins|minutes)\)?", item, flags=re.I)
        m_hr = re.search(r"\(?(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours)\)?", item, flags=re.I)
        if m_min:
            mins = int(m_min.group(1))
            title = (item[: m_min.start()] + item[m_min.end() :]).strip(" -()")
        elif m_hr:
            mins = int(round(float(m_hr.group(1)) * 60))
            title = (item[: m_hr.start()] + item[m_hr.end() :]).strip(" -()")
        else:
            title = item
            unspecified_indices.append(idx)

        low = title.lower()
        if any(w in low for w in ("slurm", "gpu", "train", "experiment", "ablation", "run")):
            ntype = "experiment"
        elif any(w in low for w in ("code", "implement", "colab", "ipynb", "pytorch", "monai", "numpy", "exercise", "debug")):
            ntype = "coding"
        elif any(w in low for w in ("lecture", "video", "watch", "talk", "youtube")):
            ntype = "lecture"
        elif any(w in low for w in ("synth", "summary", "write", "review")):
            ntype = "synthesis"
        else:
            ntype = "reading"

        url_match = re.search(r"https?://\S+", title)
        resource_url = url_match.group(0).rstrip(").,]") if url_match else None
        if resource_url:
            title = title.replace(resource_url, "").strip(" -()")

        if mins is not None:
            explicit_sum += mins
        parsed_nodes.append({
            "temp_id": f"draft_{idx + 1}",
            "title": title or f"Task {idx + 1}",
            "description": "",
            "node_type": ntype,
            "allocated_minutes": mins,
            "needs_user_allocation": mins is None,
            "resource_url": resource_url,
        })

    if unspecified_indices:
        remaining = max(15 * len(unspecified_indices), total_budget_minutes - explicit_sum)
        per_item = max(15, round(remaining / len(unspecified_indices) / 5) * 5)
        for idx in unspecified_indices:
            parsed_nodes[idx]["allocated_minutes"] = per_item

    return parsed_nodes


async def propose_morning_subgraph(
    daily_goals: str,
    time_budget_minutes: int,
    tasks_and_allocations: str,
    master_context: Dict[str, Any],
    feedback: Optional[str] = None,
    previous_draft: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate or revise today's proposed subgraph using user-devoted minutes (no AI time guesses)."""
    settings = get_settings()
    sys_prompt = (
        "You are FocusGraph's Morning Subgraph Planner. Build a focused directed task graph (DAG) "
        "grafted onto the user's Continuous Master Graph. NEVER estimate how long tasks will take; "
        "STRICTLY preserve the user's chosen allocated_minutes (devoted time). If the user did not "
        "specify minutes for a node, split their stated daily time_budget_minutes cleanly and set "
        "needs_user_allocation=true so the UI asks them how much time they want to devote. "
        "Return strict JSON with keys: summary, nodes (list of {temp_id, title, description, node_type, "
        "allocated_minutes, needs_user_allocation, resource_url, attach_to_existing_node_id}), "
        "edges (list of {source_temp_id, target_temp_id, edge_type}), block_plan_note."
    )
    user_payload = {
        "daily_goals": daily_goals,
        "time_budget_minutes": time_budget_minutes,
        "tasks_and_allocations": tasks_and_allocations,
        "existing_master_frontier": master_context.get("frontier_nodes", [])[:12],
        "open_questions": master_context.get("open_questions", [])[:6],
        "do_it_later_top": master_context.get("do_it_later", [])[:6],
        "previous_draft": previous_draft,
        "user_feedback": feedback,
    }
    ai = await _call_openrouter_json(
        model=settings.planner_model,
        system_prompt=sys_prompt,
        user_prompt=json.dumps(user_payload, indent=2),
    )
    if ai and isinstance(ai.get("nodes"), list) and len(ai["nodes"]) > 0:
        # Ensure every node has valid fields & no AI-estimated duration naming
        cleaned_nodes = []
        for idx, n in enumerate(ai["nodes"]):
            cleaned_nodes.append({
                "temp_id": str(n.get("temp_id") or f"draft_{idx + 1}"),
                "title": str(n.get("title") or f"Task {idx + 1}"),
                "description": str(n.get("description") or ""),
                "node_type": n.get("node_type") if n.get("node_type") in ("milestone", "reading", "lecture", "coding", "experiment", "synthesis") else "reading",
                "allocated_minutes": max(5, int(n.get("allocated_minutes") or 30)),
                "needs_user_allocation": bool(n.get("needs_user_allocation", False)),
                "resource_url": n.get("resource_url"),
                "attach_to_existing_node_id": n.get("attach_to_existing_node_id"),
            })
        return {
            "summary": str(ai.get("summary") or f"Daily branch for: {daily_goals}"),
            "nodes": cleaned_nodes,
            "edges": ai.get("edges") if isinstance(ai.get("edges"), list) else [],
            "block_plan_note": str(ai.get("block_plan_note") or f"Planned for {time_budget_minutes}m across {max(1, math.ceil(time_budget_minutes / 90))} x 90m focus block(s)."),
            "source": "openrouter",
        }

    # Deterministic offline fallback — preserve prior draft refinements on multi-turn comments
    seed_tasks = tasks_and_allocations
    if feedback and previous_draft and isinstance(previous_draft.get("nodes"), list) and previous_draft["nodes"]:
        seed_tasks = ", ".join(
            f"{n.get('title', 'Task')} ({int(n.get('allocated_minutes') or 30)}m)"
            for n in previous_draft["nodes"]
        )
    nodes = _parse_user_tasks_fallback(seed_tasks, time_budget_minutes, feedback)
    frontier = master_context.get("frontier_nodes", [])
    anchor_id = frontier[-1]["id"] if frontier else None
    if nodes and anchor_id:
        nodes[0]["attach_to_existing_node_id"] = anchor_id

    edges: List[Dict[str, str]] = []
    for i in range(len(nodes) - 1):
        etype = "depends_on" if nodes[i]["node_type"] in ("reading", "lecture") and nodes[i + 1]["node_type"] in ("coding", "experiment") else "precedes"
        edges.append({
            "source_temp_id": nodes[i]["temp_id"],
            "target_temp_id": nodes[i + 1]["temp_id"],
            "edge_type": etype,
        })

    n_blocks = max(1, math.ceil(time_budget_minutes / 90))
    return {
        "summary": f"Proposed {len(nodes)}-node branch for '{daily_goals}' (user budget: {time_budget_minutes}m).",
        "nodes": nodes,
        "edges": edges,
        "block_plan_note": f"Structured into {n_blocks} x 90m focus block(s) with 10m reflection windows. Adjust any node's devoted minutes before approving.",
        "source": "local_fallback",
    }


async def contextualize_capture(
    capture: Dict[str, Any],
    master_context: Dict[str, Any],
    open_questions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Silently enrich a buffered capture in the background without predicting completion times."""
    settings = get_settings()
    sys_prompt = (
        "You are FocusGraph's background capture contextualizer. Given a note/question/citation "
        "captured mid-focus-block with its temporal chain-of-events provenance, summarize how it "
        "connects to the user's active branch, master goal, and open questions. Do NOT guess how "
        "long it takes to read or complete. Return strict JSON with keys: "
        "context_summary (string, 1-2 crisp sentences), relevance_score (float 0.0-1.0), "
        "recommended_action ('today_subnode' | 'future_branch' | 'do_it_later' | 'note_only'), "
        "recommended_parent_id (nullable node id from context)."
    )
    user_payload = {
        "capture": {
            "kind": capture.get("capture_kind"),
            "raw_text": capture.get("raw_text"),
            "selected_quote": capture.get("selected_quote"),
            "source_url": capture.get("source_url"),
            "source_title": capture.get("source_title"),
            "user_importance": capture.get("user_importance"),
            "active_node_id": capture.get("active_node_id"),
            "traversed_chain": capture.get("traversed_chain", []),
        },
        "active_and_next_nodes": master_context.get("active_and_next_nodes", {}),
        "open_questions": open_questions[:6],
    }
    ai = await _call_openrouter_json(
        model=settings.fast_model,
        system_prompt=sys_prompt,
        user_prompt=json.dumps(user_payload, indent=2),
        timeout_sec=25.0,
    )
    if ai:
        action = ai.get("recommended_action")
        if action not in ("today_subnode", "future_branch", "do_it_later", "note_only"):
            action = "do_it_later"
        return {
            "context_summary": str(ai.get("context_summary") or ""),
            "relevance_score": max(0.0, min(1.0, float(ai.get("relevance_score") or 0.5))),
            "recommended_action": action,
            "recommended_parent_id": ai.get("recommended_parent_id") or capture.get("active_node_id"),
        }

    # Local deterministic fallback
    imp = int(capture.get("user_importance") or 3)
    kind = capture.get("capture_kind", "aha")
    active = (master_context.get("active_and_next_nodes") or {}).get("active_node")
    next_nodes = (master_context.get("active_and_next_nodes") or {}).get("next_nodes") or []

    cap_tokens = set(_tokenize((capture.get("raw_text") or "") + " " + (capture.get("selected_quote") or "")))
    ctx_tokens = set()
    if active:
        ctx_tokens.update(_tokenize(active.get("title", "") + " " + active.get("description", "")))
    for nn in next_nodes:
        ctx_tokens.update(_tokenize(nn.get("title", "") + " " + nn.get("description", "")))

    overlap = len(cap_tokens & ctx_tokens)
    rel = min(1.0, round(0.25 + 0.12 * imp + 0.08 * min(overlap, 4), 2))

    if kind == "citation":
        action = "today_subnode" if imp >= 5 and overlap >= 1 else ("future_branch" if imp >= 4 else "do_it_later")
    elif kind == "question":
        action = "today_subnode" if imp >= 4 else "do_it_later"
    elif kind == "aha":
        action = "today_subnode" if imp >= 5 else ("note_only" if imp <= 2 else "future_branch")
    else:
        action = "today_subnode" if imp >= 4 and overlap >= 1 else "do_it_later"

    active_title = active["title"] if active else "your Master Graph"
    summary = (
        f"Captured during '{active_title}' (importance {imp}/5). "
        + (f"Shares {overlap} key concept(s) with your active/next branch." if overlap else "Queued cleanly for review during your 10m reflection window.")
    )
    return {
        "context_summary": summary,
        "relevance_score": rel,
        "recommended_action": action,
        "recommended_parent_id": active["id"] if active else None,
    }


async def rank_sections_for_user(
    resource_title: str,
    resource_url: Optional[str],
    sections: List[Dict[str, Any]],
    open_questions: List[Dict[str, Any]],
    active_and_next: Dict[str, Any],
    recent_notes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Identify Must-Read sections (answering past questions or next tree steps) vs Safe-to-Skip."""
    if not sections:
        return {
            "resource_title": resource_title,
            "resource_url": resource_url,
            "must_read_sections": [],
            "safe_to_skip": [],
            "source": "empty",
        }

    settings = get_settings()
    compact_sections = [
        {
            "index": i,
            "heading": s.get("heading", f"Section {i + 1}"),
            "location": s.get("location", ""),
            "url": s.get("url", resource_url or ""),
            "preview": (s.get("text") or "")[:900],
        }
        for i, s in enumerate(sections[:45])
    ]

    sys_prompt = (
        "You are FocusGraph's Targeted Section Skimmer for PDFs and technical documentation "
        "(PyTorch, NumPy, MONAI, tutorials, arXiv papers). Your job is to save the user's focus by "
        "identifying ONLY the specific sections/paragraphs that (a) answer the user's past open "
        "questions or notes, or (b) are directly required for their active or next step in their daily "
        "task tree, and explicitly listing irrelevant sections as safe_to_skip. NEVER guess reading times. "
        "Return strict JSON: {must_read_sections: [{heading, location, url, relevance_tag "
        "('answers_past_question'|'needed_for_next_node'|'core_to_active_task'), matched_item, why_read, excerpt}], "
        "safe_to_skip: [{heading, location, why_skip}]}."
    )
    user_payload = {
        "resource_title": resource_title,
        "resource_url": resource_url,
        "open_questions": [
            {"id": q["id"], "importance": q["user_importance"], "text": q["raw_text"]}
            for q in open_questions[:10]
        ],
        "active_node": active_and_next.get("active_node"),
        "next_nodes": active_and_next.get("next_nodes", [])[:5],
        "active_goal": active_and_next.get("active_goal"),
        "recent_notes": [
            {"kind": n["capture_kind"], "text": n["raw_text"][:220]}
            for n in recent_notes[:6]
        ],
        "sections": compact_sections,
    }
    ai = await _call_openrouter_json(
        model=settings.fast_model,
        system_prompt=sys_prompt,
        user_prompt=json.dumps(user_payload, indent=2),
        timeout_sec=35.0,
    )
    if ai and isinstance(ai.get("must_read_sections"), list):
        return {
            "resource_title": resource_title,
            "resource_url": resource_url,
            "must_read_sections": ai.get("must_read_sections", []),
            "safe_to_skip": ai.get("safe_to_skip", []),
            "source": "openrouter",
        }

    # High-precision deterministic local TF-IDF / token-overlap fallback
    query_targets: List[Dict[str, Any]] = []
    for q in open_questions:
        toks = set(_tokenize(q.get("raw_text", "") + " " + (q.get("selected_quote") or "")))
        if toks:
            query_targets.append({
                "tag": "answers_past_question",
                "label": f"Question (Imp {q.get('user_importance', 3)}/5): {q.get('raw_text', '')[:110]}",
                "tokens": toks,
                "weight": 1.6 + 0.2 * int(q.get("user_importance") or 3),
            })

    active_node = active_and_next.get("active_node")
    if active_node:
        toks = set(_tokenize(active_node.get("title", "") + " " + active_node.get("description", "")))
        if toks:
            query_targets.append({
                "tag": "core_to_active_task",
                "label": f"Active Node: {active_node.get('title', '')}",
                "tokens": toks,
                "weight": 1.5,
            })

    for nn in active_and_next.get("next_nodes", []):
        toks = set(_tokenize(nn.get("title", "") + " " + nn.get("description", "")))
        if toks:
            query_targets.append({
                "tag": "needed_for_next_node",
                "label": f"Next Tree Step: {nn.get('title', '')}",
                "tokens": toks,
                "weight": 1.45,
            })

    for rn in recent_notes[:6]:
        if rn.get("capture_kind") != "question":
            toks = set(_tokenize(rn.get("raw_text", "")))
            if toks:
                query_targets.append({
                    "tag": "answers_past_question",
                    "label": f"Past {rn.get('capture_kind', 'note').title()}: {rn.get('raw_text', '')[:100]}",
                    "tokens": toks,
                    "weight": 1.0,
                })

    active_goal = active_and_next.get("active_goal")
    if active_goal:
        toks = set(_tokenize(active_goal.get("title", "") + " " + active_goal.get("description", "")))
        if toks:
            query_targets.append({
                "tag": "core_to_active_task",
                "label": f"Master Goal: {active_goal.get('title', '')}",
                "tokens": toks,
                "weight": 0.9,
            })

    # Compute document frequency across sections for IDF weighting
    sec_tokens_list = [
        Counter(_tokenize(s.get("heading", "") + " " + s.get("heading", "") + " " + s.get("text", "")))
        for s in sections
    ]
    n_secs = max(1, len(sections))
    df: Counter[str] = Counter()
    for cnt in sec_tokens_list:
        for tok in cnt:
            df[tok] += 1

    scored = []
    boilerplate_headings = ("introduction", "related work", "acknowledg", "references", "changelog", "install", "license", "about")

    for s, cnt in zip(sections, sec_tokens_list):
        heading = s.get("heading", "")
        h_low = heading.lower()
        best_score = 0.0
        best_target = None
        matched_words: List[str] = []

        for tgt in query_targets:
            overlap = [t for t in tgt["tokens"] if t in cnt]
            if not overlap:
                continue
            idf_sum = sum(math.log(1.0 + n_secs / (1.0 + df[t])) * (1.8 if t in h_low else 1.0) for t in overlap)
            score = idf_sum * tgt["weight"]
            if score > best_score:
                best_score = score
                best_target = tgt
                matched_words = overlap

        if any(b in h_low for b in boilerplate_headings):
            heading_hit = any(t in h_low for t in matched_words)
            if not heading_hit and len(matched_words) < 2:
                best_score *= 0.2
            elif best_score < 3.0 and not heading_hit:
                best_score *= 0.45

        scored.append((best_score, s, best_target, matched_words))

    scored.sort(key=lambda x: x[0], reverse=True)
    must_read: List[Dict[str, Any]] = []
    safe_to_skip: List[Dict[str, Any]] = []

    for score, s, best_target, matched_words in scored:
        if score >= 0.85 and best_target is not None and len(must_read) < 5:
            excerpt = (s.get("text") or "").strip().replace("\n", " ")[:240]
            must_read.append({
                "heading": s.get("heading", "Untitled Section"),
                "location": s.get("location", ""),
                "url": s.get("url") or resource_url or "",
                "relevance_tag": best_target["tag"],
                "matched_item": best_target["label"],
                "why_read": f"Matches key terms ({', '.join(matched_words[:5])}) directly tied to {best_target['label']}.",
                "excerpt": excerpt,
            })
        else:
            reason = (
                "Background/reference section not directly tied to your open questions or upcoming tree steps."
                if any(b in s.get("heading", "").lower() for b in boilerplate_headings)
                else "Low overlap with your open questions and active/next nodes — safe to skim or skip for now."
            )
            safe_to_skip.append({
                "heading": s.get("heading", "Untitled Section"),
                "location": s.get("location", ""),
                "why_skip": reason,
            })

    # If nothing matched (e.g. brand-new empty graph), surface top 2 substantive sections
    if not must_read and scored:
        for _, s, _, _ in scored[:2]:
            must_read.append({
                "heading": s.get("heading", "Section"),
                "location": s.get("location", ""),
                "url": s.get("url") or resource_url or "",
                "relevance_tag": "core_to_active_task",
                "matched_item": "General Overview (add open questions or daily nodes for sharper targeting)",
                "why_read": "Primary content section of this resource.",
                "excerpt": (s.get("text") or "").strip().replace("\n", " ")[:240],
            })

    return {
        "resource_title": resource_title,
        "resource_url": resource_url,
        "must_read_sections": must_read,
        "safe_to_skip": safe_to_skip[:12],
        "source": "local_skimmer",
    }
