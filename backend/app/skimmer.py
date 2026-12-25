from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import pymupdf as fitz  # PyMuPDF
import httpx
from bs4 import BeautifulSoup

from .db import ensure_dirs
from .graph_service import get_active_and_next_nodes, new_id, now_utc_iso
from .llm_openrouter import rank_sections_for_user
from .markdown_mirror import write_resource_markdown


ARXIV_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv:)(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
REF_NUM_RE = re.compile(r"\b(?:ref(?:erence)?\.?\s*)?\[?(\d{1,3})\]?", re.I)


def extract_arxiv_id(text_or_url: Optional[str]) -> Optional[str]:
    if not text_or_url:
        return None
    m = ARXIV_RE.search(text_or_url)
    return m.group(1) if m else None


def extract_pdf_sections(pdf_path: Path) -> Dict[str, Any]:
    """Extract structured sections (heading, page location, paragraphs) and references from a PDF."""
    doc = fitz.open(str(pdf_path))
    try:
        meta_title = (doc.metadata or {}).get("title") or ""
        toc = doc.get_toc(simple=True) or []
        pages_text: List[str] = [doc[i].get_text("text") for i in range(len(doc))]
        full_text = "\n".join(pages_text)

        title = meta_title.strip()
        if not title and pages_text:
            first_lines = [ln.strip() for ln in pages_text[0].splitlines() if len(ln.strip()) > 6]
            title = first_lines[0][:140] if first_lines else pdf_path.stem

        sections: List[Dict[str, Any]] = []
        if toc:
            for idx, item in enumerate(toc):
                level, heading, start_page = item[0], item[1].strip(), max(1, int(item[2]))
                end_page = len(doc)
                if idx + 1 < len(toc):
                    end_page = max(start_page, int(toc[idx + 1][2]))
                chunk = "\n".join(pages_text[start_page - 1 : min(len(doc), end_page)])
                sections.append({
                    "id": f"sec_{idx + 1}",
                    "heading": heading,
                    "level": level,
                    "location": f"Page {start_page}",
                    "page": start_page,
                    "text": chunk[:4000].strip(),
                })
        else:
            # Heuristic section heading detector across pages
            heading_pattern = re.compile(
                r"^(?:(\d+(?:\.\d+)*)\s+([A-Z][A-Za-z0-9\s\-:,/&()]{2,80})|"
                r"(Abstract|Introduction|Related Work|Method|Methodology|Architecture|Experiments|Results|Discussion|Conclusion|References|Appendix[A-Za-z0-9\s:]*))$",
                re.M,
            )
            cur_heading = "Overview"
            cur_page = 1
            cur_lines: List[str] = []

            def flush() -> None:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append({
                        "id": f"sec_{len(sections) + 1}",
                        "heading": cur_heading,
                        "level": 2,
                        "location": f"Page {cur_page}",
                        "page": cur_page,
                        "text": body[:4000],
                    })

            for p_idx, p_text in enumerate(pages_text, start=1):
                for raw_line in p_text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if heading_pattern.match(line) and len(line) <= 95:
                        flush()
                        cur_heading = line
                        cur_page = p_idx
                        cur_lines = []
                    else:
                        cur_lines.append(line)
            flush()

        # Extract bibliography entries for [14]-style citation lookup
        references: Dict[str, str] = {}
        ref_idx = full_text.lower().rfind("references")
        if ref_idx != -1:
            ref_block = full_text[ref_idx:]
            for m in re.finditer(r"\[(\d{1,3})\]\s*([^\[]+)", ref_block):
                references[m.group(1)] = " ".join(m.group(2).split())[:350]

        summary = " ".join(pages_text[0].split())[:420] if pages_text else ""
        return {
            "title": title,
            "summary": summary,
            "page_count": len(doc),
            "sections": sections,
            "references": references,
        }
    finally:
        doc.close()


def extract_html_sections(html: str, base_url: str = "") -> Dict[str, Any]:
    """Extract clean headings, #anchors, code signatures, and paragraphs from web docs (PyTorch, NumPy, MONAI, tutorials)."""
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()

    title_tag = soup.find("title")
    h1_tag = soup.find("h1")
    title = (h1_tag.get_text(" ", strip=True) if h1_tag else (title_tag.get_text(" ", strip=True) if title_tag else base_url or "Web Resource")).replace("¶", "").strip()

    root = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.find("div", class_=re.compile(r"(document|bd-article|rst-content|markdown|content)", re.I))
        or soup.body
        or soup
    )

    sections: List[Dict[str, Any]] = []
    cur_heading = title or "Overview"
    cur_anchor = ""
    cur_level = 1
    cur_chunks: List[str] = []

    def flush() -> None:
        text = "\n".join(c for c in cur_chunks if c).strip()
        if not text:
            return
        loc = f"#{cur_anchor}" if cur_anchor else "Top"
        sec_url = f"{base_url.split('#')[0]}#{cur_anchor}" if (base_url and cur_anchor) else base_url
        sections.append({
            "id": f"sec_{len(sections) + 1}",
            "heading": cur_heading,
            "level": cur_level,
            "location": loc,
            "url": sec_url,
            "text": text[:3500],
        })

    for elem in root.find_all(["h1", "h2", "h3", "h4", "dt", "p", "li", "pre"]):
        if elem.name in ("h1", "h2", "h3", "h4") or (elem.name == "dt" and "sig" in (elem.get("class") or [])):
            flush()
            anchor = elem.get("id") or ""
            if not anchor:
                parent_sec = elem.find_parent(["section", "div"])
                if parent_sec and parent_sec.get("id"):
                    anchor = parent_sec.get("id")
            if not anchor:
                a_link = elem.find("a", class_=re.compile(r"headerlink|anchor", re.I))
                if a_link and a_link.get("href", "").startswith("#"):
                    anchor = a_link["href"].lstrip("#")
            heading_txt = elem.get_text(" ", strip=True).replace("¶", "").replace("#", "").strip()
            cur_heading = heading_txt[:140] or "Section"
            cur_anchor = anchor
            cur_level = 3 if elem.name == "dt" else int(elem.name[1])
            cur_chunks = []
        else:
            txt = elem.get_text(" ", strip=True)
            if txt and len(txt) > 12:
                cur_chunks.append(txt)

    flush()

    site = urlparse(base_url).netloc if base_url else "web"
    summary = sections[0]["text"][:360] if sections else ""
    return {
        "title": title,
        "source_site": site,
        "summary": summary,
        "sections": sections,
    }


def normalize_dom_sections(dom_sections: List[Dict[str, Any]], base_url: str = "") -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    clean_base = (base_url or "").split("#")[0]
    for idx, s in enumerate(dom_sections or []):
        heading = str(s.get("heading") or f"Section {idx + 1}").replace("¶", "").strip()
        anchor = str(s.get("anchor") or s.get("location") or "").lstrip("#").strip()
        loc = f"#{anchor}" if anchor else str(s.get("location") or f"Section {idx + 1}")
        sec_url = s.get("url") or (f"{clean_base}#{anchor}" if (clean_base and anchor) else clean_base)
        text = str(s.get("text") or "").strip()
        if heading or text:
            normalized.append({
                "id": f"sec_{idx + 1}",
                "heading": heading[:140],
                "level": int(s.get("level") or 2),
                "location": loc,
                "url": sec_url,
                "text": text[:3500],
            })
    return normalized


async def fetch_arxiv_or_web(url: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch a PDF (including arXiv /abs -> /pdf) or HTML doc page cleanly."""
    base = ensure_dirs(data_dir)
    arxiv_id = extract_arxiv_id(url)
    target_url = url
    is_pdf = url.lower().split("?")[0].endswith(".pdf") or (arxiv_id is not None)
    if arxiv_id:
        target_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    headers = {"User-Agent": "FocusGraph/0.1 (local personal research assistant)"}
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
        resp = await client.get(target_url)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()
        if is_pdf or "application/pdf" in ctype or resp.content[:4] == b"%PDF":
            fname = f"{arxiv_id or new_id('pdf')}.pdf"
            local_pdf = base / "data" / "pdfs" / fname
            local_pdf.write_bytes(resp.content)
            parsed = extract_pdf_sections(local_pdf)
            return {
                "resource_kind": "arxiv" if arxiv_id else "pdf",
                "arxiv_id": arxiv_id,
                "url": url,
                "local_path": str(local_pdf),
                "source_site": "arxiv.org" if arxiv_id else urlparse(url).netloc,
                **parsed,
            }
        parsed = extract_html_sections(resp.text, base_url=str(resp.url))
        return {
            "resource_kind": "web_doc",
            "arxiv_id": None,
            "url": str(resp.url),
            "local_path": None,
            **parsed,
        }


async def resolve_citation_metadata(raw_text: str, source_url: Optional[str] = None, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Resolve an arXiv URL, title, or 'ref [14]' against a local/cached PDF or OpenAlex."""
    arxiv_id = extract_arxiv_id(raw_text) or extract_arxiv_id(source_url)
    query = raw_text.strip()
    resolved_from_ref: Optional[str] = None
    ref_num: Optional[str] = None

    # Check if user typed "ref [14]" while viewing a cached arXiv PDF or local PDF path
    ref_match = re.search(r"(?:ref(?:erence)?\.?\s*\[?(\d{1,3})\]?|\[(\d{1,3})\])", raw_text, flags=re.I)
    if ref_match and source_url:
        ref_num = ref_match.group(1) or ref_match.group(2)
        candidate_pdf: Optional[Path] = None
        host_arxiv = extract_arxiv_id(source_url)
        if host_arxiv:
            cached = ensure_dirs(data_dir) / "data" / "pdfs" / f"{host_arxiv}.pdf"
            if cached.exists():
                candidate_pdf = cached
        if candidate_pdf is None:
            raw_src = source_url[7:] if source_url.startswith("file://") else source_url
            p = Path(raw_src).expanduser()
            if p.exists() and p.is_file() and p.suffix.lower() == ".pdf":
                candidate_pdf = p
        if candidate_pdf is not None:
            parsed = extract_pdf_sections(candidate_pdf)
            if ref_num in parsed.get("references", {}):
                resolved_from_ref = parsed["references"][ref_num]
                query = resolved_from_ref
                arxiv_id = extract_arxiv_id(query)

    if arxiv_id and (not ref_match or resolved_from_ref is not None):
        try:
            return await fetch_arxiv_or_web(f"https://arxiv.org/abs/{arxiv_id}", data_dir=data_dir)
        except Exception:
            return {
                "resource_kind": "arxiv",
                "arxiv_id": arxiv_id,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "title": resolved_from_ref[:140] if resolved_from_ref else f"arXiv:{arxiv_id}",
                "source_site": "arxiv.org",
                "summary": resolved_from_ref or raw_text,
                "sections": [],
            }

    # Try OpenAlex search for cited paper title/reference string
    clean_q = re.sub(r"^(?:add|read|save)\s+", "", query, flags=re.I).strip()
    if len(clean_q) >= 6:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(
                    "https://api.openalex.org/works",
                    params={"search": clean_q[:180], "per-page": 1},
                )
                if r.status_code == 200:
                    results = r.json().get("results") or []
                    if results:
                        work = results[0]
                        title = work.get("display_name") or clean_q
                        oa_url = (work.get("open_access") or {}).get("oa_url") or work.get("doi") or ""
                        pub_year = work.get("publication_year")
                        authors = [a["author"]["display_name"] for a in (work.get("authorships") or [])[:4] if a.get("author")]
                        return {
                            "resource_kind": "pdf" if oa_url.endswith(".pdf") else "web_doc",
                            "arxiv_id": extract_arxiv_id(oa_url),
                            "url": oa_url,
                            "title": title,
                            "source_site": "openalex",
                            "summary": f"{', '.join(authors)} ({pub_year or 'n.d.'}) — resolved from citation capture.",
                            "sections": [],
                        }
        except Exception:
            pass

    if resolved_from_ref:
        return {
            "resource_kind": "pdf",
            "arxiv_id": arxiv_id,
            "url": source_url,
            "title": resolved_from_ref[:140],
            "source_site": "pdf_references",
            "summary": f"Resolved reference [{ref_num}]: {resolved_from_ref}",
            "sections": [],
        }
    return None


async def analyze_resource(
    conn: sqlite3.Connection,
    *,
    url: Optional[str] = None,
    local_pdf_path: Optional[str] = None,
    raw_html: Optional[str] = None,
    title: Optional[str] = None,
    dom_sections: Optional[List[Dict[str, Any]]] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract sections from a PDF or technical webpage/doc and generate a Must-Read vs Safe-to-Skip guide."""
    parsed: Dict[str, Any]
    if dom_sections:
        sections = normalize_dom_sections(dom_sections, base_url=url or "")
        parsed = {
            "resource_kind": "web_doc",
            "arxiv_id": extract_arxiv_id(url),
            "url": url,
            "local_path": None,
            "title": title or (sections[0]["heading"] if sections else (url or "Active Browser Page")),
            "source_site": urlparse(url).netloc if url else "browser",
            "summary": sections[0]["text"][:360] if sections else "",
            "sections": sections,
        }
    elif local_pdf_path:
        p = Path(local_pdf_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"PDF not found: {p}")
        ext = extract_pdf_sections(p)
        parsed = {
            "resource_kind": "pdf",
            "arxiv_id": extract_arxiv_id(p.name),
            "url": url,
            "local_path": str(p),
            "title": title or ext["title"],
            "source_site": "local_pdf",
            "summary": ext["summary"],
            "sections": ext["sections"],
        }
    elif raw_html:
        ext = extract_html_sections(raw_html, base_url=url or "")
        parsed = {
            "resource_kind": "web_doc",
            "arxiv_id": extract_arxiv_id(url),
            "url": url,
            "local_path": None,
            "title": title or ext["title"],
            "source_site": ext["source_site"],
            "summary": ext["summary"],
            "sections": ext["sections"],
        }
    elif url:
        parsed = await fetch_arxiv_or_web(url, data_dir=data_dir)
        if title:
            parsed["title"] = title
    else:
        raise ValueError("Provide url, local_pdf_path, raw_html, or dom_sections.")

    open_questions = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM captures WHERE capture_kind = 'question' AND question_resolved = 0 "
            "ORDER BY user_importance DESC, captured_at DESC LIMIT 12"
        ).fetchall()
    ]
    recent_notes = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM captures ORDER BY user_importance DESC, captured_at DESC LIMIT 12"
        ).fetchall()
    ]
    active_and_next = get_active_and_next_nodes(conn)

    guide = await rank_sections_for_user(
        resource_title=parsed["title"],
        resource_url=parsed.get("url") or parsed.get("local_path"),
        sections=parsed.get("sections", []),
        open_questions=open_questions,
        active_and_next=active_and_next,
        recent_notes=recent_notes,
    )

    now = now_utc_iso()
    res_id = new_id("res")
    # Reuse existing resource record if same URL or local_path already indexed
    existing = None
    if parsed.get("url"):
        existing = conn.execute("SELECT id FROM resources WHERE url = ?", (parsed["url"],)).fetchone()
    elif parsed.get("local_path"):
        existing = conn.execute("SELECT id FROM resources WHERE local_path = ?", (parsed["local_path"],)).fetchone()

    if existing:
        res_id = existing["id"]
        conn.execute(
            """UPDATE resources
               SET title = ?, source_site = ?, summary = ?, sections_json = ?, reading_guide_json = ?, updated_at = ?
               WHERE id = ?""",
            (
                parsed["title"],
                parsed.get("source_site", ""),
                parsed.get("summary", ""),
                json.dumps(parsed.get("sections", [])),
                json.dumps(guide),
                now,
                res_id,
            ),
        )
    else:
        conn.execute(
            """INSERT INTO resources
               (id, resource_kind, url, arxiv_id, local_path, title, source_site, summary, sections_json, reading_guide_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                res_id,
                parsed["resource_kind"],
                parsed.get("url"),
                parsed.get("arxiv_id"),
                parsed.get("local_path"),
                parsed["title"],
                parsed.get("source_site", ""),
                parsed.get("summary", ""),
                json.dumps(parsed.get("sections", [])),
                json.dumps(guide),
                now,
                now,
            ),
        )

    md_path = write_resource_markdown(conn, res_id, data_dir=data_dir)
    return {
        "resource_id": res_id,
        "resource_kind": parsed["resource_kind"],
        "title": parsed["title"],
        "url": parsed.get("url"),
        "local_path": parsed.get("local_path"),
        "section_count": len(parsed.get("sections", [])),
        "reading_guide": guide,
        "markdown_path": str(md_path) if md_path else None,
    }
