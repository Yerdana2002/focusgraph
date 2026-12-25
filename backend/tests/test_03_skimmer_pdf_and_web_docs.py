from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from backend.app.db import get_conn, init_db
from backend.app.skimmer import analyze_resource
from backend.app.state_machine import (
    create_capture,
    create_edge,
    create_goal,
    create_node,
    enrich_capture,
    resolve_question,
)


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "focusgraph_skimmer"
    monkeypatch.setenv("FOCUSGRAPH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    init_db(data_dir)
    return data_dir


def _build_pdf_with_toc(path: Path) -> Path:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 70),
        "1 Introduction\nMedical image segmentation has historically relied on U-Net convolutional encoders.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 70),
        "2 Multi-Head Self-Attention Math\n"
        "Scaled dot-product attention computes softmax(Q K^T / sqrt(d_k)) V across multiple heads.",
    )
    p3 = doc.new_page()
    p3.insert_text(
        (50, 70),
        "3 3D Patch Embedding in MONAI\n"
        "For volumetric CT scans, MONAI ViT partitions 3D volumes using spatial_dims=3 and patch_size=(16, 16, 16).\n"
        "Ensure img_size is strictly divisible by patch_size along every spatial dimension.",
    )
    doc.set_toc([
        [1, "1 Introduction", 1],
        [1, "2 Multi-Head Self-Attention Math", 2],
        [1, "3 3D Patch Embedding in MONAI", 3],
    ])
    doc.save(str(path))
    doc.close()
    return path


def _build_pdf_without_toc_and_refs(path: Path) -> Path:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 70),
        "1 Introduction\nStandard transformers operate on 1D token sequences in natural language processing.\n\n"
        "2 Related Work\nHybrid CNN-attention architectures were explored extensively on ImageNet-1k.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 70),
        "3 Positional Embedding 2D Interpolation\n"
        "When fine-tuning at higher image resolution, we keep the patch size identical and perform 2D bicubic\n"
        "interpolation of pre-trained positional embeddings while preserving the CLS token embedding unchanged.\n\n"
        "References\n"
        "[13] Vaswani et al., Attention Is All You Need, NeurIPS 2017.\n"
        "[14] Liu et al., Swin Transformer: Hierarchical Vision Transformer using Shifted Windows, ICCV 2021.",
    )
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.asyncio
async def test_pdf_toc_and_nontoc_skimmer_plus_offline_ref14_resolution(isolated_data_dir: Path, tmp_path: Path) -> None:
    pdf_toc = _build_pdf_with_toc(tmp_path / "monai_3d_vit.pdf")
    pdf_plain = _build_pdf_without_toc_and_refs(tmp_path / "vit_interp.pdf")

    with get_conn(isolated_data_dir) as conn:
        g = create_goal(conn, "Master 3D Vision Transformers in MONAI")
        n_active = create_node(
            conn,
            title="Read ViT Positional Embeddings",
            allocated_minutes=30,
            node_type="reading",
            status="active",
            goal_id=g["id"],
            data_dir=isolated_data_dir,
        )
        n_next = create_node(
            conn,
            title="Implement MONAI 3D Patch Embedding with spatial_dims=3",
            allocated_minutes=45,
            node_type="coding",
            status="today",
            goal_id=g["id"],
            parent_node_id=n_active["id"],
            edge_type="depends_on",
            data_dir=isolated_data_dir,
        )
        create_edge(conn, n_active["id"], n_next["id"], "precedes")

        q_interp = create_capture(
            conn,
            raw_text="How does 2D bicubic positional embedding interpolation keep the CLS token unchanged?",
            user_importance=5,
            capture_kind="question",
            data_dir=isolated_data_dir,
        )

        # 1. PDF WITH TOC -> must recommend Page 3 ("3 3D Patch Embedding in MONAI") for next coding node
        res_toc = await analyze_resource(conn, local_pdf_path=str(pdf_toc), data_dir=isolated_data_dir)
        assert res_toc["section_count"] == 3
        must_toc = res_toc["reading_guide"]["must_read_sections"]
        assert any("3D Patch Embedding in MONAI" in s["heading"] and s["location"] == "Page 3" for s in must_toc)
        assert any(s["relevance_tag"] == "needed_for_next_node" for s in must_toc)
        assert Path(res_toc["markdown_path"]).exists()

        # 2. PDF WITHOUT TOC -> must recommend Section 3 for open question & skip Related Work/Introduction
        res_plain = await analyze_resource(conn, local_pdf_path=str(pdf_plain), data_dir=isolated_data_dir)
        must_plain = [s["heading"] for s in res_plain["reading_guide"]["must_read_sections"]]
        skip_plain = [s["heading"] for s in res_plain["reading_guide"]["safe_to_skip"]]
        assert any("Positional Embedding 2D Interpolation" in h for h in must_plain)
        assert any("Related Work" in h or "Introduction" in h for h in skip_plain)

        # 3. Offline citation resolution for "add ref [14]" pointing at local PDF
        cap_cit = create_capture(
            conn,
            raw_text="add ref [14]",
            user_importance=4,
            capture_kind="citation",
            source_url=str(pdf_plain),
            data_dir=isolated_data_dir,
        )
        enriched = await enrich_capture(conn, cap_cit["id"], data_dir=isolated_data_dir)
        assert enriched is not None
        assert enriched["enrichment_status"] == "enriched"
        assert enriched["resource_id"] is not None
        assert "Swin Transformer" in (enriched["llm_context_summary"] or "")
        res_row = conn.execute("SELECT title, summary FROM resources WHERE id = ?", (enriched["resource_id"],)).fetchone()
        assert "Swin Transformer" in res_row["title"]

        # 4. Resolving an open question marks question_resolved = 1
        resolved_q = resolve_question(conn, q_interp["id"], data_dir=isolated_data_dir)
        assert resolved_q["question_resolved"] == 1


@pytest.mark.asyncio
async def test_web_docs_pytorch_monai_numpy_and_chrome_dom_sections(isolated_data_dir: Path) -> None:
    pytorch_html = """
    <html><head><title>torch.nn.MultiheadAttention — PyTorch 2.6</title></head>
    <body><main>
      <section id="torch-nn-multiheadattention">
        <h1>torch.nn.MultiheadAttention</h1>
        <p>Multi-head attention module for transformer encoders.</p>
      </section>
      <dl class="py method">
        <dt class="sig sig-object py" id="torch.nn.MultiheadAttention.forward">
          forward(query, key, value, attn_mask=None)
          <a class="headerlink" href="#torch.nn.MultiheadAttention.forward">¶</a>
        </dt>
        <dd><p>For 3D attn_mask with batch_first=True, supply shape (N * num_heads, L, S) to mask query-key attention weights cleanly.</p></dd>
      </dl>
      <section id="changelog"><h2>Changelog</h2><p>Legacy release notes from PyTorch 1.7 and deprecated flags.</p></section>
    </main></body></html>
    """

    monai_html = """
    <html><head><title>ViT — MONAI Documentation</title></head>
    <body><main>
      <section id="installation"><h2>Installation</h2><p>Install monai via pip install monai or conda-forge.</p></section>
      <section id="monai-vit-3d"><h2>monai.networks.nets.ViT spatial_dims and img_size</h2>
        <p>Configure spatial_dims=3, img_size=(96, 96, 96), and patch_size=(16, 16, 16) for 3D volumetric medical segmentation tasks.</p>
      </section>
      <section id="license"><h2>License</h2><p>Apache 2.0 open source license text.</p></section>
    </main></body></html>
    """

    numpy_dom_sections = [
        {
            "heading": "Installation and Build Notes",
            "level": 2,
            "anchor": "install",
            "text": "How to compile NumPy from source with OpenBLAS and Meson build tools.",
        },
        {
            "heading": "numpy.einsum for Batched Attention Scores",
            "level": 2,
            "anchor": "numpy-einsum-attention",
            "text": "Use np.einsum('bhid,bhjd->bhij', q, k) to compute scaled multi-head attention logits without manual transposes.",
        },
    ]

    with get_conn(isolated_data_dir) as conn:
        create_goal(conn, "PyTorch + MONAI + NumPy ViT Stack")
        create_node(
            conn,
            title="Configure MONAI ViT spatial_dims=3 and img_size=(96,96,96)",
            allocated_minutes=45,
            node_type="coding",
            status="today",
            data_dir=isolated_data_dir,
        )
        create_capture(
            conn,
            raw_text="What 3D attn_mask shape does PyTorch MultiheadAttention forward require, and how do I write batched attention logits with numpy einsum?",
            user_importance=5,
            capture_kind="question",
            data_dir=isolated_data_dir,
        )

        # PyTorch docs via raw HTML parser (Sphinx dt.sig + #headerlink)
        pt = await analyze_resource(
            conn,
            url="https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
            raw_html=pytorch_html,
            data_dir=isolated_data_dir,
        )
        pt_must = pt["reading_guide"]["must_read_sections"]
        assert any("torch.nn.MultiheadAttention.forward" in s["location"] for s in pt_must)
        assert any(s["url"].endswith("#torch.nn.MultiheadAttention.forward") for s in pt_must)
        assert any("Changelog" in s["heading"] for s in pt["reading_guide"]["safe_to_skip"])

        # MONAI docs via raw HTML parser
        mn = await analyze_resource(
            conn,
            url="https://docs.monai.io/en/stable/networks.html",
            raw_html=monai_html,
            data_dir=isolated_data_dir,
        )
        mn_must = mn["reading_guide"]["must_read_sections"]
        assert any("monai-vit-3d" in s["location"] for s in mn_must)
        assert any("Installation" in s["heading"] or "License" in s["heading"] for s in mn["reading_guide"]["safe_to_skip"])

        # NumPy tutorial via Chrome Extension live DOM sections payload
        np_res = await analyze_resource(
            conn,
            url="https://numpy.org/doc/stable/reference/generated/numpy.einsum.html",
            title="numpy.einsum — NumPy Manual",
            dom_sections=numpy_dom_sections,
            data_dir=isolated_data_dir,
        )
        np_must = np_res["reading_guide"]["must_read_sections"]
        assert any("numpy-einsum-attention" in s["location"] for s in np_must)
        assert any("Installation" in s["heading"] for s in np_res["reading_guide"]["safe_to_skip"])
