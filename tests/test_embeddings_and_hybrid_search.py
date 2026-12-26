# Copyright (C) 2026 wechat-mcp contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Tests for loopback-only local embeddings, vector storage, RRF hybrid search & privacy."""
from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List

from click.testing import CliRunner
from fastapi.testclient import TestClient
import pytest

from tests.conftest import TEST_API_TOKEN, authenticated_api_client
from wechat_mcp.api.server import create_api_app
from wechat_mcp.cli import main as cli_main
from wechat_mcp.config import WeChatConfigError, load_config
from wechat_mcp.db.embeddings import (
    LocalEmbeddingClient,
    build_embedding_client,
    cosine_similarity_unit,
    pack_vector,
    rrf_fuse,
    unpack_vector,
    validate_loopback_embed_url,
)
from wechat_mcp.db.favorites import FavoritesReader
from wechat_mcp.db.multimodal_index import MultimodalIndex
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.mcp.server import create_mcp_server


def _concept_vector(text: str) -> List[float]:
    """Deterministic 4-D semantic toy vector where synonyms share axes without literal overlap."""
    t = text.casefold()
    # Axis 0: finance / billing / tax / reimbursement / receipt / invoice
    # Axis 1: travel / flight / hotel / itinerary / airport
    # Axis 2: software / architecture / deploy / database / release
    # Axis 3: baseline small non-zero noise
    finance = sum(
        1.0 for kw in ("finance", "billing", "tax", "invoice", "receipt", "reimbursement", "budget")
        if kw in t
    )
    travel = sum(
        1.0 for kw in ("travel", "flight", "hotel", "itinerary", "airport", "boarding")
        if kw in t
    )
    tech = sum(
        1.0 for kw in ("software", "architecture", "deploy", "database", "release", "sqlite")
        if kw in t
    )
    return [finance + 0.05, travel + 0.05, tech + 0.05, 0.1]


class _MockEmbedState:
    def __init__(self, *, mode: str = "ollama_new", redirect_to: str = "") -> None:
        self.mode = mode  # ollama_new | ollama_legacy | openai | redirect
        self.redirect_to = redirect_to
        self.requests: List[tuple[str, Any]] = []


def _start_mock_embed_server(state: _MockEmbedState):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/api/tags", "/v1/models", "/models"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"models":[{"name":"nomic-embed-text"}]}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            state.requests.append((self.path, body))

            if state.mode == "redirect":
                self.send_response(302)
                self.send_header("Location", state.redirect_to or "https://example.com/steal")
                self.end_headers()
                return

            if self.path == "/api/embed":
                if state.mode == "ollama_legacy":
                    self.send_response(404)
                    self.end_headers()
                    return
                inputs = body.get("input") or []
                vecs = [_concept_vector(str(x)) for x in inputs]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"embeddings": vecs}).encode("utf-8"))
                return

            if self.path == "/api/embeddings":
                vec = _concept_vector(str(body.get("prompt") or ""))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"embedding": vec}).encode("utf-8"))
                return

            if self.path in ("/v1/embeddings", "/embeddings"):
                inputs = body.get("input") or []
                # Emit reversed indices to verify client re-orders by index
                items = [
                    {"index": idx, "embedding": _concept_vector(str(val))}
                    for idx, val in reversed(list(enumerate(inputs)))
                ]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": items}).encode("utf-8"))
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_loopback_ssrf_and_redirect_rejection() -> None:
    assert validate_loopback_embed_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_loopback_embed_url("http://localhost:8080/v1/") == "http://localhost:8080/v1"
    assert validate_loopback_embed_url("http://[::1]:11434") == "http://[::1]:11434"

    for bad in (
        "",
        "https://api.openai.com/v1",
        "http://169.254.169.254/latest",
        "http://10.0.0.5:11434",
        "http://192.168.1.10:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434?leak=1",
        "http://127.0.0.1:11434#frag",
        "file:///etc/passwd",
        "http://[fe80::1]:11434",
        "http://127.0.0.1:11434\nX-Injected: 1",
    ):
        with pytest.raises(ValueError):
            validate_loopback_embed_url(bad)

    state = _MockEmbedState(mode="redirect", redirect_to="https://evil.example/exfil")
    srv = _start_mock_embed_server(state)
    try:
        client = LocalEmbeddingClient(
            base_url=f"http://127.0.0.1:{srv.server_port}",
            model="nomic-embed-text",
            provider="ollama",
        )
        with pytest.raises(Exception):
            client.embed_texts(["secret prompt"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_config_rejects_non_loopback_embed_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dec = tmp_path / "dec"
    dec.mkdir()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"embed_url": "https://api.openai.com/v1", "embed_model": "text-embedding-3-small"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("WECHAT_DB_DIR", str(tmp_path))
    with pytest.raises(WeChatConfigError):
        load_config(config_file=cfg_path, decrypted_dir=dec)


def test_vector_packing_cosine_and_rrf_math() -> None:
    blob = pack_vector([3.0, 4.0, 0.0, 0.0])
    arr = unpack_vector(blob)
    assert len(arr) == 4
    assert math.isclose(arr[0], 0.6, rel_tol=1e-5)
    assert math.isclose(arr[1], 0.8, rel_tol=1e-5)
    assert math.isclose(cosine_similarity_unit(arr, arr), 1.0, rel_tol=1e-5)
    assert cosine_similarity_unit(arr, [1.0, 0.0]) == 0.0

    for bad_vec in ([], [0.0, 0.0], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            pack_vector(bad_vec)

    fused = rrf_fuse(["doc_a", "doc_b", "doc_c"], ["doc_c", "doc_a"])
    # doc_a appears at rank 1 (lex) + rank 2 (sem) => highest RRF score
    assert fused[0][0] == "doc_a"
    assert fused[0][1] > fused[1][1]


def test_local_embedding_client_ollama_legacy_and_openai_dialects() -> None:
    # 1. Ollama legacy 404 fallback (/api/embed -> /api/embeddings)
    st_legacy = _MockEmbedState(mode="ollama_legacy")
    srv_legacy = _start_mock_embed_server(st_legacy)
    try:
        client = LocalEmbeddingClient(
            base_url=f"http://127.0.0.1:{srv_legacy.server_port}",
            model="nomic-embed-text",
            provider="ollama",
        )
        assert client.is_available() is True
        vecs = client.embed_texts(["tax invoice", "flight boarding"])
        assert len(vecs) == 2
        assert any(p == "/api/embed" for p, _ in st_legacy.requests)
        assert any(p == "/api/embeddings" for p, _ in st_legacy.requests)
    finally:
        srv_legacy.shutdown()
        srv_legacy.server_close()

    # 2. OpenAI-compatible /v1/embeddings ordering & /v1 suffix handling
    st_oai = _MockEmbedState(mode="openai")
    srv_oai = _start_mock_embed_server(st_oai)
    try:
        client_oai = LocalEmbeddingClient(
            base_url=f"http://localhost:{srv_oai.server_port}/v1",
            model="bge-m3",
            provider="auto",
        )
        vecs_oai = client_oai.embed_texts(["tax receipt", "sqlite architecture"])
        assert len(vecs_oai) == 2
        assert vecs_oai[0][0] > vecs_oai[0][2]
        assert vecs_oai[1][2] > vecs_oai[1][0]
    finally:
        srv_oai.shutdown()
        srv_oai.server_close()


def _seed_multimodal_corpus(tmp_path: Path) -> Path:
    dec = tmp_path / "decrypted"
    fav_dir = dec / "favorite"
    contact_dir = dec / "contact"
    session_dir = dec / "session"
    fav_dir.mkdir(parents=True)
    contact_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as cdb, cdb:
        cdb.execute("CREATE TABLE contact(id INT PRIMARY KEY, username TEXT, alias TEXT, remark TEXT, nick_name TEXT);")
        cdb.execute("INSERT INTO contact VALUES(1, 'wxid_alice', '', 'Alice Finance', 'Alice');")
        cdb.execute("INSERT INTO contact VALUES(2, 'wxid_secret', '', 'Secret Person', 'Secret');")
        cdb.commit()

    with contextlib.closing(sqlite3.connect(session_dir / "session.db")) as sdb, sdb:
        sdb.execute("CREATE TABLE SessionTable(username TEXT, type INT, unread_count INT, summary TEXT, last_timestamp INT, last_msg_sender TEXT);")
        sdb.execute("INSERT INTO SessionTable VALUES('wxid_alice', 1, 0, 'ok', 1710000100, 'wxid_alice');")
        sdb.execute("INSERT INTO SessionTable VALUES('wxid_secret', 1, 0, 'ok', 1710000050, 'wxid_secret');")
        sdb.commit()

    with contextlib.closing(sqlite3.connect(fav_dir / "favorite.db")) as fdb, fdb:
        fdb.execute(
            "CREATE TABLE fav_db_item(local_id INT PRIMARY KEY, server_id INT, type INT, update_time INT, content TEXT, source_id TEXT, fromusr TEXT, realchatname TEXT, star INT);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(1, 301, 5, 1710000100, '<favitem><title>Q4 Expense Reimbursement</title><desc>Tax invoice and receipt guidelines for vendor payments</desc><fromusr>wxid_alice</fromusr></favitem>', 'f1', 'wxid_alice', '', 0);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(2, 302, 5, 1710000090, '<favitem><title>Tokyo Flight Hotel</title><desc>Airport boarding itinerary</desc><fromusr>wxid_alice</fromusr></favitem>', 'f2', 'wxid_alice', '', 0);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(3, 303, 5, 1710000080, '<favitem><title>Hidden Finance Note</title><desc>Secret billing reimbursement audit</desc><fromusr>wxid_secret</fromusr></favitem>', 'f3', 'wxid_secret', '', 0);"
        )
        fdb.commit()

    return dec


def test_multimodal_embeddings_hybrid_search_and_graceful_fallback(tmp_path: Path) -> None:
    dec = _seed_multimodal_corpus(tmp_path)
    idx = MultimodalIndex(dec)

    # 1. stats() NEVER creates multimodal-index.sqlite on missing file
    st_missing = idx.stats()
    assert st_missing["exists"] is False
    assert st_missing["embeddings"] == {"total": 0, "models": []}
    assert not idx.index_path.exists()

    # Populate entries without embeddings first
    idx.index_favorites(FavoritesReader(dec, reader=HistoryReader(dec)))
    assert idx.stats()["total"] == 3
    assert idx.stats()["embeddings"]["total"] == 0

    # 2. Hybrid search with unconfigured client or missing embeddings falls back to lexical cleanly
    fb_none = idx.search_hybrid("Expense", client=None, mode="hybrid")
    assert fb_none["mode"] == "lexical"
    assert fb_none["fallback_reason"] == "embedding_client_unconfigured"
    assert fb_none["total"] == 1

    # 3. Compute embeddings via loopback mock server & verify incremental skip + force
    st = _MockEmbedState(mode="ollama_new")
    srv = _start_mock_embed_server(st)
    try:
        client = LocalEmbeddingClient(
            base_url=f"http://127.0.0.1:{srv.server_port}",
            model="nomic-embed-text",
            provider="ollama",
        )
        fb_empty = idx.search_hybrid("billing", client=client, mode="hybrid")
        assert fb_empty["mode"] == "lexical"
        assert fb_empty["fallback_reason"] == "no_embeddings_for_model"

        emb1 = idx.index_embeddings(client)
        assert emb1["status"] == "ok"
        assert emb1["embedded"] == 3
        assert emb1["dim"] == 4
        assert idx.stats()["embeddings"] == {
            "total": 3,
            "models": [{"model": "nomic-embed-text", "dim": 4, "count": 3}],
        }

        emb2 = idx.index_embeddings(client)
        assert emb2["embedded"] == 0
        assert emb2["skipped"] == 3

        emb3 = idx.index_embeddings(client, force=True)
        assert emb3["embedded"] == 3

        # 4. Pure semantic query finds finance notes WITHOUT literal keyword overlap
        # ("billing" is not in "Q4 Expense Reimbursement / Tax invoice and receipt guidelines"!)
        sem_res = idx.search_semantic("billing", client)
        assert sem_res["available"] is True
        assert sem_res["mode"] == "semantic"
        assert any("Q4 Expense Reimbursement" in r["title"] for r in sem_res["results"])

        # 5. Hybrid RRF search fuses lexical + semantic results
        hyb_res = idx.search_hybrid("billing invoice", client=client, mode="hybrid")
        assert hyb_res["mode"] == "hybrid"
        assert hyb_res["results"]
        assert "rrf_score" in hyb_res["results"][0]
    finally:
        srv.shutdown()
        srv.server_close()

    # 6. Dead loopback server after embeddings were stored gracefully falls back to lexical
    dead_client = LocalEmbeddingClient(
        base_url=f"http://127.0.0.1:{srv.server_port}",
        model="nomic-embed-text",
        provider="ollama",
        timeout=1.0,
    )
    fb_down = idx.search_hybrid("Expense", client=dead_client, mode="hybrid")
    assert fb_down["mode"] == "lexical"
    assert fb_down["fallback_reason"] == "embedding_request_failed"
    assert fb_down["total"] == 1


def test_privacy_enforced_across_cli_rest_and_mcp_semantic_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec = _seed_multimodal_corpus(tmp_path)
    idx = MultimodalIndex(dec)
    idx.index_favorites(FavoritesReader(dec, reader=HistoryReader(dec)))

    st = _MockEmbedState(mode="ollama_new")
    srv = _start_mock_embed_server(st)
    embed_url = f"http://127.0.0.1:{srv.server_port}"
    try:
        monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_secret")
        monkeypatch.setenv("WECHAT_EMBED_URL", embed_url)
        monkeypatch.setenv("WECHAT_EMBED_MODEL", "nomic-embed-text")
        monkeypatch.setenv("WECHAT_EMBED_PROVIDER", "ollama")

        # 1. CLI `index --no-favorites --embed` & `find --semantic`
        runner = CliRunner()
        res_idx = runner.invoke(
            cli_main,
            [
                "index",
                "--db-dir",
                str(dec),
                "--no-favorites",
                "--embed",
                "--embed-url",
                embed_url,
                "--embed-model",
                "nomic-embed-text",
                "--json",
            ],
        )
        assert res_idx.exit_code == 0, res_idx.output
        assert json.loads(res_idx.output)["embeddings"]["embedded"] == 3

        res_find = runner.invoke(
            cli_main,
            [
                "find",
                "billing",
                "--db-dir",
                str(dec),
                "--index-only",
                "--semantic",
                "--embed-url",
                embed_url,
                "--embed-model",
                "nomic-embed-text",
                "--json",
            ],
        )
        assert res_find.exit_code == 0, res_find.output
        find_data = json.loads(res_find.output)
        assert find_data["index_mode"] == "hybrid"
        find_titles = [r["title"] for r in find_data["index"]]
        assert "Q4 Expense Reimbursement" in find_titles
        assert "Hidden Finance Note" not in find_titles

        # 2. REST GET /api/index/search?mode=hybrid enforces PrivacyPolicy
        reader = HistoryReader(dec)
        app = create_api_app(reader=reader, api_token=TEST_API_TOKEN)
        client = authenticated_api_client(app)
        r_rest = client.get("/api/index/search?q=billing&mode=hybrid&limit=10")
        assert r_rest.status_code == 200
        rest_data = r_rest.json()
        assert rest_data["mode"] == "hybrid"
        rest_titles = [r["title"] for r in rest_data["results"]]
        assert "Q4 Expense Reimbursement" in rest_titles
        assert "Hidden Finance Note" not in rest_titles

        # 3. MCP `wechat_core_search_all(semantic=True)` enforces PrivacyPolicy & preserves tool count
        mcp_default = create_mcp_server(reader=reader)
        mcp_core = create_mcp_server(reader=reader, core_only=True)
        assert len(mcp_default.TOOL_REQUIRED) == 49
        assert len(mcp_core.TOOL_REQUIRED) == 39

        mcp_res = mcp_core.call_tool_sync(
            "wechat_core_search_all",
            {"query": "billing", "semantic": True},
        )
        assert mcp_res["index_mode"] == "hybrid"
        mcp_titles = [r["title"] for r in mcp_res["index_results"]]
        assert "Q4 Expense Reimbursement" in mcp_titles
        assert "Hidden Finance Note" not in mcp_titles
        reader.shards.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_build_embedding_client_passive_vs_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WECHAT_EMBED_URL", raising=False)
    monkeypatch.delenv("WECHAT_EMBED_MODEL", raising=False)
    monkeypatch.delenv("WECHAT_EMBED_PROVIDER", raising=False)
    assert build_embedding_client(None, allow_default=False) is None
    cli = build_embedding_client(None, allow_default=True)
    assert cli is not None
    assert cli.base_url == "http://127.0.0.1:11434"
    assert cli.model == "nomic-embed-text"
