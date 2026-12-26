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

"""Tests for OpenLoopsTracker, WatchTriggerEngine, REST endpoints, MCP resources & PrivacyPolicy."""
from __future__ import annotations

import asyncio
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List

from click.testing import CliRunner
from fastapi.testclient import TestClient
import pytest

from tests.conftest import TEST_API_TOKEN, authenticated_api_client
from wechat_mcp.api.server import create_api_app
from wechat_mcp.cli import main as cli_main
from wechat_mcp.config import Config
from wechat_mcp.db.open_loops import OpenLoopsTracker, format_open_loops_markdown
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.db.shards import md5_table
from wechat_mcp.mcp.server import create_mcp_server
from wechat_mcp.privacy import PrivacyPolicy
from wechat_mcp.watcher.recall import RecallArchive
from wechat_mcp.watcher.triggers import TriggerRule, WatchTriggerEngine, load_trigger_rules


def _seed_synthetic_workspace(tmp_path: Path) -> tuple[Path, int]:
    """Create decrypted WeChat storage with recent open questions, @mentions, commitments & closures."""
    now = int(time.time())
    db_dir = tmp_path / "decrypted"
    msg_dir = db_dir / "message"
    contact_dir = db_dir / "contact"
    session_dir = db_dir / "session"
    msg_dir.mkdir(parents=True)
    contact_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as cdb, cdb:
        cdb.execute(
            "CREATE TABLE contact(id INT PRIMARY KEY, username TEXT, alias TEXT, remark TEXT, nick_name TEXT);"
        )
        cdb.execute("INSERT INTO contact VALUES(1, 'wxid_me', '', 'Me', 'Owner');")
        cdb.execute("INSERT INTO contact VALUES(2, 'wxid_alice', '', 'Alice Boss', 'Alice');")
        cdb.execute("INSERT INTO contact VALUES(3, 'wxid_bob', '', 'Bob Dev', 'Bob');")
        cdb.execute("INSERT INTO contact VALUES(4, 'wxid_hidden', '', 'Hidden Vip', 'Hidden');")
        cdb.execute("INSERT INTO contact VALUES(5, 'room_eng@chatroom', '', 'Eng Core', 'Eng Core');")
        cdb.commit()

    with contextlib.closing(sqlite3.connect(session_dir / "session.db")) as sdb, sdb:
        sdb.execute(
            "CREATE TABLE SessionTable(username TEXT, type INT, unread_count INT, summary TEXT, last_timestamp INT, last_msg_sender TEXT);"
        )
        sdb.execute(
            "INSERT INTO SessionTable VALUES('wxid_alice', 1, 2, 'Can you review Q4 budget?', ?, 'wxid_alice');",
            (now - 120,),
        )
        sdb.execute(
            "INSERT INTO SessionTable VALUES('wxid_bob', 1, 0, '已发', ?, 'wxid_bob');",
            (now - 180,),
        )
        sdb.execute(
            "INSERT INTO SessionTable VALUES('room_eng@chatroom', 2, 1, '@Owner check deploy', ?, 'wxid_alice');",
            (now - 90,),
        )
        sdb.execute(
            "INSERT INTO SessionTable VALUES('wxid_hidden', 1, 5, 'Secret question?', ?, 'wxid_hidden');",
            (now - 30,),
        )
        sdb.commit()

    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as mdb, mdb:
        mdb.execute("CREATE TABLE TimeStamp(timestamp INT);")
        mdb.execute("INSERT INTO TimeStamp VALUES(?);", (now - 86400,))
        mdb.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        mdb.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(1, 'wxid_me', 0);")
        mdb.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(2, 'wxid_alice', 0);")
        mdb.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(3, 'wxid_bob', 0);")
        mdb.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(4, 'wxid_hidden', 0);")

        cols = (
            "local_id INT, server_id INT, local_type INT, sort_seq INT, "
            "real_sender_id INT, create_time INT, status INT, source TEXT, "
            "message_content TEXT, compress_content TEXT, WCDB_CT_message_content INT, WCDB_CT_source INT"
        )
        for sess_name in ("wxid_alice", "wxid_bob", "room_eng@chatroom", "wxid_hidden"):
            tname = md5_table(sess_name)
            mdb.execute(f'CREATE TABLE "{tname}"({cols});')

        # wxid_alice: answered old question, newer unanswered question + open commitment
        ta = md5_table("wxid_alice")
        mdb.execute(
            f'INSERT INTO "{ta}" VALUES(1, 101, 1, 1, 2, ?, 3, "", "Earlier question?", NULL, 0, 0);',
            (now - 600,),
        )
        mdb.execute(
            f'INSERT INTO "{ta}" VALUES(2, 102, 1, 2, 1, ?, 2, "", "Got it, 我明天发你报价单", NULL, 0, 0);',
            (now - 500,),
        )
        mdb.execute(
            f'INSERT INTO "{ta}" VALUES(3, 103, 1, 3, 2, ?, 3, "", "Can you review Q4 budget before Friday?", NULL, 0, 0);',
            (now - 120,),
        )

        # wxid_bob: closed commitment ("I'll send the file" followed by "已发，查收") + no unanswered Q
        tb = md5_table("wxid_bob")
        mdb.execute(
            f'INSERT INTO "{tb}" VALUES(1, 201, 1, 1, 3, ?, 3, "", "I will send the benchmark logs shortly", NULL, 0, 0);',
            (now - 400,),
        )
        mdb.execute(
            f'INSERT INTO "{tb}" VALUES(2, 202, 1, 2, 3, ?, 3, "", "已发，请查收", NULL, 0, 0);',
            (now - 180,),
        )

        # room_eng@chatroom: @mention targeting wxid_me without subsequent reply
        tr = md5_table("room_eng@chatroom")
        src_at = "<msgsource><atuserlist><![CDATA[wxid_me]]></atuserlist></msgsource>"
        mdb.execute(
            f'INSERT INTO "{tr}" VALUES(1, 301, 1, 1, 2, ?, 3, ?, "@Owner please check release blocker", NULL, 0, 0);',
            (now - 90, src_at),
        )

        # wxid_hidden: sensitive user that must NEVER leak when excluded
        th = md5_table("wxid_hidden")
        mdb.execute(
            f'INSERT INTO "{th}" VALUES(1, 401, 1, 1, 4, ?, 3, "", "Hidden secret question?", NULL, 0, 0);',
            (now - 30,),
        )
        mdb.commit()

    return db_dir, now


def test_open_loops_detection_closure_and_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir, _ = _seed_synthetic_workspace(tmp_path)
    reader = HistoryReader(db_dir)
    policy = PrivacyPolicy(excluded_contacts=("wxid_hidden",))
    try:
        tracker = OpenLoopsTracker(reader, self_wxid="wxid_me", self_names=("Owner",))
        res = tracker.scan(days=14, limit=20, privacy_policy=policy)

        assert res["schema"] == "wechat.core.open-loops.v1"
        assert res["summary"]["unanswered_questions"] == 1
        assert res["summary"]["group_mentions"] == 1
        assert res["summary"]["my_commitments"] == 1
        assert res["summary"]["their_commitments"] == 0  # Bob's closed by "已发，请查收"

        texts = [it["text"] for it in res["items"]]
        assert any("Can you review Q4 budget before Friday?" in t for t in texts)
        assert any("release blocker" in t for t in texts)
        assert any("我明天发你报价单" in t for t in texts)
        assert not any("Hidden secret" in t for t in texts)
        assert not any("benchmark logs" in t for t in texts)

        # Verify markdown renderer
        md = format_open_loops_markdown(res)
        assert "Unanswered DM Questions" in md
        assert "Unaddressed Group @Mentions" in md
        assert "Hidden secret" not in md

        # Verify MCP resource & prompt preserve tool counts and filter hidden user
        monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_hidden")
        cfg = Config(
            db_dir=tmp_path,
            wechat_base_dir=tmp_path,
            keys_file=tmp_path / "keys.json",
            decrypted_dir=db_dir,
            decoded_image_dir=tmp_path / "img",
            runtime_dir=tmp_path / "rt",
            wxid="wxid_me",
        )
        srv_default = create_mcp_server(config=cfg, reader=reader)
        srv_core = create_mcp_server(config=cfg, reader=reader, core_only=True)
        assert len(srv_default.TOOL_REQUIRED) == 49
        assert len(srv_core.TOOL_REQUIRED) == 39

        async def _check_mcp() -> None:
            resources = await srv_core.list_resources()
            templates = await srv_core.list_resource_templates()
            prompts = await srv_core.list_prompts()
            assert any(str(r.uri) == "wechat-core://open-loops" for r in resources)
            assert any(
                "wechat-core://open-loops/{days}" in str(t.uriTemplate)
                for t in templates
            )
            assert any(p.name == "open_loops_triage" for p in prompts)

            raw_res = await srv_core.read_resource("wechat-core://open-loops")
            content = "".join(getattr(c, "content", str(c)) for c in raw_res)
            assert "Can you review Q4 budget" in content
            assert "Hidden secret" not in content

            prompt_res = await srv_core.get_prompt("open_loops_triage", {"days": "7"})
            p_text = prompt_res.messages[0].content.text
            assert "do NOT send anything automatically" in p_text
            assert "Hidden secret" not in p_text

        asyncio.run(_check_mcp())
    finally:
        reader.shards.close()


def test_rest_open_loops_unread_recalls_and_privacy_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir, now = _seed_synthetic_workspace(tmp_path)
    cfg = Config(
        db_dir=tmp_path,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=db_dir,
        decoded_image_dir=tmp_path / "img",
        runtime_dir=tmp_path / "rt",
        wxid="wxid_me",
        excluded_contacts=["wxid_hidden"],
    )
    reader = HistoryReader(db_dir)
    try:
        app = create_api_app(config=cfg, reader=reader, api_token=TEST_API_TOKEN)
        unauth = TestClient(app)
        for protected in ("/api/open-loops", "/api/unread", "/api/recalls"):
            assert unauth.get(protected).status_code == 401

        client = authenticated_api_client(app)

        # /api/open-loops
        r_loops = client.get("/api/open-loops?days=14&limit=10")
        assert r_loops.status_code == 200
        loops = r_loops.json()
        assert loops["summary"]["total"] == 3
        assert not any(it["session"] == "wxid_hidden" for it in loops["items"])

        # /api/unread excludes wxid_hidden (leaving only wxid_alice(2) + room_eng(1) = 3 total)
        r_unread = client.get("/api/unread?limit=10&preview_messages=2&compact=true")
        assert r_unread.status_code == 200
        unread = r_unread.json()
        assert unread["unread_session_count"] == 2
        assert unread["total_unread_messages"] == 3
        assert all(s["username"] != "wxid_hidden" for s in unread["sessions"])
        alice_sess = next(s for s in unread["sessions"] if s["username"] == "wxid_alice")
        assert alice_sess["recent_messages"]
        assert "budget" in alice_sess["recent_messages"][-1]["content"]

        # /api/recalls returns empty without creating recall-archive.sqlite when absent
        recall_db = db_dir / "recall-archive.sqlite"
        assert not recall_db.exists()
        r_rec_empty = client.get("/api/recalls")
        assert r_rec_empty.status_code == 200
        assert r_rec_empty.json()["available"] is False
        assert not recall_db.exists()

        # Populate recall-archive.sqlite & re-query
        arch = RecallArchive(db_dir, reader=reader, create_if_missing=True)
        arch._persist_recall(
            {
                "server_id": 9001,
                "session": "wxid_alice",
                "sender": "Alice",
                "content": "Recalled visible note",
                "recalled_at": now - 10,
                "source": "tip",
                "sender_wxid": "wxid_alice",
            }
        )
        arch._persist_recall(
            {
                "server_id": 9002,
                "session": "wxid_hidden",
                "sender": "Hidden",
                "content": "Recalled hidden note",
                "recalled_at": now - 5,
                "source": "tip",
                "sender_wxid": "wxid_hidden",
            }
        )
        r_rec = client.get("/api/recalls?limit=10")
        assert r_rec.status_code == 200
        rec_data = r_rec.json()
        assert rec_data["available"] is True
        assert rec_data["total"] == 1
        assert rec_data["recalls"][0]["content"] == "Recalled visible note"

        # Existing REST endpoints also enforce PrivacyPolicy
        assert not any(c["username"] == "wxid_hidden" for c in client.get("/api/chats").json())
        assert not any(m.get("session") == "wxid_hidden" for m in client.get("/api/search?q=Secret").json())
        assert client.get("/api/chats/wxid_hidden/messages").json()["excluded"] is True
        assert client.get("/api/dossier/wxid_hidden").json()["excluded"] is True
        assert client.get("/api/sessions/resolve?q=Hidden").json()["found"] is False
    finally:
        reader.shards.close()


def test_trigger_engine_cold_start_cooldown_webhook_archive_and_dry_run(
    tmp_path: Path,
) -> None:
    db_dir, now = _seed_synthetic_workspace(tmp_path)
    reader = HistoryReader(db_dir)

    received_webhooks: List[Dict[str, Any]] = []
    redirect_next = {"flag": False}

    class _WebhookHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if redirect_next["flag"]:
                self.send_response(302)
                self.send_header("Location", "https://external.invalid/leak")
                self.end_headers()
                return
            ln = int(self.headers.get("Content-Length", "0") or 0)
            received_webhooks.append(json.loads(self.rfile.read(ln).decode("utf-8")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _WebhookHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # Reject non-loopback webhooks & invalid rules
        with pytest.raises(ValueError):
            TriggerRule(name="bad_ext", keywords=("hi",), action="webhook", webhook_url="https://example.com/hook")
        with pytest.raises(ValueError):
            TriggerRule(name="bad_send", keywords=("hi",), action="send_wechat")
        with pytest.raises(ValueError):
            TriggerRule(name="empty_matchers", action="log")
        with pytest.raises(ValueError):
            TriggerRule(name="bad_trav", keywords=("hi",), action="archive_file", archive_path="../escape.jsonl")

        arch_file = tmp_path / "alerts.jsonl"
        rules_path = tmp_path / "rules.json"
        rules_path.write_text(
            json.dumps(
                {
                    "triggers": [
                        {
                            "name": "urgent_webhook",
                            "keywords": ["urgent", "blocker"],
                            "action": "webhook",
                            "webhook_url": f"http://127.0.0.1:{srv.server_port}/hook",
                            "cooldown_seconds": 300,
                        },
                        {
                            "name": "mention_archive",
                            "mentions_me": True,
                            "action": "archive_file",
                            "archive_path": str(arch_file),
                            "cooldown_seconds": 300,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        rules = load_trigger_rules(rules_path)
        policy = PrivacyPolicy(excluded_contacts=("wxid_hidden",))
        state_file = tmp_path / "trigger-state.json"

        # 1. dry_run never writes state_file or fires actions
        dry_engine = WatchTriggerEngine(
            reader, rules, state_path=state_file, self_wxid="wxid_me", privacy_policy=policy, dry_run=True
        )
        r_dry = dry_engine.evaluate_once()
        assert r_dry["seeded"] is True
        assert r_dry["fired"] == 0
        assert not state_file.exists()

        # 2. First real run seeds cursors without firing alert storm
        engine = WatchTriggerEngine(
            reader, rules, state_path=state_file, self_wxid="wxid_me", self_names=("Owner",), privacy_policy=policy
        )
        r_seed = engine.evaluate_once()
        assert r_seed["seeded"] is True
        assert r_seed["fired"] == 0
        assert state_file.is_file()
        assert not received_webhooks

        # 3. Insert new incoming message from Alice + excluded Hidden user
        with contextlib.closing(sqlite3.connect(db_dir / "message" / "message_0.db")) as mdb, mdb:
            ta = md5_table("wxid_alice")
            th_tbl = md5_table("wxid_hidden")
            mdb.execute(
                f'INSERT INTO "{ta}" VALUES(4, 104, 1, 4, 2, ?, 3, "", "Urgent: please approve server deployment", NULL, 0, 0);',
                (now + 10,),
            )
            mdb.execute(
                f'INSERT INTO "{th_tbl}" VALUES(2, 402, 1, 2, 4, ?, 3, "", "Urgent blocker from hidden", NULL, 0, 0);',
                (now + 12,),
            )
            mdb.commit()
        reader.refresh()

        r_live = engine.evaluate_once()
        assert r_live["seeded"] is False
        assert r_live["fired"] == 1
        assert len(received_webhooks) == 1
        assert received_webhooks[0]["session"] == "wxid_alice"
        assert "Urgent" in received_webhooks[0]["preview"]

        # 4. Cooldown suppresses second alert within 300s even on another message
        with contextlib.closing(sqlite3.connect(db_dir / "message" / "message_0.db")) as mdb, mdb:
            ta = md5_table("wxid_alice")
            mdb.execute(
                f'INSERT INTO "{ta}" VALUES(5, 105, 1, 5, 2, ?, 3, "", "Urgent follow-up!", NULL, 0, 0);',
                (now + 20,),
            )
            mdb.commit()
        reader.refresh()
        r_cd = engine.evaluate_once()
        assert r_cd["fired"] == 0
        assert len(received_webhooks) == 1

        # 5. Backfill with archive_file action + group mention & 302 redirect rejection
        bf_state = tmp_path / "bf-state.json"
        bf_engine = WatchTriggerEngine(
            reader,
            rules,
            state_path=bf_state,
            self_wxid="wxid_me",
            self_names=("Owner",),
            privacy_policy=policy,
            backfill_seconds=600,
        )
        redirect_next["flag"] = True
        r_bf = bf_engine.evaluate_once()
        assert arch_file.is_file()
        archived_lines = [json.loads(line) for line in arch_file.read_text(encoding="utf-8").splitlines() if line]
        assert any(ev["rule"] == "mention_archive" and ev["session"] == "room_eng@chatroom" for ev in archived_lines)
        assert any(ev["outcome"] == "error" for ev in r_bf["events"])
    finally:
        srv.shutdown()
        srv.server_close()
        reader.shards.close()


def test_cli_open_loops_triggers_check_and_sync_watch_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir, _ = _seed_synthetic_workspace(tmp_path)
    rules_path = tmp_path / "triggers.json"
    rules_path.write_text(
        json.dumps({"triggers": [{"name": "log_urgent", "keywords": ["Urgent"], "action": "log"}]}),
        encoding="utf-8",
    )

    runner = CliRunner()
    res_loops = runner.invoke(
        cli_main,
        ["open-loops", "--db-dir", str(db_dir), "--days", "14", "--json"],
    )
    assert res_loops.exit_code == 0, res_loops.output
    data = json.loads(res_loops.output)
    assert data["schema"] == "wechat.core.open-loops.v1"

    state_p = tmp_path / "cli-trig-state.json"
    res_trig = runner.invoke(
        cli_main,
        [
            "triggers",
            "check",
            "--db-dir",
            str(db_dir),
            "--rules",
            str(rules_path),
            "--state-file",
            str(state_p),
            "--dry-run",
            "--json",
        ],
    )
    assert res_trig.exit_code == 0, res_trig.output
    trig_data = json.loads(res_trig.output)
    assert trig_data["rules_loaded"] == 1
    assert trig_data["seeded"] is True
    assert not state_p.exists()

    # Verify sync --watch --triggers invokes WatchTriggerEngine on cycle
    called: List[int] = []

    class _DummySummary:
        synced = 1
        up_to_date = 0
        skipped = 0
        failed = 0

    def _fake_watch(manager: Any, **kwargs: Any) -> None:
        on_cycle = kwargs.get("on_cycle")
        assert callable(on_cycle)
        on_cycle(_DummySummary(), "kqueue")
        called.append(1)

    monkeypatch.setenv("WECHAT_DB_DIR", str(tmp_path))
    monkeypatch.setattr("wechat_mcp.cli.run_sync_watch", _fake_watch)
    res_watch = runner.invoke(
        cli_main,
        [
            "sync",
            "--watch",
            "--triggers",
            "--triggers-file",
            str(rules_path),
            "--db-dir",
            str(tmp_path),
            "--output",
            str(db_dir),
        ],
    )
    assert res_watch.exit_code == 0, res_watch.output
    assert called == [1]


def test_review_hardening_4hex_wxid_new_session_recalls_and_index_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir, now = _seed_synthetic_workspace(tmp_path)
    reader = HistoryReader(db_dir)
    policy = PrivacyPolicy(excluded_contacts=("wxid_hidden",))
    try:
        # 1. WeChat 4.x _4hex container suffix matches DB base wxid
        tracker = OpenLoopsTracker(reader, self_wxid="wxid_me_f1a6")
        assert "Owner" in tracker.self_names
        res = tracker.scan(days=14, limit=20, privacy_policy=policy)
        assert res["summary"]["my_commitments"] == 1
        assert res["summary"]["group_mentions"] == 1

        # 2. Newly discovered session after initial trigger seed does NOT fire historical storm
        rules = load_trigger_rules([{"name": "kw_urgent", "keywords": ["Urgent"], "action": "log"}])
        state_p = tmp_path / "trig-new-sess.json"
        engine = WatchTriggerEngine(
            reader, rules, state_path=state_p, self_wxid="wxid_me_f1a6", privacy_policy=policy
        )
        assert engine.evaluate_once()["seeded"] is True

        # Add a brand-new session containing old historical 'Urgent' message (not in initial seed)
        with contextlib.closing(sqlite3.connect(db_dir / "session" / "session.db")) as sdb, sdb:
            sdb.execute(
                "INSERT INTO SessionTable VALUES('wxid_late', 1, 1, 'Urgent old history', ?, 'wxid_late');",
                (now - 7200,),
            )
            sdb.commit()
        with contextlib.closing(sqlite3.connect(db_dir / "message" / "message_0.db")) as mdb, mdb:
            mdb.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(5, 'wxid_late', 0);")
            tl = md5_table("wxid_late")
            mdb.execute(
                f'CREATE TABLE "{tl}"(local_id INT, server_id INT, local_type INT, sort_seq INT, '
                "real_sender_id INT, create_time INT, status INT, source TEXT, message_content TEXT, "
                "compress_content TEXT, WCDB_CT_message_content INT, WCDB_CT_source INT);"
            )
            mdb.execute(
                f'INSERT INTO "{tl}" VALUES(1, 501, 1, 1, 5, ?, 3, "", "Urgent from 2 years ago", NULL, 0, 0);',
                (now - 7200,),
            )
            mdb.commit()
        reader.refresh()
        r_new = engine.evaluate_once()
        assert r_new["fired"] == 0

        # New message in wxid_late AFTER it was seeded DOES fire
        with contextlib.closing(sqlite3.connect(db_dir / "message" / "message_0.db")) as mdb, mdb:
            tl = md5_table("wxid_late")
            mdb.execute(
                f'INSERT INTO "{tl}" VALUES(2, 502, 1, 2, 5, ?, 3, "", "Urgent live follow-up", NULL, 0, 0);',
                (now + 60,),
            )
            mdb.commit()
        reader.refresh()
        r_after = engine.evaluate_once()
        assert r_after["fired"] == 1
        assert r_after["events"][0]["session"] == "wxid_late"

        # 3. REST /api/recalls filters by both chatroom and session alias
        arch = RecallArchive(db_dir, reader=reader, create_if_missing=True)
        arch._persist_recall(
            {
                "server_id": 9101,
                "session": "room_alpha@chatroom",
                "chatroom_id": "room_alpha@chatroom",
                "sender": "Alice",
                "content": "Alpha recalled",
                "recalled_at": now - 20,
                "source": "tip",
                "sender_wxid": "wxid_alice",
            }
        )
        arch._persist_recall(
            {
                "server_id": 9102,
                "session": "room_beta@chatroom",
                "chatroom_id": "room_beta@chatroom",
                "sender": "Bob",
                "content": "Beta recalled",
                "recalled_at": now - 15,
                "source": "tip",
                "sender_wxid": "wxid_bob",
            }
        )

        # Contact-only contact hidden by display name on /api/index/search
        with contextlib.closing(sqlite3.connect(db_dir / "contact" / "contact.db")) as cdb, cdb:
            cdb.execute("INSERT INTO contact VALUES(6, 'wxid_contactonly', '', 'NoSessionHidden', 'NoSess');")
            cdb.commit()
        from wechat_mcp.db.multimodal_index import MultimodalIndex

        idx = MultimodalIndex(db_dir)
        idx._ensure_schema()
        with contextlib.closing(sqlite3.connect(idx.index_path)) as ic, ic:
            idx._upsert_entry(
                ic,
                doc_key="fav:hidden_conly",
                source_kind="favorite",
                session="",
                source_id="c1",
                title="Confidential contact note",
                text="quarterly plan",
                created_at=now,
                backend="test",
                metadata={"from_name": "NoSessionHidden"},
            )
            idx._upsert_entry(
                ic,
                doc_key="fav:visible",
                source_kind="favorite",
                session="wxid_alice",
                source_id="c2",
                title="Visible plan note",
                text="quarterly plan",
                created_at=now,
                backend="test",
                metadata={"from_name": "Alice"},
            )
            ic.commit()

        monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_hidden,NoSessionHidden")
        cfg = Config(
            db_dir=tmp_path,
            wechat_base_dir=tmp_path,
            keys_file=tmp_path / "keys.json",
            decrypted_dir=db_dir,
            decoded_image_dir=tmp_path / "img",
            runtime_dir=tmp_path / "rt",
            wxid="wxid_me_f1a6",
        )
        app = create_api_app(config=cfg, reader=reader, api_token=TEST_API_TOKEN)
        client = authenticated_api_client(app)

        for qp in ("chatroom=room_alpha@chatroom", "session=room_alpha@chatroom"):
            rr = client.get(f"/api/recalls?{qp}&limit=10").json()
            assert rr["total"] == 1
            assert rr["recalls"][0]["content"] == "Alpha recalled"

        ir = client.get("/api/index/search?q=quarterly&limit=10").json()
        titles = [r["title"] for r in ir["results"]]
        assert "Visible plan note" in titles
        assert "Confidential contact note" not in titles
    finally:
        reader.shards.close()


def test_open_loops_privacy_scope_contact_tags_aliases_stub_and_cli_help(
    tmp_path: Path,
) -> None:
    """OpenLoopsTracker uses SessionMetaIndex for contact.db tags/aliases, fails closed, and handles stubs."""
    from wechat_mcp.privacy_scope import PrivacyMetadataError

    now = int(time.time())
    db_dir = tmp_path / "decrypted"
    for sub in ("contact", "session", "message"):
        (db_dir / sub).mkdir(parents=True, exist_ok=True)

    with contextlib.closing(sqlite3.connect(db_dir / "contact" / "contact.db")) as cdb:
        cdb.execute(
            "CREATE TABLE contact(id INT PRIMARY KEY, username TEXT, alias TEXT, remark TEXT, nick_name TEXT, tags TEXT);"
        )
        cdb.executemany(
            "INSERT INTO contact VALUES(?, ?, ?, ?, ?, ?);",
            [
                (1, "wxid_me", "me_alias", "Me", "Owner", ""),
                (2, "wxid_alice", "alice_pub", "Alice Public", "Alice", "work"),
                (3, "wxid_tagged", "tagged_a", "Dr Lee", "Lee", "private,medical"),
                (4, "wxid_aliased", "vip_secret_alias", "Plain Name", "Plain", "work"),
                (5, "room_eng@chatroom", "", "", "Eng Core", "work"),
            ],
        )
        cdb.commit()

    with contextlib.closing(sqlite3.connect(db_dir / "session" / "session.db")) as sdb:
        sdb.execute(
            "CREATE TABLE SessionTable(username TEXT, type INT, unread_count INT, summary TEXT, last_timestamp INT, last_msg_sender TEXT);"
        )
        sdb.executemany(
            "INSERT INTO SessionTable VALUES(?, ?, ?, ?, ?, ?);",
            [
                ("wxid_alice", 1, 1, "Alice open question?", now - 120, "wxid_alice"),
                ("wxid_tagged", 1, 1, "Medical test result?", now - 90, "wxid_tagged"),
                ("wxid_aliased", 1, 1, "Alias private question?", now - 60, "wxid_aliased"),
                ("room_eng@chatroom", 2, 1, "@Owner check group", now - 30, "wxid_tagged"),
            ],
        )
        sdb.commit()

    cols = (
        "local_id INT, server_id INT, local_type INT, sort_seq INT, "
        "real_sender_id INT, create_time INT, status INT, source TEXT, "
        "message_content TEXT, compress_content TEXT, WCDB_CT_message_content INT, WCDB_CT_source INT"
    )
    with contextlib.closing(sqlite3.connect(db_dir / "message" / "message_0.db")) as mdb:
        mdb.execute("CREATE TABLE TimeStamp(timestamp INT);")
        mdb.execute("INSERT INTO TimeStamp VALUES(?);", (now - 3600,))
        mdb.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        mdb.executemany(
            "INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(?, ?, 0);",
            [
                (1, "wxid_me"),
                (2, "wxid_alice"),
                (3, "wxid_tagged"),
                (4, "wxid_aliased"),
            ],
        )
        for sess_name in ("wxid_alice", "wxid_tagged", "wxid_aliased", "room_eng@chatroom"):
            mdb.execute(f'CREATE TABLE "{md5_table(sess_name)}"({cols});')

        mdb.execute(
            f'INSERT INTO "{md5_table("wxid_alice")}" VALUES(1, 11, 1, 1, 2, ?, 3, "", "Alice open question?", NULL, 0, 0);',
            (now - 120,),
        )
        mdb.execute(
            f'INSERT INTO "{md5_table("wxid_tagged")}" VALUES(1, 12, 1, 1, 3, ?, 3, "", "Medical test result?", NULL, 0, 0);',
            (now - 90,),
        )
        mdb.execute(
            f'INSERT INTO "{md5_table("wxid_aliased")}" VALUES(1, 13, 1, 1, 4, ?, 3, "", "Alias private question?", NULL, 0, 0);',
            (now - 60,),
        )
        src_at = "<msgsource><atuserlist><![CDATA[wxid_me]]></atuserlist></msgsource>"
        mdb.execute(
            f'INSERT INTO "{md5_table("room_eng@chatroom")}" VALUES(1, 14, 1, 1, 3, ?, 3, ?, "@Owner hidden tagged mention", NULL, 0, 0);',
            (now - 50, src_at),
        )
        mdb.execute(
            f'INSERT INTO "{md5_table("room_eng@chatroom")}" VALUES(2, 15, 1, 2, 4, ?, 3, ?, "@Owner hidden alias mention", NULL, 0, 0);',
            (now - 40, src_at),
        )
        mdb.execute(
            f'INSERT INTO "{md5_table("room_eng@chatroom")}" VALUES(3, 16, 1, 3, 2, ?, 3, ?, "@Owner visible Alice mention", NULL, 0, 0);',
            (now - 30, src_at),
        )
        mdb.commit()

    reader = HistoryReader(db_dir)
    policy = PrivacyPolicy(
        excluded_contacts=("vip_secret_alias",),
        excluded_tags=("medical",),
    )
    try:
        tracker = OpenLoopsTracker(reader, self_wxid="wxid_me", self_names=("Owner",))
        res = tracker.scan(days=14, limit=20, privacy_policy=policy)
        texts = [it["text"] for it in res["items"]]
        assert any("Alice open question?" in t for t in texts)
        assert any("visible Alice mention" in t for t in texts)
        assert not any("Medical test result?" in t for t in texts)
        assert not any("Alias private question?" in t for t in texts)
        assert not any("hidden tagged mention" in t for t in texts)
        assert not any("hidden alias mention" in t for t in texts)

        # Corrupt contact.db fails closed with PrivacyMetadataError
        (db_dir / "contact" / "contact.db").write_bytes(b"not a valid sqlite database")
        with pytest.raises(PrivacyMetadataError):
            tracker.scan(days=14, limit=20, privacy_policy=policy)
    finally:
        reader.shards.close()

    # Minimal stub reader without contact_db continues to work cleanly under an active policy
    class _StubReader:
        wxid = "wxid_me"

        def list_chats(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
            if offset > 0:
                return []
            return [
                {"username": "wxid_ok", "display_name": "Ok User", "is_group": False, "last_timestamp": now - 10},
                {"username": "wxid_block", "display_name": "Blocked User", "is_group": False, "last_timestamp": now - 5},
            ][:limit]

        def get_messages(self, session: str, **_kwargs: Any) -> Dict[str, Any]:
            return {
                "messages": [
                    {
                        "server_id": 1,
                        "sender": session,
                        "sender_wxid": session,
                        "content": f"Question from {session}?",
                        "create_time": now - 5,
                    }
                ]
            }

    stub_res = OpenLoopsTracker(_StubReader()).scan(
        days=7,
        privacy_policy=PrivacyPolicy(excluded_contacts=("wxid_block",)),
    )
    assert [it["session"] for it in stub_res["items"]] == ["wxid_ok"]

    # CLI help text aligns with OpenLoopsTracker's 1-365 clamping
    help_res = CliRunner().invoke(cli_main, ["open-loops", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "Lookback window in days (1-365)" in help_res.output
