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

"""W1 integration tests for Config, CLI keys/timeline, MCP timeline/privacy, and doctor."""
from __future__ import annotations

import contextlib
import asyncio
import sys
import datetime
import json
import os
import plistlib
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from tests.conftest import create_empty_sqlite_db_with_reserve
from wechat_mcp.cli import main
from wechat_mcp.config import Config, WeChatConfigError, load_config, load_send_config_fallback
from wechat_mcp.crypto.decrypt import PAGE_SZ, derive_mac_key, encrypt_page
from wechat_mcp.crypto.passphrase_keys import derive_db_key_from_passphrase
from wechat_mcp.db.favorites import FavoritesReader
from wechat_mcp.db.multimodal_index import MultimodalIndex
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.db.shards import md5_table
from wechat_mcp.doctor import format_doctor_report, run_doctor
from wechat_mcp.mcp.server import TOOL_REQUIRED, create_mcp_server
from wechat_mcp.watcher.recall import RecallArchive


def _make_sample_token() -> str:
    return "sk-" + "proj-" + "W1IntegrationMockToken123456"


def _write_passphrase_shard(db_path: Path, passphrase: bytes, salt: bytes, sql_script: str) -> bytes:
    plain_path = db_path.with_suffix(".plain.tmp")
    create_empty_sqlite_db_with_reserve(plain_path)
    conn = sqlite3.connect(plain_path)
    try:
        conn.executescript(sql_script)
        conn.commit()
    finally:
        conn.close()

    enc_key = derive_db_key_from_passphrase(passphrase, salt)
    mac_key = derive_mac_key(enc_key, salt)
    plain_bytes = plain_path.read_bytes()
    plain_path.unlink()

    total_pages = len(plain_bytes) // PAGE_SZ
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("wb") as fout:
        for pgno in range(1, total_pages + 1):
            page = plain_bytes[(pgno - 1) * PAGE_SZ : pgno * PAGE_SZ]
            fout.write(
                encrypt_page(
                    enc_key,
                    mac_key,
                    page,
                    pgno,
                    salt=salt if pgno == 1 else None,
                )
            )
    return enc_key


def _make_fake_wechat_app(app_dir: Path) -> Path:
    contents = app_dir / "Contents"
    macos = contents / "MacOS"
    macos.mkdir(parents=True, exist_ok=True)
    binary = macos / "WeChat"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    with (contents / "Info.plist").open("wb") as fh:
        plistlib.dump(
            {
                "CFBundleIdentifier": "com.tencent.xinWeChat",
                "CFBundleShortVersionString": "4.1.12",
                "CFBundleVersion": "200",
                "CFBundleExecutable": "WeChat",
            },
            fh,
        )
    return app_dir


def _build_rich_decrypted_db(root: Path) -> Path:
    msg_dir = root / "message"
    contact_dir = root / "contact"
    session_dir = root / "session"
    fav_dir = root / "favorite"
    for d in (msg_dir, contact_dir, session_dir, fav_dir):
        d.mkdir(parents=True, exist_ok=True)

    token = _make_sample_token()

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as db, db:
        db.execute(
            """
            CREATE TABLE contact(
                id INTEGER PRIMARY KEY,
                username TEXT UNIQUE,
                alias TEXT,
                remark TEXT,
                nick_name TEXT,
                tags TEXT
            );
            """
        )
        db.execute("CREATE TABLE name2id(username TEXT PRIMARY KEY);")
        db.execute("CREATE TABLE chat_room(id INTEGER PRIMARY KEY, username TEXT, owner TEXT);")
        db.execute("CREATE TABLE chatroom_member(room_id INT, member_id INT);")
        db.execute(
            "INSERT INTO contact VALUES(1, 'wxid_alice', 'alice_a', 'Alice Lead', 'Alice', 'work');"
        )
        db.execute(
            "INSERT INTO contact VALUES(2, 'wxid_bob', 'bob_a', 'Bob Engineer', 'Bob', 'eng');"
        )
        db.execute(
            "INSERT INTO contact VALUES(3, 'wxid_remark_hide', 'rem_a', 'Secret Remark', 'Hidden Nick', 'work');"
        )
        db.execute(
            "INSERT INTO contact VALUES(4, 'wxid_test_hidden', 'med_a', 'Clinic', 'Dr Lee', 'private,medical');"
        )
        db.execute(
            "INSERT INTO contact VALUES(5, 'team_work@chatroom', '', '', 'Engineering Team', 'work');"
        )
        db.execute(
            "INSERT INTO contact VALUES(6, 'secret_ops@chatroom', '', '', 'Confidential Ops', 'ops');"
        )
        db.execute("INSERT INTO name2id(rowid, username) VALUES(1, 'wxid_alice'), (2, 'wxid_bob');")
        db.execute("INSERT INTO chat_room VALUES(10, 'secret_ops@chatroom', 'wxid_alice');")
        db.execute("INSERT INTO chatroom_member VALUES(10, 1), (10, 2);")
        db.commit()

    with contextlib.closing(sqlite3.connect(session_dir / "session.db")) as db, db:
        db.execute(
            """
            CREATE TABLE SessionTable(
                username TEXT PRIMARY KEY,
                type INTEGER,
                unread_count INTEGER,
                summary TEXT,
                last_timestamp INTEGER,
                last_msg_sender TEXT
            );
            """
        )
        db.execute("INSERT INTO SessionTable VALUES('wxid_alice', 1, 0, 'Budget', 1780000500, 'wxid_alice');")
        db.execute("INSERT INTO SessionTable VALUES('wxid_bob', 1, 0, 'Ping', 1780000450, 'wxid_bob');")
        db.execute("INSERT INTO SessionTable VALUES('wxid_remark_hide', 1, 0, 'Hush', 1780000400, 'wxid_remark_hide');")
        db.execute("INSERT INTO SessionTable VALUES('wxid_test_hidden', 1, 0, 'Clinic', 1780000350, 'wxid_test_hidden');")
        db.execute("INSERT INTO SessionTable VALUES('team_work@chatroom', 2, 0, 'Deploy', 1780000300, 'wxid_alice');")
        db.execute("INSERT INTO SessionTable VALUES('secret_ops@chatroom', 2, 0, 'Ops', 1780000250, 'wxid_alice');")
        db.commit()

    def _create_tbl(db: sqlite3.Connection, chat: str) -> str:
        tname = md5_table(chat)
        db.execute(
            f"""
            CREATE TABLE IF NOT EXISTS "{tname}"(
                local_id INTEGER PRIMARY KEY AUTOINCREMENT,
                server_id INTEGER,
                local_type INTEGER,
                sort_seq INTEGER,
                real_sender_id INTEGER,
                create_time INTEGER,
                status INTEGER,
                source TEXT,
                message_content TEXT,
                compress_content BLOB,
                WCDB_CT_message_content INTEGER DEFAULT 0,
                WCDB_CT_source INTEGER DEFAULT 0
            );
            """
        )
        return tname

    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INTEGER);")
        db.execute("INSERT INTO TimeStamp VALUES(1780000500);")
        db.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        users = ["wxid_alice", "wxid_bob", "wxid_remark_hide", "wxid_test_hidden"]
        for idx, uname in enumerate(users, start=1):
            db.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(?, ?, 1);", (idx, uname))

        t_alice = _create_tbl(db, "wxid_alice")
        t_bob = _create_tbl(db, "wxid_bob")
        t_rem = _create_tbl(db, "wxid_remark_hide")
        t_tag = _create_tbl(db, "wxid_test_hidden")
        t_team = _create_tbl(db, "team_work@chatroom")
        t_secret = _create_tbl(db, "secret_ops@chatroom")

        db.execute(
            f'INSERT INTO "{t_alice}" VALUES(1, 101, 1, 1, 1, 1780000500, 2, "", ?, NULL, 0, 0);',
            (f"Budget call 13812345678 and alice@example.com token {token}",),
        )
        db.execute(
            f'INSERT INTO "{t_alice}" VALUES(2, 102, 1, 2, 1, 1780000200, 2, "", "Earlier budget review", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{t_bob}" VALUES(3, 201, 1, 3, 2, 1780000450, 2, "", "Bob private budget note", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{t_rem}" VALUES(4, 301, 1, 4, 3, 1780000400, 2, "", "Remark-excluded secret note", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{t_tag}" VALUES(5, 401, 1, 5, 4, 1780000350, 2, "", "Medical tag private note", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{t_team}" VALUES(6, 501, 1, 6, 1, 1780000300, 2, "", "Team deploy checklist ready", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{t_secret}" VALUES(7, 601, 1, 7, 1, 1780000250, 2, "", "Secret ops deploy note", NULL, 0, 0);'
        )
        db.commit()

    with contextlib.closing(sqlite3.connect(fav_dir / "favorite.db")) as fdb, fdb:
        fdb.execute(
            "CREATE TABLE fav_db_item(local_id INT PRIMARY KEY, server_id INT, type INT, update_time INT, content TEXT, source_id TEXT, fromusr TEXT, realchatname TEXT, star INT);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(1, 901, 5, 1780000500, '<favitem><title>Public Budget Plan</title><fromusr>wxid_alice</fromusr></favitem>', 's1', 'wxid_alice', '', 0);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(2, 902, 5, 1780000501, '<favitem><title>Hidden Budget Note</title><fromusr>wxid_bob</fromusr></favitem>', 's2', 'wxid_bob', '', 0);"
        )
        fdb.commit()

    return root


def test_config_privacy_and_live_sqlcipher_json_env_and_to_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_storage = tmp_path / "wxid_cfg" / "db_storage"
    db_storage.mkdir(parents=True)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_dir": str(db_storage),
                "excluded_contacts": ["wxid_bob", "  Alice  Remark "],
                "excluded_groups": "ops@chatroom, Private Group",
                "excluded_tags": ["medical", "personal"],
                "live_sqlcipher_enabled": True,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)
    monkeypatch.delenv("WECHAT_LIVE_SQLCIPHER", raising=False)

    cfg = load_config(config_file=cfg_file)
    assert cfg.excluded_contacts == ["wxid_bob", "Alice Remark"]
    assert cfg.excluded_groups == ["ops@chatroom", "Private Group"]
    assert cfg.excluded_tags == ["medical", "personal"]
    assert cfg.live_sqlcipher_enabled is True

    d = cfg.to_dict()
    assert d["excluded_contacts"] == ["wxid_bob", "Alice Remark"]
    assert d["excluded_groups"] == ["ops@chatroom", "Private Group"]
    assert d["excluded_tags"] == ["medical", "personal"]
    assert d["live_sqlcipher_enabled"] is True
    assert json.loads(json.dumps(d))["live_sqlcipher_enabled"] is True

    # Env overrides JSON cleanly (including empty string clearing a list)
    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_env1, Env Two")
    monkeypatch.setenv("WECHAT_EXCLUDED_GROUPS", "")
    monkeypatch.setenv("WECHAT_EXCLUDED_TAGS", "vip")
    monkeypatch.setenv("WECHAT_LIVE_SQLCIPHER", "0")

    cfg_env = load_config(config_file=cfg_file)
    assert cfg_env.excluded_contacts == ["wxid_env1", "Env Two"]
    assert cfg_env.excluded_groups == []
    assert cfg_env.excluded_tags == ["vip"]
    assert cfg_env.live_sqlcipher_enabled is False

    # Fallback loader preserves the same settings when WeChat accounts are absent
    fb = load_send_config_fallback(config_file=cfg_file, require_explicit=True)
    assert fb.excluded_contacts == ["wxid_env1", "Env Two"]
    assert fb.excluded_groups == []
    assert fb.excluded_tags == ["vip"]
    assert fb.live_sqlcipher_enabled is False

    # Invalid types raise WeChatConfigError
    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    bad_cfg = tmp_path / "bad_privacy.json"
    bad_cfg.write_text(json.dumps({"db_dir": str(db_storage), "excluded_contacts": 123}), encoding="utf-8")
    with pytest.raises(WeChatConfigError):
        load_config(config_file=bad_cfg)


def test_cli_keys_discover_external_import_and_passphrase_hex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)

    acct_dir = tmp_path / "xwechat_files" / "wxid_test_user"
    db_dir = acct_dir / "db_storage"
    passphrase = b"W1PassphraseBytes0123456789abcde"
    assert len(passphrase) == 32
    salt_msg = b"0123456789abcdef"
    salt_cnt = b"fedcba9876543210"
    k_msg = _write_passphrase_shard(
        db_dir / "message" / "message_0.db", passphrase, salt_msg, "CREATE TABLE t(x INT);"
    )
    k_cnt = _write_passphrase_shard(
        db_dir / "contact" / "contact.db", passphrase, salt_cnt, "CREATE TABLE c(id INT);"
    )

    # Seed an external BYOK source in home
    ext_dir = home / ".wechat-cli"
    ext_dir.mkdir(parents=True)
    ext_all = ext_dir / "all_keys.json"
    ext_all.write_text(
        json.dumps({"message/message_0.db": k_msg.hex(), "contact/contact.db": k_cnt.hex()}),
        encoding="utf-8",
    )

    runner = CliRunner()

    # 1. --discover-external (JSON + formatted)
    r_disc_json = runner.invoke(main, ["keys", "--discover-external", "--json"])
    assert r_disc_json.exit_code == 0, r_disc_json.output
    disc_data = json.loads(r_disc_json.output)
    assert k_msg.hex() not in r_disc_json.output
    by_fmt = {s["source_format"]: s for s in disc_data["sources"]}
    assert by_fmt["wechat-cli"]["valid_format"] is True
    assert by_fmt["wechat-cli"]["entry_count"] == 2
    assert by_fmt["wechat-cli"]["path"] == str(ext_all)

    r_disc_txt = runner.invoke(main, ["keys", "--discover-external"])
    assert r_disc_txt.exit_code == 0
    assert "wechat-cli" in r_disc_txt.output
    assert k_msg.hex() not in r_disc_txt.output

    # 2. --passphrase-hex
    keys_out = tmp_path / "keys_derived.json"
    keys_out.write_text(json.dumps({"_existing": "keep"}), encoding="utf-8")
    r_pp = runner.invoke(
        main,
        [
            "keys",
            "--passphrase-hex",
            passphrase.hex(),
            "--db-dir",
            str(db_dir),
            "--output",
            str(keys_out),
            "--json",
        ],
    )
    assert r_pp.exit_code == 0, r_pp.output
    assert passphrase.hex() not in r_pp.output
    assert k_msg.hex() not in r_pp.output
    pp_data = json.loads(r_pp.output)
    assert pp_data["derived_count"] == 2
    assert set(pp_data["verified_dbs"]) == {"contact/contact.db", "message/message_0.db"}
    written = json.loads(keys_out.read_text(encoding="utf-8"))
    assert written["_existing"] == "keep"
    assert written["message/message_0.db"]["enc_key"] == k_msg.hex()
    if sys.platform != "win32":
        assert (keys_out.stat().st_mode & 0o777) == 0o600

    # Invalid passphrase rejected without echoing input
    r_bad_pp = runner.invoke(
        main,
        ["keys", "--passphrase-hex", "badsecretinput", "--db-dir", str(db_dir)],
    )
    assert r_bad_pp.exit_code == 1
    assert "badsecretinput" not in r_bad_pp.output

    # 3. --import / --import-path + --import-format
    wxkey_file = tmp_path / "wxkey_cfg.json"
    wxkey_file.write_text(
        json.dumps({"keys": {salt_msg.hex(): k_msg.hex(), salt_cnt.hex(): k_cnt.hex()}}),
        encoding="utf-8",
    )
    keys_imp = tmp_path / "keys_imported.json"
    r_imp = runner.invoke(
        main,
        [
            "keys",
            "--import",
            str(wxkey_file),
            "--import-format",
            "wxkey",
            "--db-dir",
            str(db_dir),
            "--output",
            str(keys_imp),
            "--json",
        ],
    )
    assert r_imp.exit_code == 0, r_imp.output
    assert k_msg.hex() not in r_imp.output
    imp_data = json.loads(r_imp.output)
    assert imp_data["source_format"] == "wxkey"
    assert imp_data["imported_count"] == 2
    if sys.platform != "win32":
        assert (keys_imp.stat().st_mode & 0o777) == 0o600
    assert json.loads(keys_imp.read_text(encoding="utf-8"))["contact/contact.db"]["enc_key"] == k_cnt.hex()

    # --import-path auto with greenbubbles passphrase.txt
    gb_file = tmp_path / "passphrase.txt"
    gb_file.write_text(f"PASSPHRASE={passphrase.hex()}\n", encoding="utf-8")
    keys_gb = tmp_path / "keys_gb.json"
    r_gb = runner.invoke(
        main,
        [
            "keys",
            "--import-path",
            str(gb_file),
            "--import-format",
            "auto",
            "--db-dir",
            str(db_dir),
            "--output",
            str(keys_gb),
        ],
    )
    assert r_gb.exit_code == 0, r_gb.output
    assert passphrase.hex() not in r_gb.output
    assert json.loads(keys_gb.read_text(encoding="utf-8"))["message/message_0.db"]["enc_key"] == k_msg.hex()


def test_cli_keys_shadow_bootstrap_mocked_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)

    acct_dir = tmp_path / "xwechat_files" / "wxid_shadow_user"
    db_dir = acct_dir / "db_storage"
    passphrase = b"ShadowPassphraseBytes0123456789a"
    k_msg = _write_passphrase_shard(
        db_dir / "message" / "message_0.db", passphrase, b"saltsaltsalt0001", "CREATE TABLE t(x INT);"
    )
    source_app = _make_fake_wechat_app(tmp_path / "WeChat.app")
    keys_out = tmp_path / "shadow_keys.json"

    def fake_subprocess_run(cmd, **_kwargs):
        exe = str(cmd[0])
        if exe == "ditto":
            src = Path(cmd[-2])
            dst = Path(cmd[-1])
            _make_fake_wechat_app(dst)
            assert src == source_app
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if exe in ("xattr", "codesign", "cp"):
            if exe == "codesign" and "-v" in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if exe == "lldb":
            imp = next(a for a in cmd if a.startswith("command script import "))
            script_path = Path(json.loads(imp.removeprefix("command script import ")))
            capture_file = script_path.parent / "capture.json"
            capture_file.write_text(
                json.dumps({"passphrase_hex": passphrase.hex(), "keys": {}}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    runner = CliRunner()
    with patch("wechat_mcp.crypto.passphrase_keys.subprocess.run", side_effect=fake_subprocess_run):
        res = runner.invoke(
            main,
            [
                "keys",
                "--shadow-bootstrap",
                "--wechat-app",
                str(source_app),
                "--timeout",
                "30",
                "--db-dir",
                str(db_dir),
                "--output",
                str(keys_out),
                "--json",
            ],
        )
    assert res.exit_code == 0, res.output
    assert passphrase.hex() not in res.output
    assert k_msg.hex() not in res.output
    payload = json.loads(res.output)
    assert payload["passphrase_captured"] is True
    assert payload["verified_dbs"] == ["message/message_0.db"]
    if sys.platform != "win32":
        assert (keys_out.stat().st_mode & 0o777) == 0o600
    assert json.loads(keys_out.read_text(encoding="utf-8"))["message/message_0.db"]["enc_key"] == k_msg.hex()

    # Error path must never leak hex secrets
    with patch(
        "wechat_mcp.crypto.passphrase_keys.ShadowWeChatBootstrap.run_shadow_passphrase_capture",
        side_effect=RuntimeError(f"boom {passphrase.hex()} {k_msg.hex()}"),
    ):
        res_err = runner.invoke(
            main,
            ["keys", "--shadow-bootstrap", "--db-dir", str(db_dir), "--pid", "1234"],
        )
        res_json = runner.invoke(
            main,
            ["keys", "--shadow-bootstrap", "--db-dir", str(db_dir), "--pid", "1234", "--json"],
        )
    assert res_err.exit_code == res_json.exit_code == 1
    assert json.loads(res_json.stdout)["diagnostic_code"] == "operation_failed"
    assert passphrase.hex() not in res_err.output + res_json.output
    assert k_msg.hex() not in res_err.output + res_json.output


def test_cli_timeline_json_redact_pagination_and_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "decrypted_dir": str(dec_dir),
                "excluded_contacts": ["wxid_bob", "Secret Remark"],
                "excluded_groups": ["Confidential Ops"],
                "excluded_tags": ["medical"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("wechat_mcp.config.discover_accounts", lambda: [])
    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)

    runner = CliRunner()

    # Snapshot fallback via --config (without --db-dir) + --limit 2 + --redact + --json
    r_p1 = runner.invoke(
        main,
        ["timeline", "--config", str(cfg_file), "--limit", "2", "--order", "desc", "--redact", "--json"],
    )
    assert r_p1.exit_code == 0, r_p1.output
    p1 = json.loads(r_p1.output)
    assert p1["schema"] == "wechat.core.v1"
    assert p1["count"] == 2
    assert p1["has_more"] is True
    assert p1["meta"]["redacted"] is True
    assert p1["meta"]["excluded_count"] == 4
    joined_p1 = json.dumps(p1)
    assert "13812345678" not in joined_p1
    assert "alice@example.com" not in joined_p1
    assert _make_sample_token() not in joined_p1
    assert "[REDACTED_PHONE]" in joined_p1
    assert "[REDACTED_EMAIL]" in joined_p1
    assert "[REDACTED_TOKEN]" in joined_p1
    assert "Bob private" not in joined_p1

    # Page 2 via --cursor
    r_p2 = runner.invoke(
        main,
        [
            "timeline",
            "--config",
            str(cfg_file),
            "--limit",
            "2",
            "--order",
            "desc",
            "--cursor",
            p1["next_cursor"],
            "--json",
        ],
    )
    assert r_p2.exit_code == 0, r_p2.output
    p2 = json.loads(r_p2.output)
    assert p2["count"] == 1
    assert p2["has_more"] is False
    assert p2["messages"][0]["content"] == "Earlier budget review"

    # --query + --session-type + ISO --since + human-readable text output
    iso_since = datetime.datetime.fromtimestamp(1780000250).isoformat()
    r_txt = runner.invoke(
        main,
        [
            "timeline",
            "--config",
            str(cfg_file),
            "--db-dir",
            str(dec_dir),
            "--session-type",
            "group",
            "--since",
            iso_since,
            "--query",
            "deploy",
            "--order",
            "asc",
        ],
    )
    assert r_txt.exit_code == 0, r_txt.output
    assert "Team deploy checklist ready" in r_txt.output
    assert "Secret ops deploy note" not in r_txt.output


def test_mcp_timeline_and_privacy_policy_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)

    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        excluded_contacts=["wxid_bob", "Secret Remark"],
        excluded_groups=["Confidential Ops"],
        excluded_tags=["medical"],
    )
    reader = HistoryReader(dec_dir)
    idx = MultimodalIndex(dec_dir)
    idx.index_favorites(FavoritesReader(dec_dir))
    idx.index_chats(reader)

    recall_archive = RecallArchive(dec_dir, reader=reader)
    recall_archive._persist_recall(
        {
            "server_id": 101,
            "session": "wxid_alice",
            "sender": "Alice",
            "sender_wxid": "wxid_alice",
            "content": "Visible recalled budget line",
            "recalled_at": 1780000510,
            "source": "tip",
        }
    )
    recall_archive._persist_recall(
        {
            "server_id": 201,
            "session": "wxid_bob",
            "sender": "Bob",
            "sender_wxid": "wxid_bob",
            "content": "Hidden Bob recalled line",
            "recalled_at": 1780000520,
            "source": "tip",
        }
    )
    recall_archive._persist_recall(
        {
            "server_id": 601,
            "session": "secret_ops@chatroom",
            "chatroom_id": "secret_ops@chatroom",
            "sender": "Alice",
            "sender_wxid": "wxid_alice",
            "content": "Hidden Ops recalled line",
            "recalled_at": 1780000530,
            "source": "tip",
        }
    )

    server = create_mcp_server(config=cfg, reader=reader, recall_archive=recall_archive)
    assert len(TOOL_REQUIRED) == 51
    assert TOOL_REQUIRED["wechat_core_timeline"] == []
    tools = asyncio.run(server.list_tools())
    assert len(tools) == 51
    core_server = create_mcp_server(config=cfg, reader=reader, core_only=True)
    assert len(asyncio.run(core_server.list_tools())) == 41

    # 1. Health reports privacy counts ONLY — zero excluded names/values
    health = server.call_tool_sync("wechat_core_health")
    assert health["privacy"] == {
        "active": True,
        "excluded_contacts_count": 2,
        "excluded_groups_count": 1,
        "excluded_tags_count": 1,
        "total_rules": 4,
    }
    health_dump = json.dumps(health)
    for forbidden in ("wxid_bob", "Secret Remark", "Confidential Ops", "medical"):
        assert forbidden not in health_dump

    # 2. wechat_core_timeline pagination + query + redact + validation error envelope
    tl1 = server.call_tool_sync(
        "wechat_core_timeline",
        {"limit": 2, "order": "desc", "redact": True},
    )
    assert tl1["schema"] == "wechat.core.v1"
    assert tl1["count"] == 2
    assert tl1["has_more"] is True
    assert tl1["meta"]["excluded_count"] == 4
    assert "13812345678" not in json.dumps(tl1)
    assert "Bob private" not in json.dumps(tl1)

    tl_q = server.call_tool_sync(
        "wechat_core_timeline",
        {"session_type": "group", "query": "deploy"},
    )
    assert [m["content"] for m in tl_q["messages"]] == ["Team deploy checklist ready"]

    tl_err = server.call_tool_sync("wechat_core_timeline", {"order": "sideways"})
    assert tl_err["schema"] == "wechat.core.error.v1"

    # 3. wechat_core_sessions & legacy wechat_chats filtering + accurate paging
    sess_p1 = server.call_tool_sync("wechat_core_sessions", {"limit": 1, "offset": 0})
    assert [s["username"] for s in sess_p1["sessions"]] == ["wxid_alice"]
    assert sess_p1["has_more"] is True
    sess_p2 = server.call_tool_sync("wechat_core_sessions", {"limit": 1, "offset": 1})
    assert [s["username"] for s in sess_p2["sessions"]] == ["team_work@chatroom"]
    assert sess_p2["has_more"] is False
    assert server.call_tool_sync("wechat_chats", {"limit": 10})["total"] == 2

    # 4. wechat_core_messages blocks excluded username, remark, tag, and group
    for hidden_sess in ("wxid_bob", "wxid_remark_hide", "wxid_test_hidden", "secret_ops@chatroom"):
        blocked = server.call_tool_sync("wechat_core_messages", {"session": hidden_sess})
        assert blocked["session"] == hidden_sess
        assert blocked["messages"] == []
        assert blocked["excluded"] is True
        assert blocked["meta"]["excluded"] is True
        blocked_legacy = server.call_tool_sync("wechat_messages", {"username": hidden_sess})
        assert blocked_legacy["messages"] == []
        assert blocked_legacy["excluded"] is True

    # 5. wechat_core_search & wechat_core_search_all (including include_index=True)
    srch_hidden = server.call_tool_sync(
        "wechat_core_search", {"query": "note", "session": "wxid_remark_hide"}
    )
    assert srch_hidden["matches"] == 0
    assert srch_hidden["excluded"] is True

    srch_all = server.call_tool_sync(
        "wechat_core_search_all", {"query": "budget", "include_index": True}
    )
    assert all(m["table"] == md5_table("wxid_alice") for m in srch_all["results"])
    assert srch_all["matches"] == 2
    assert all(h["session"] == "wxid_alice" for h in srch_all["index_results"])
    assert [f["from_user"] for f in srch_all["favorite_results"]] == ["wxid_alice"]

    # 6. wechat_core_contacts & wechat_core_group_members
    contacts = server.call_tool_sync("wechat_core_contacts", {"limit": 50})
    assert [c["username"] for c in contacts["contacts"]] == ["team_work@chatroom", "wxid_alice"]
    grp = server.call_tool_sync("wechat_core_group_members", {"group": "secret_ops@chatroom"})
    assert grp["excluded"] is True
    assert grp["members"] == []

    # 7. wechat_core_recalls
    recalls_all = server.call_tool_sync("wechat_core_recalls", {"refresh": False})
    assert [r["session"] for r in recalls_all["recalls"]] == ["wxid_alice"]
    recalls_hidden = server.call_tool_sync(
        "wechat_core_recalls", {"session": "secret_ops@chatroom", "refresh": False}
    )
    assert recalls_hidden["recalls"] == []
    assert recalls_hidden["excluded"] is True

    # 8. Dynamic env update reloads _get_privacy_policy() cleanly
    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_alice")
    alice_blocked = server.call_tool_sync("wechat_core_messages", {"session": "wxid_alice"})
    assert alice_blocked["excluded"] is True
    assert alice_blocked["messages"] == []

    reader.shards.close()


def test_doctor_w1_diagnostics_keep_overall_ready_and_redact_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    cfg_dir = home / ".config" / "wechat-mcp"
    dec_dir = home / ".local" / "share" / "wechat-mcp" / "decrypted"
    cfg_dir.mkdir(parents=True)
    (dec_dir / "message").mkdir(parents=True)
    (dec_dir / "contact").mkdir(parents=True)
    (dec_dir / "message" / "message_0.db").write_bytes(b"SQLite format 3\x00")
    (dec_dir / "contact" / "contact.db").write_bytes(b"SQLite format 3\x00")

    # External BYOK source in home
    ext_dir = home / ".greenbubbles-acquire"
    ext_dir.mkdir(parents=True)
    secret_pp = "ab" * 32
    (ext_dir / "passphrase.txt").write_text(f"{secret_pp}\n", encoding="utf-8")

    # Valid 0600 keys.json with V2 image key
    secret_db_key = "cd" * 32
    secret_img_key = "ef" * 8
    keys_file = cfg_dir / "keys.json"
    keys_file.write_text(
        json.dumps({"message/message_0.db": {"enc_key": secret_db_key}, "_image_aes_key": secret_img_key}),
        encoding="utf-8",
    )
    keys_file.chmod(0o600)

    # Config with privacy hide-list rules
    excluded_secret_name = "SecretContactAliasXYZ"
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_dir": str(dec_dir),
                "decrypted_dir": str(dec_dir),
                "keys_file": str(keys_file),
                "excluded_contacts": [excluded_secret_name],
                "excluded_groups": ["HiddenGroupABC@chatroom"],
                "excluded_tags": ["confidential_tag"],
            }
        ),
        encoding="utf-8",
    )

    # Fake healthy WeChat.app + FDA + SIP/LLDB + media decoders so overall == "ok"
    app_dir = _make_fake_wechat_app(tmp_path / "WeChat.app")
    acct_container = home / "Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_demo"
    (acct_container / "db_storage").mkdir(parents=True)
    fake_acc = SimpleNamespace(
        wxid="wxid_demo",
        account_dir=acct_container,
        db_storage_dir=acct_container / "db_storage",
        last_active_time=100.0,
        is_active=True,
    )

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)
    monkeypatch.setattr("wechat_mcp.doctor.discover_accounts", lambda: [fake_acc])
    monkeypatch.setattr(
        "wechat_mcp.doctor._check_sip_and_lldb",
        lambda: {"id": "sip_and_lldb", "title": "SIP & LLDB", "status": "ok", "summary": "ready"},
    )
    monkeypatch.setattr(
        "wechat_mcp.doctor._check_media_decoders",
        lambda _cfg: {"id": "media_decoders", "title": "Media Decoders", "status": "ok", "summary": "ready"},
    )

    report = run_doctor(config_file=str(cfg_file), wechat_app_path=app_dir)
    serialized = json.dumps(report) + "\n" + format_doctor_report(report)

    assert report["overall"] == "ok"
    assert report["counts"]["warn"] == 0
    assert report["counts"]["fail"] == 0

    by_id = {c["id"]: c for c in report["checks"]}
    assert by_id["external_byok_sources"]["status"] == "ok"
    assert by_id["external_byok_sources"]["details"]["available_count"] == 1
    assert by_id["privacy_policy"]["status"] == "ok"
    assert by_id["privacy_policy"]["details"] == {
        "active": True,
        "excluded_contacts_count": 1,
        "excluded_groups_count": 1,
        "excluded_tags_count": 1,
        "total_rules": 3,
    }
    assert by_id["agent_skill"]["status"] == "ok"
    assert by_id["agent_skill"]["details"]["repo_skill"] is True

    # Never leak raw keys, passphrases, or excluded names/values
    for secret in (secret_pp, secret_db_key, secret_img_key, excluded_secret_name, "HiddenGroupABC", "confidential_tag"):
        assert secret not in serialized


def test_p1_config_strict_privacy_validation_and_p2_doctor_env_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_dir = tmp_path / "db_storage"
    (db_dir / "message").mkdir(parents=True)
    cfg_path = tmp_path / "config.json"

    for bad_payload in (
        {"db_dir": str(db_dir), "privacy": ["not_a_dict"]},
        {"db_dir": str(db_dir), "excluded_contacts": [None]},
        {"db_dir": str(db_dir), "excluded_contacts": [123]},
        {"db_dir": str(db_dir), "excluded_groups": [True]},
        {"db_dir": str(db_dir), "privacy": {"excluded_tags": [{"name": "vip"}]}},
    ):
        cfg_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(WeChatConfigError):
            load_config(config_file=str(cfg_path))

    # P2 #7: valid config.json + invalid WECHAT_LIVE_SQLCIPHER env must NOT blame config_file
    cfg_path.write_text(json.dumps({"db_dir": str(db_dir)}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WECHAT_LIVE_SQLCIPHER", "invalid_bool_val")
    doc = run_doctor(config_file=str(cfg_path))
    cfg_checks = [c for c in doc["checks"] if c["id"] == "config_file"]
    assert cfg_checks == []


def test_p1_group_members_and_meta_map_msg_md5_and_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    with contextlib.closing(sqlite3.connect(dec_dir / "contact" / "contact.db")) as db, db:
        # Make team_work@chatroom have mixed visible + excluded + unresolved members and excluded owner
        db.execute("INSERT INTO chat_room VALUES(11, 'team_work@chatroom', 'wxid_bob');")
        db.execute("INSERT INTO name2id(rowid, username) VALUES(4, 'wxid_test_hidden');")
        db.execute("INSERT INTO chatroom_member VALUES(11, 1), (11, 2), (11, 4), (11, 999);")
        db.execute(
            "INSERT INTO contact VALUES(7, 'wxid_rich', 'rich_alias', 'RichSecret', 'RichNick', 'vip');"
        )
        db.commit()

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)
    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        excluded_contacts=["wxid_bob", "RichSecret"],
        excluded_groups=["Confidential Ops"],
        excluded_tags=["medical"],
    )

    real_reader = HistoryReader(dec_dir)
    rich_tbl = md5_table("wxid_rich")
    extra_chats = [{"username": f"wxid_pad_{i}", "display_name": f"Pad {i}"} for i in range(1040)]
    extra_chats.append({"username": "wxid_late_hide", "display_name": "RichSecret"})
    extra_chats.append({"username": rich_tbl, "display_name": "", "remark": "", "nick_name": ""})

    class _PagedChatProxy:
        def __init__(self, inner: HistoryReader) -> None:
            self._inner = inner

        def __getattr__(self, item: str):
            return getattr(self._inner, item)

        def list_chats(self, limit: int = 100, offset: int = 0):
            base = self._inner.list_chats(limit=1000, offset=0)
            combined = base + extra_chats
            return combined[offset : offset + limit]

    server = create_mcp_server(config=cfg, reader=_PagedChatProxy(real_reader))

    # P1 #1: group members filters excluded members & excluded owner, and recomputes counts/pagination
    page0 = server.call_tool_sync(
        "wechat_core_group_members", {"group": "team_work@chatroom", "limit": 1, "offset": 0}
    )
    assert page0["owner"] == ""
    assert page0["count"] == 1
    assert page0["total"] == 2
    assert page0["unresolved_count"] == 1
    assert page0["has_more"] is True
    assert [m["username"] for m in page0["members"]] == ["wxid_alice"]

    page1 = server.call_tool_sync(
        "wechat_core_group_members", {"group": "team_work@chatroom", "limit": 5, "offset": 1}
    )
    assert page1["count"] == 1
    assert page1["total"] == 2
    assert page1["has_more"] is False
    assert [m["member_id"] for m in page1["members"]] == [999]

    # P1 #2: chat >1000 excluded AND blank Msg_<md5> did not clobber wxid_rich metadata
    late_blocked = server.call_tool_sync("wechat_core_messages", {"session": "wxid_late_hide"})
    assert late_blocked["excluded"] is True
    rich_tbl_blocked = server.call_tool_sync("wechat_core_messages", {"session": rich_tbl})
    assert rich_tbl_blocked["excluded"] is True

    real_reader.shards.close()


def test_p1_dossier_and_prompts_privacy_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wechat_mcp.db.favorites import FavoritesReader as _FavReader

    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    with contextlib.closing(sqlite3.connect(dec_dir / "contact" / "contact.db")) as db, db:
        db.execute("INSERT INTO chat_room VALUES(11, 'team_work@chatroom', 'wxid_alice');")
        db.execute("INSERT INTO chat_room VALUES(12, 'secret_ops@chatroom', 'wxid_alice');")
        db.execute("INSERT INTO chatroom_member VALUES(11, 1), (12, 1);")
        db.execute(
            "INSERT INTO contact VALUES(8, 'wxid_alice_hide', 'ahide', 'Alice Hidden', 'Alice2', '');"
        )
        db.commit()

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)
    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        excluded_contacts=["wxid_bob", "Alice Hidden"],
        excluded_groups=["secret_ops@chatroom"],
        excluded_tags=["medical"],
    )
    reader = HistoryReader(dec_dir)

    orig_list_fav = _FavReader.list_favorites

    def _patched_favs(self, limit=50, offset=0, fav_type=None, tag=None, since=None, until=None):
        res = orig_list_fav(self, limit=limit, offset=offset, fav_type=fav_type, tag=tag, since=since, until=until)
        res["favorites"].append(
            {
                "local_id": 999,
                "type_name": "link",
                "title": "Hidden room favorite leak",
                "url": "https://secret.example",
                "update_time": 1780000490,
                "from_user": "wxid_alice",
                "from_name": "Alice",
                "chat": "secret_ops@chatroom",
                "chat_name": "Confidential Ops",
            }
        )
        return res

    monkeypatch.setattr(_FavReader, "list_favorites", _patched_favs)
    server = create_mcp_server(config=cfg, reader=reader)

    # P1 #3: resource_dossier & pre_meeting_brief strip hidden candidates, shared_groups & hidden favorites
    async def _read_dossier() -> dict:
        items = await server.read_resource("wechat-core://dossier/Alice")
        return json.loads(items[0].content)

    dossier_res = asyncio.run(_read_dossier())
    assert dossier_res["found"] is True
    assert dossier_res["contact"]["username"] == "wxid_alice"
    assert all(c["username"] != "wxid_alice_hide" for c in dossier_res["candidates"])
    assert [g["username"] for g in dossier_res["shared_groups"]] == ["team_work@chatroom"]
    assert dossier_res["relationship"]["shared_group_count"] == 1
    assert all("Hidden room favorite leak" not in f["title"] for f in dossier_res["favorites"])

    async def _get_prompt(name: str, args: dict) -> str:
        res = await server.get_prompt(name, args)
        return res.messages[0].content.text

    brief = asyncio.run(_get_prompt("pre_meeting_brief", {"contact": "Alice"}))
    assert "secret_ops@chatroom" not in brief
    assert "Hidden room favorite leak" not in brief
    assert "team_work@chatroom" in brief

    # CLI dossier also honors PrivacyPolicy
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_dir": str(dec_dir),
                "decrypted_dir": str(dec_dir),
                "excluded_contacts": ["wxid_bob", "Alice Hidden"],
                "excluded_groups": ["secret_ops@chatroom"],
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    r_dos = runner.invoke(main, ["--config", str(cfg_file), "dossier", "Alice", "--db-dir", str(dec_dir), "--json"])
    assert r_dos.exit_code == 0, r_dos.output
    dos_cli = json.loads(r_dos.output)
    assert [g["username"] for g in dos_cli["shared_groups"]] == ["team_work@chatroom"]
    assert all(c["username"] != "wxid_alice_hide" for c in dos_cli["candidates"])

    # P1 #4: prompt_group_digest resolves DMs as non-groups so excluded_contacts blocks DMs too
    dm_digest = asyncio.run(_get_prompt("group_digest", {"group": "wxid_bob"}))
    assert "excluded by privacy policy" in dm_digest
    dm_by_name = asyncio.run(_get_prompt("group_digest", {"group": "Bob"}))
    assert "excluded by privacy policy" in dm_by_name
    room_blocked = asyncio.run(_get_prompt("group_digest", {"group": "Confidential Ops"}))
    assert "excluded by privacy policy" in room_blocked
    room_ok = asyncio.run(_get_prompt("group_digest", {"group": "Engineering Team"}))
    assert "Team deploy checklist ready" in room_ok

    reader.shards.close()


def test_p1_moments_media_events_and_p2_search_all_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)
    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        excluded_contacts=["wxid_bob", "Secret Remark"],
        excluded_groups=["Confidential Ops"],
        excluded_tags=["medical"],
    )
    reader = HistoryReader(dec_dir)

    class _FakeJournal:
        def drain(self, cursor=None, limit=100, chatroom_id=None):
            return [{"seq": 1, "chatroom_id": chatroom_id, "text": "secret event"}]

        def head(self, chatroom_id=None):
            return {"head_cursor": "1"}

    class _FakeMedia:
        def media_status(self, group, source_server_id, verify_after_open=False):
            raise AssertionError("media_status must not run for excluded session")

        def media_inbox(self, session="", since=0, until=None, limit=50):
            return {
                "schema": "wechat.core.v1",
                "media_schema": "wechat.media.v1",
                "items": [
                    {"session": "wxid_bob", "server_id": "1"},
                    {"session": "secret_ops@chatroom", "server_id": "2"},
                    {"session": "wxid_alice", "server_id": "3"},
                ],
                "total": 3,
                "freshness": 1,
            }

        def media_retention(self, session="", since=0, until=None, limit=50, retention_seconds=604800):
            return {
                "schema": "wechat.core.v1",
                "media_schema": "wechat.media.v1",
                "items": [
                    {"session": "wxid_bob", "server_id": "1", "expired": True, "age_seconds": 999999},
                    {"session": "wxid_alice", "server_id": "3", "expired": False, "age_seconds": 10},
                ],
                "total": 2,
                "expired": 1,
                "retention_seconds": retention_seconds,
                "freshness": 1,
            }

        def export_media(self, resource_id, session, source_server_id):
            raise AssertionError("export_media must not run for excluded session")

        def derive_audio(self, resource_id, session, source_server_id):
            raise AssertionError("derive_audio must not run for excluded session")

        def derive_image(self, resource_id, session, source_server_id):
            raise AssertionError("derive_image must not run for excluded session")

    server = create_mcp_server(
        config=cfg,
        reader=reader,
        journal=_FakeJournal(),
        media_manager=_FakeMedia(),
    )

    # Mock Moments data inside the server closure by patching MomentsReader methods before create_mcp_server
    from wechat_mcp.db.moments import MomentsReader as _MomentsReader

    fake_posts = [
        {"tid": 1, "user_name": "wxid_bob", "nickname": "Bob", "text": "Bob secret moment", "create_time": 100},
        {"tid": 2, "user_name": "wxid_test_hidden", "nickname": "Hidden Tag", "text": "Tag secret moment", "create_time": 99},
        {"tid": 3, "user_name": "wxid_alice", "nickname": "Alice", "text": "Alice public moment", "create_time": 98},
    ]
    monkeypatch.setattr(_MomentsReader, "_all", lambda self: fake_posts)
    monkeypatch.setattr(
        _MomentsReader,
        "posts",
        lambda self, limit=20, offset=0, user=None, since=0, until=None: {
            "schema": "wechat.core.v1",
            "posts": fake_posts[offset : offset + limit],
            "total": len(fake_posts),
            "offset": offset,
            "limit": limit,
            "has_more": offset + limit < len(fake_posts),
            "freshness": 1,
        },
    )
    monkeypatch.setattr(
        _MomentsReader,
        "search",
        lambda self, query, limit=20, offset=0, user=None: {
            "schema": "wechat.core.v1",
            "query": query,
            "posts": fake_posts[offset : offset + limit],
            "matches": len(fake_posts),
            "offset": offset,
            "limit": limit,
            "has_more": offset + limit < len(fake_posts),
        },
    )
    monkeypatch.setattr(
        _MomentsReader,
        "export_image",
        lambda self, tid, media_id=None, output_dir=None, prefer_thumb=False: (_ for _ in ()).throw(
            AssertionError("export_image must not run for excluded author")
        )
        if tid in (1, 2)
        else {"schema": "wechat.core.v1", "status": "ok", "tid": tid},
    )

    # P1 #5: Moments
    mom = server.call_tool_sync("wechat_core_moments", {"limit": 1, "offset": 0})
    assert [p["tid"] for p in mom["posts"]] == [3]
    assert mom["has_more"] is False
    mom_user = server.call_tool_sync("wechat_core_moments", {"user": "wxid_bob"})
    assert mom_user["excluded"] is True and mom_user["posts"] == []
    mom_srch = server.call_tool_sync("wechat_core_moments_search", {"query": "moment", "limit": 5})
    assert [p["tid"] for p in mom_srch["posts"]] == [3]
    assert server.call_tool_sync("wechat_core_moments_image_export", {"tid": 1})["excluded"] is True
    assert server.call_tool_sync("wechat_core_moments_image_export", {"tid": 3})["status"] == "ok"

    # P1 #5: Events & Media
    ev = server.call_tool_sync("wechat_core_events", {"group": "secret_ops@chatroom"})
    assert ev["excluded"] is True and ev["events"] == []
    ev_dm = server.call_tool_sync("wechat_core_events", {"group": "wxid_bob"})
    assert ev_dm["excluded"] is True and ev_dm["events"] == []

    ms = server.call_tool_sync("wechat_core_media_status", {"group": "wxid_bob", "source_server_id": "1"})
    assert ms["excluded"] is True and ms["found_message"] is False

    inbox_explicit = server.call_tool_sync("wechat_core_media_inbox", {"session": "wxid_bob"})
    assert inbox_explicit["excluded"] is True and inbox_explicit["items"] == []
    inbox_all = server.call_tool_sync("wechat_core_media_inbox", {"session": ""})
    assert [i["session"] for i in inbox_all["items"]] == ["wxid_alice"]
    assert inbox_all["total"] == 1

    ret_all = server.call_tool_sync("wechat_core_media_retention", {"session": ""})
    assert [i["session"] for i in ret_all["items"]] == ["wxid_alice"]
    assert ret_all["expired"] == 0 and ret_all["total"] == 1

    for tool_name in ("wechat_core_media_export", "wechat_core_audio_derive", "wechat_core_image_derive"):
        err_res = server.call_tool_sync(
            tool_name, {"resource_id": "r1", "session": "wxid_bob", "source_server_id": "1"}
        )
        assert err_res["schema"] == "wechat.core.error.v1"
        assert err_res["error_type"] == "PrivacyPolicyExcluded"

    # P2 #1: search_all does not leak hidden scanned count and clamps limit=0
    hidden_only = server.call_tool_sync("wechat_core_search_all", {"query": "Remark-excluded", "limit": 10})
    assert hidden_only["matches"] == 0
    assert hidden_only["scanned"] == 0
    zero_lim = server.call_tool_sync("wechat_core_search_all", {"query": "budget", "limit": 0})
    assert zero_lim["matches"] >= 1

    # P2 #1: pagination rescues visible index/favorite hits buried past excluded hits
    class _StarvedIdx:
        def search(self, query, limit=20, offset=0):
            items = [{"session": "wxid_bob", "metadata": {"table": md5_table("wxid_bob")}}] * 4 + [
                {"session": "wxid_alice", "metadata": {"table": md5_table("wxid_alice")}}
            ]
            return {"results": items[offset : offset + limit]}

        def stats(self):
            return {"exists": False}

    class _StarvedFavs:
        def available(self):
            return True

        def search_favorites(self, query, limit=20, offset=0):
            items = [{"from_user": "wxid_bob", "chat": "wxid_bob", "title": f"hid{i}"} for i in range(4)] + [
                {"from_user": "wxid_alice", "chat": "wxid_alice", "title": "vis"}
            ]
            return {"favorites": items[offset : offset + limit]}

    class _MockStarvedReader:
        def __init__(self, inner: HistoryReader) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def search_messages(self, query: str, limit: int = 20, session: str = ""):
            if limit >= 250:
                hits = [
                    {"table": md5_table("wxid_bob"), "content": f"hidden {i}"}
                    for i in range(limit - 1)
                ]
                hits.append({"table": md5_table("wxid_alice"), "content": "visible deep hit"})
                return hits
            return [
                {"table": md5_table("wxid_bob"), "content": f"hidden {i}"}
                for i in range(limit)
            ]

    # Verify index & favorite starvation directly on MultimodalIndex / FavoritesReader mocks
    with patch("wechat_mcp.mcp.server.MultimodalIndex", return_value=_StarvedIdx()), patch(
        "wechat_mcp.mcp.server.FavoritesReader", return_value=_StarvedFavs()
    ):
        s2 = create_mcp_server(config=cfg, reader=_MockStarvedReader(reader))
        s2_res = s2.call_tool_sync("wechat_core_search_all", {"query": "hit", "limit": 2, "include_index": True})
        assert len(s2_res["results"]) == 1
        assert s2_res["results"][0]["content"] == "visible deep hit"
        assert len(s2_res["index_results"]) == 1
        assert s2_res["index_results"][0]["session"] == "wxid_alice"
        assert [f["title"] for f in s2_res["favorite_results"]] == ["vis"]

    reader.shards.close()


def test_p1_p2_cli_keys_timeline_redaction_and_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wechat_mcp.cli import _redact_key_cli_error

    # P2 #2: hex redaction across underscore boundaries
    raw_hex = "ab" * 32
    redacted = _redact_key_cli_error(ValueError(f"bad key_{raw_hex}_tail"))
    assert raw_hex not in redacted
    assert "key_[REDACTED_HEX]_tail" in redacted

    # P1 #7 & P2 #5: timeline nonexistent db_dir, invalid limit, --include-hidden metadata
    runner = CliRunner()
    r_missing = runner.invoke(main, ["timeline", "--db-dir", str(tmp_path / "no_such_dir")])
    assert r_missing.exit_code != 0

    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    r_bad_lim = runner.invoke(main, ["timeline", "--db-dir", str(dec_dir), "--limit", "0"])
    assert r_bad_lim.exit_code != 0

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob")
    r_inc_json = runner.invoke(
        main, ["timeline", "--db-dir", str(dec_dir), "--include-hidden", "--json"]
    )
    assert r_inc_json.exit_code == 0, r_inc_json.output
    inc_payload = json.loads(r_inc_json.output)
    assert inc_payload["meta"]["privacy_bypassed"] is True

    r_inc_txt = runner.invoke(main, ["timeline", "--db-dir", str(dec_dir), "--include-hidden"])
    assert r_inc_txt.exit_code == 0
    assert "privacy hide-list" in r_inc_txt.output

    # P2 #3 & P2 #4: --passphrase-file (hex + raw 32 bytes), account_root normalization, --json on vm & image-keys-only
    passphrase = bytes(range(1, 33))
    salt_msg = os.urandom(16)
    acct_root = tmp_path / "wxid_acct"
    db_dir = acct_root / "db_storage"
    (db_dir / "message").mkdir(parents=True)
    k_msg = _write_passphrase_shard(
        db_dir / "message" / "message_0.db",
        passphrase,
        salt_msg,
        "CREATE TABLE MSG(id INT);",
    )

    pp_hex_file = tmp_path / "pp_hex.key"
    pp_hex_file.write_text(f"0x{passphrase.hex()}\n", encoding="utf-8")
    pp_hex_file.chmod(0o644)
    keys_pp_out = tmp_path / "keys_pp.json"
    r_ppf = runner.invoke(
        main,
        [
            "keys",
            "--passphrase-file",
            str(pp_hex_file),
            "--db-dir",
            str(acct_root),  # account root normalized to db_storage/
            "--output",
            str(keys_pp_out),
            "--json",
        ],
    )
    assert r_ppf.exit_code == 0, r_ppf.output
    if sys.platform != "win32":
        assert (pp_hex_file.stat().st_mode & 0o777) == 0o600
    assert json.loads(r_ppf.output)["verified_dbs"] == ["message/message_0.db"]
    assert passphrase.hex() not in r_ppf.output and k_msg.hex() not in r_ppf.output

    pp_raw_file = tmp_path / "pp_raw.key"
    pp_raw_file.write_bytes(passphrase)
    pp_raw_file.chmod(0o600)
    keys_raw_out = tmp_path / "keys_raw.json"
    r_raw = runner.invoke(
        main,
        ["keys", "--passphrase-file", str(pp_raw_file), "--db-dir", str(db_dir), "--output", str(keys_raw_out), "--json"],
    )
    assert r_raw.exit_code == 0, r_raw.output
    assert json.loads(r_raw.output)["verified_dbs"] == ["message/message_0.db"]

    # Reject symlinked passphrase file
    pp_link = tmp_path / "pp_link.key"
    pp_link.symlink_to(pp_hex_file)
    r_link = runner.invoke(
        main,
        ["keys", "--passphrase-file", str(pp_link), "--db-dir", str(db_dir), "--json"],
    )
    assert r_link.exit_code == 1

    # --passphrase-hex warns in stderr/text and sets warning in JSON
    r_hex_txt = runner.invoke(
        main,
        ["keys", "--passphrase-hex", passphrase.hex(), "--db-dir", str(db_dir), "--output", str(keys_raw_out)],
    )
    assert r_hex_txt.exit_code == 0
    assert "shell history" in r_hex_txt.output
    r_hex_json = runner.invoke(
        main,
        ["keys", "--passphrase-hex", passphrase.hex(), "--db-dir", str(db_dir), "--output", str(keys_raw_out), "--json"],
    )
    assert "warning" in json.loads(r_hex_json.output)

    # P2 #4: --image-keys-only --json & --method vm --json merge without echoing secrets
    fake_img_key = "11" * 8
    fake_xor_key = 0x5A
    keys_vm_out = tmp_path / "keys_vm.json"
    keys_vm_out.write_text(json.dumps({"_existing": "keep_me"}), encoding="utf-8")
    with patch(
        "wechat_mcp.crypto.image_keys.derive_v2_image_keys",
        return_value={"image_aes_key": fake_img_key, "image_xor_key": fake_xor_key, "verified_samples": 2},
    ):
        r_img = runner.invoke(
            main,
            ["keys", "--image-keys-only", "--db-dir", str(acct_root), "--output", str(keys_vm_out), "--json"],
        )
        assert r_img.exit_code == 0, r_img.output
        assert fake_img_key not in r_img.output
        assert json.loads(r_img.output)["verified_samples"] == 2

    with (
        patch("wechat_mcp.crypto.lldb_keys.find_wechat_pid", return_value=4321),
        patch("wechat_mcp.crypto.vm_scan.scan_process_keys", return_value={"message/message_0.db": k_msg.hex()}),
        patch("wechat_mcp.crypto.image_keys.derive_v2_image_keys", return_value=None),
    ):
        r_vm = runner.invoke(
            main,
            ["keys", "--method", "vm", "--db-dir", str(acct_root), "--output", str(keys_vm_out), "--json"],
        )
        assert r_vm.exit_code == 0, r_vm.output
        assert k_msg.hex() not in r_vm.output
        vm_json = json.loads(r_vm.output)
        assert vm_json["extracted_dbs"] == ["message/message_0.db"]
        merged = json.loads(keys_vm_out.read_text(encoding="utf-8"))
        assert merged["_existing"] == "keep_me"
        assert merged["message/message_0.db"]["enc_key"] == k_msg.hex()

    # P2 #3: SKILL.md no longer labels --shadow-bootstrap/--import as v0.4.0 on rule 3
    skill_md = (Path(__file__).resolve().parents[1] / "skills" / "wechat-mcp" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "v0.4.0 `--shadow-bootstrap`" not in skill_md
    assert "--passphrase-file" in skill_md


def test_p1_dossier_recall_sender_wxid_chatroom_id_moments_and_strict_cli_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wechat_mcp.db.dossier import DossierBuilder
    from wechat_mcp.privacy import PrivacyPolicy

    dec_dir = _build_rich_decrypted_db(tmp_path / "decrypted")
    with contextlib.closing(sqlite3.connect(dec_dir / "contact" / "contact.db")) as db, db:
        db.execute(
            "INSERT INTO contact VALUES(9, 'wxid_doc1', 'drlee', '', 'Dr Lee', 'medical');"
        )
        db.commit()

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)

    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        excluded_contacts=["wxid_bob"],
        excluded_groups=["secret_ops@chatroom"],
        excluded_tags=["medical"],
    )
    policy = PrivacyPolicy.from_env_and_config(cfg)
    reader = HistoryReader(dec_dir)

    raw_recalls = [
        # Sender display "Dr Lee" is NOT excluded by name, yet sender_wxid "wxid_doc1" has tag "medical"
        {
            "chatroom": "team_work@chatroom",
            "sender": "Dr Lee",
            "sender_wxid": "wxid_doc1",
            "content": "hidden doc recall",
        },
        # Conversation key via chatroom_id
        {
            "chatroom_id": "secret_ops@chatroom",
            "sender": "Alice",
            "sender_wxid": "wxid_alice",
            "content": "hidden chatroom_id recall",
        },
        # Conversation key via session
        {
            "session": "secret_ops@chatroom",
            "sender": "Alice",
            "sender_wxid": "wxid_alice",
            "content": "hidden session recall",
        },
        # Visible recall inside team_work@chatroom
        {
            "chatroom": "team_work@chatroom",
            "sender": "Alice",
            "sender_wxid": "wxid_alice",
            "content": "visible team recall",
        },
    ]

    class _MockRecallArchive:
        def list_recalls(self, limit=15, chatroom=None, since=None, offset=0):
            return list(raw_recalls)[offset : offset + limit]

    class _MockMoments:
        def posts(self, limit=10, user=None, since=0, offset=0, until=None):
            return {
                "schema": "wechat.core.v1",
                "posts": [
                    {"tid": 10, "user_name": "wxid_doc1", "nickname": "Dr Lee", "text": "hidden medical moment"},
                    {"tid": 11, "user_name": "wxid_alice", "nickname": "Alice", "text": "visible alice moment"},
                ],
                "total": 2,
                "offset": 0,
                "limit": limit,
                "has_more": False,
                "freshness": 1,
            }

    # 1. DossierBuilder directly filters recalls (sender_wxid / chatroom_id / session) and moments
    built = DossierBuilder(
        reader,
        moments_reader=_MockMoments(),
        recall_archive=_MockRecallArchive(),
        privacy_policy=policy,
    ).build("team_work@chatroom", days=0)
    assert [r["content"] for r in built["recalls"]] == ["visible team recall"]
    assert [p["tid"] for p in built["moments"]] == [11]

    # 2. MCP _filter_dossier_payload defense-in-depth also strips leaked mock recalls/moments
    unfiltered_mock_dossier = {
        "schema": "wechat.core.v1",
        "found": True,
        "contact": {"username": "team_work@chatroom", "display_name": "Engineering Team"},
        "candidates": [{"username": "team_work@chatroom", "display_name": "Engineering Team"}],
        "shared_groups": [],
        "favorites": [],
        "moments": _MockMoments().posts()["posts"],
        "recalls": list(raw_recalls),
        "relationship": {"shared_group_count": 0},
    }
    server = create_mcp_server(config=cfg, reader=reader, recall_archive=_MockRecallArchive())
    with patch("wechat_mcp.db.dossier.DossierBuilder.build", return_value=unfiltered_mock_dossier):
        async def _read_team_dossier() -> dict:
            res = await server.read_resource("wechat-core://dossier/team_work@chatroom")
            return json.loads(res[0].content)

        filtered = asyncio.run(_read_team_dossier())
    assert [r["content"] for r in filtered["recalls"]] == ["visible team recall"]
    assert [p["tid"] for p in filtered["moments"]] == [11]

    # 3. wechat-mcp dossier CLI fails closed on bad privacy config & resolves snapshot-only config without WeChat
    runner = CliRunner()
    bad_cfg = tmp_path / "bad_privacy.json"
    bad_cfg.write_text(json.dumps({"decrypted_dir": str(dec_dir), "excluded_contacts": [123]}), encoding="utf-8")
    r_bad = runner.invoke(
        main,
        ["dossier", "wxid_alice", "--config", str(bad_cfg), "--db-dir", str(dec_dir), "--json"],
    )
    assert r_bad.exit_code != 0
    assert "wxid_alice" not in r_bad.output

    snap_cfg = tmp_path / "snapshot_only.json"
    snap_cfg.write_text(
        json.dumps(
            {
                "decrypted_dir": str(dec_dir),
                "excluded_contacts": ["wxid_bob"],
                "excluded_tags": ["medical"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    with patch("wechat_mcp.config.discover_accounts", return_value=[]):
        r_snap_hidden = runner.invoke(
            main, ["dossier", "wxid_bob", "--config", str(snap_cfg), "--json"]
        )
        assert r_snap_hidden.exit_code == 0, r_snap_hidden.output
        assert json.loads(r_snap_hidden.output)["found"] is False

        r_snap_ok = runner.invoke(
            main, ["dossier", "wxid_alice", "--config", str(snap_cfg), "--json"]
        )
        assert r_snap_ok.exit_code == 0, r_snap_ok.output
        assert json.loads(r_snap_ok.output)["contact"]["username"] == "wxid_alice"

    reader.shards.close()




@pytest.mark.parametrize(("message", "code"), [
    ("not allowed to attach", "permission_denied"),
    ("process exited with status = -1", "debugger_failed"),
    ("unexpected termination", "debugger_failed"),
])
def test_shadow_failure_reports_only_a_safe_category(tmp_path, monkeypatch, caplog, message, code):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SUDO_USER", raising=False)
    db_dir = tmp_path / "account" / "db_storage"
    _write_passphrase_shard(db_dir / "message/message_0.db", b"x" * 32, b"s" * 16, "CREATE TABLE t(x);")
    target = tmp_path / "unused.json"
    args = ["keys", "--shadow-bootstrap", "--pid", "1234", "--db-dir", str(db_dir), "--output", str(target)]
    failure = SimpleNamespace(returncode=1, stdout="", stderr=message + " private-marker-123")
    with patch("wechat_mcp.crypto.passphrase_keys.subprocess.run", return_value=failure):
        plain = CliRunner().invoke(main, args)
        structured = CliRunner().invoke(main, [*args, "--json"])
    assert plain.exit_code == structured.exit_code == 1
    assert code in plain.output and "completed" not in plain.output
    assert "import-zip" in plain.output
    assert json.loads(structured.stdout)["diagnostic_code"] == code
    assert "private-marker-123" not in caplog.text + plain.output + structured.output
    assert not target.exists()
