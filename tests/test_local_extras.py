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

"""Tests for local-only extras: group solitaires, friend requests, and Whisper CLI discovery."""
from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
import sqlite3

import pytest

from wechat_mcp.db.local_extras import FriendRequestReader, SolitaireReader
from wechat_mcp.db.multimodal_index import WhisperCliTranscriber


def _build_local_extras_env(tmp_path: Path) -> Path:
    dec = tmp_path / "decrypted"
    (dec / "contact").mkdir(parents=True)
    (dec / "solitaire").mkdir(parents=True)
    (dec / "general").mkdir(parents=True)

    chatroom = "chat_demo@chatroom"
    chat_hash = hashlib.md5(chatroom.encode("utf-8")).hexdigest()

    with contextlib.closing(sqlite3.connect(dec / "contact" / "contact.db")) as db, db:
        db.execute("CREATE TABLE contact(id INTEGER PRIMARY KEY, username TEXT UNIQUE, alias TEXT, remark TEXT, nick_name TEXT);")
        db.execute("INSERT INTO contact VALUES(1, ?, '', '', '校赛筹备群');", (chatroom,))
        db.execute("INSERT INTO contact VALUES(2, 'wxid_alice', '', 'Alice同学', 'Alice');")
        db.commit()

    with contextlib.closing(sqlite3.connect(dec / "solitaire" / "solitaire.db")) as sdb, sdb:
        sdb.execute(
            f'CREATE TABLE "Solitaire_{chat_hash}"(header TEXT, footer TEXT, content TEXT, solitaire_string TEXT, active_time INT, sid TEXT);'
        )
        sdb.execute(
            f'INSERT INTO "Solitaire_{chat_hash}" VALUES (?, ?, ?, ?, ?, ?);',
            (
                "#接龙\n校赛物资统计",
                "请尽快接龙",
                "1. Alice 证书\n2. Bob 展板",
                "#接龙\n校赛物资统计\n1. Alice 证书\n2. Bob 展板",
                1733300500,
                "sol_1",
            ),
        )
        sdb.execute(
            f'CREATE TABLE "SolitaireValid_{chat_hash}"(title TEXT, valid INT, local_id INT, sort_seq INT, create_time INT);'
        )
        sdb.execute(
            f'INSERT INTO "SolitaireValid_{chat_hash}" VALUES (?, 1, 10, 10, 1733300500);',
            ("校赛物资统计",),
        )
        sdb.execute(
            f'CREATE TABLE "SolitaireFold_{chat_hash}"(front_content TEXT, behind_content TEXT, local_id INT, sort_seq INT, create_time INT);'
        )
        sdb.execute(
            f'INSERT INTO "SolitaireFold_{chat_hash}" VALUES ("a", "b", 10, 10, 1733300500);'
        )
        sdb.commit()

    # Build protobuf detail_buf: field 1 (sub-message) -> field 2 (greeting string)
    greeting = "你好，我是社团的".encode("utf-8")
    sub = bytes([0x12, len(greeting)]) + greeting
    detail_buf = bytes([0x0A, len(sub)]) + sub

    with contextlib.closing(sqlite3.connect(dec / "general" / "general.db")) as gdb, gdb:
        gdb.execute(
            """
            CREATE TABLE FMessageTable(
                user_name_ TEXT, type_ INT, timestamp_ INT, encrypt_user_name_ TEXT,
                content_ TEXT, is_sender_ INT, ticket_ TEXT, scene_ INT,
                fmessage_detail_buf_ BLOB, remark_ TEXT, label_ids_ TEXT
            );
            """
        )
        gdb.execute(
            "INSERT INTO FMessageTable VALUES('wxid_alice', 37, 1733300100, 'enc_secret', '你好请通过', 0, 'ticket_secret', 14, X'', '', '');"
        )
        gdb.execute(
            "INSERT INTO FMessageTable VALUES('wxid_bob', 37, 1733300200, 'enc_secret2', '', 1, 'ticket_secret2', 30, ?, 'Bob备注', '');",
            (detail_buf,),
        )
        gdb.commit()

    return dec


def test_solitaire_reader_lists_and_filters(tmp_path: Path):
    dec = _build_local_extras_env(tmp_path)
    sr = SolitaireReader(dec)
    res = sr.list_solitaires()
    assert res["total"] == 1
    item = res["solitaires"][0]
    assert item["chatroom"] == "chat_demo@chatroom"
    assert item["chat_name"] == "校赛筹备群"
    assert item["fold_count"] == 1
    assert item["item_count"] == 4
    assert item["valid_entries"][0]["title"] == "校赛物资统计"

    assert sr.list_solitaires(chat="筹备群")["total"] == 1
    assert sr.list_solitaires(query="展板")["total"] == 1
    assert sr.list_solitaires(query="不存在")["total"] == 0


def test_friend_request_reader_redacts_tickets_and_decodes_proto(tmp_path: Path):
    dec = _build_local_extras_env(tmp_path)
    fr = FriendRequestReader(dec)
    all_req = fr.list_requests()
    assert all_req["total"] == 2
    first, second = all_req["requests"]

    # Outgoing with protobuf fallback greeting
    assert first["username"] == "wxid_bob"
    assert first["direction"] == "outgoing"
    assert first["scene_name"] == "qr_code"
    assert first["content"] == "你好，我是社团的"
    assert first["display_name"] == "Bob备注"

    # Incoming resolved through contact.db
    assert second["username"] == "wxid_alice"
    assert second["direction"] == "incoming"
    assert second["scene_name"] == "group_chat"
    assert second["display_name"] == "Alice同学"

    # Never leak ticket_ or encrypt_user_name_
    dumped = str(all_req)
    assert "ticket_secret" not in dumped
    assert "enc_secret" not in dumped

    assert fr.list_requests(direction="incoming")["total"] == 1
    assert fr.list_requests(direction="outgoing")["total"] == 1
    with pytest.raises(ValueError):
        fr.list_requests(direction="invalid")


def test_whisper_cli_transcriber_homebrew_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"lmgg")
    fake_bin = tmp_path / "whisper-cli"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr("wechat_mcp.db.multimodal_index.shutil.which", lambda name: None)
    t = WhisperCliTranscriber(model_path=model, binary=str(fake_bin))
    assert t.available() is True
