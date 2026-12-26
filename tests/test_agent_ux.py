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

"""Tests for agent-first message formatting, HistoryReader upgrades, and actionable errors."""
from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3

import pytest

from wechat_mcp.db.message_format import (
    extract_match_snippet,
    format_message_for_agent,
    strip_group_sender_prefix,
)
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.db.shards import md5_table
from wechat_mcp.mcp.errors import ERROR_SCHEMA, safe_error


def _create_msg_table(db: sqlite3.Connection, tname: str) -> None:
    db.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{tname}"(
            local_id INT, server_id INT, local_type INT, sort_seq INT,
            real_sender_id INT, create_time INT, status INT, source TEXT,
            message_content TEXT, compress_content TEXT,
            WCDB_CT_message_content INT, WCDB_CT_source INT
        );
        """
    )


def _setup_multi_shard_db(root: Path) -> HistoryReader:
    db_dir = root / "decrypted"
    msg_dir = db_dir / "message"
    contact_dir = db_dir / "contact"
    session_dir = db_dir / "session"
    msg_dir.mkdir(parents=True)
    contact_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as cdb, cdb:
        cdb.execute("CREATE TABLE contact(id INT, username TEXT, alias TEXT, remark TEXT, nick_name TEXT);")
        cdb.executemany(
            "INSERT INTO contact VALUES (?, ?, ?, ?, ?);",
            [
                (1, "wxid_alice01", "alice_alias", "Alice PM", "Alice Nick"),
                (2, "wxid_bob0002", "bob_alias", "Bob Eng", "Bob"),
                (3, "wxid_alice02", "", "Alice Design", "Alice D"),
                (4, "room1@chatroom", "", "", "Core Eng Group"),
                (5, "room_old@chatroom", "", "", "Archive Group"),
            ],
        )
        cdb.commit()

    with contextlib.closing(sqlite3.connect(session_dir / "session.db")) as sdb, sdb:
        sdb.execute(
            "CREATE TABLE SessionTable(username TEXT, type INT, unread_count INT, summary TEXT, last_timestamp INT, last_msg_sender TEXT);"
        )
        sdb.executemany(
            "INSERT INTO SessionTable VALUES (?, ?, ?, ?, ?, ?);",
            [
                ("room1@chatroom", 2, 5, "Latest deploy ok", 2000, "wxid_alice01"),
                ("wxid_alice01", 1, 0, "See you at 3pm", 1800, "wxid_alice01"),
                ("wxid_bob0002", 1, 2, "Review PR", 1500, "wxid_bob0002"),
                ("room_old@chatroom", 2, 0, "Old archive", 500, "wxid_bob0002"),
            ],
        )
        sdb.commit()

    room_t = md5_table("room1@chatroom")
    alice_t = md5_table("wxid_alice01")
    old_room_t = md5_table("room_old@chatroom")

    # Shard 0 holds messages 1..4 in room1 + alice + old_room
    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as m0, m0:
        m0.execute("CREATE TABLE TimeStamp(timestamp INT);")
        m0.execute("INSERT INTO TimeStamp VALUES(1000);")
        m0.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        m0.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES (1, 'wxid_alice01', 0), (2, 'wxid_bob0002', 0);")
        _create_msg_table(m0, room_t)
        _create_msg_table(m0, alice_t)
        _create_msg_table(m0, old_room_t)

        quote_xml = (
            "wxid_bob0002:\n"
            "<msg><appmsg><title>Sounds good!</title><type>57</type>"
            "<refermsg><type>3</type><svrid>102</svrid><fromusr>wxid_alice01</fromusr>"
            "<displayname>Alice PM</displayname>"
            "<content>&lt;msg&gt;&lt;img md5='deadbeef' aeskey='secret' width='800' height='600'/&gt;&lt;/msg&gt;</content>"
            "</refermsg></appmsg></msg>"
        )
        sticker_xml = (
            "wxid_alice01:\n"
            '<msg><emoji fromusername="wxid_alice01" md5="abc123" aeskey="SUPERSECRET" '
            'cdnurl="https://cdn.example.com/e?authkey=XYZ" width="240" height="240" /></msg>'
        )
        m0.executemany(
            f'INSERT INTO "{room_t}" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0);',
            [
                (1, 101, 1, 10, 1, 1000, 2, "", "wxid_alice01:\nKickoff meeting tomorrow"),
                (2, 102, 3, 20, 1, 1010, 2, "", 'wxid_alice01:\n<msg><img md5="abc" aeskey="SECRETKEY1" width="1280" height="720" cdnmidimgurl="https://mmbiz.qpic.cn/foo"/></msg>'),
                (3, 103, 49, 30, 2, 1020, 2, "", quote_xml),
                (4, 104, 47, 40, 1, 1030, 2, "", sticker_xml),
            ],
        )
        m0.execute(
            f'INSERT INTO "{alice_t}" VALUES (1, 201, 1, 10, 1, 1800, 2, "", "Deploy checklist keyword inside DM", NULL, 0, 0);'
        )
        m0.execute(
            f'INSERT INTO "{old_room_t}" VALUES (1, 301, 1, 10, 2, 500, 2, "", "Deploy checklist keyword in archive", NULL, 0, 0);'
        )
        m0.commit()

    # Create filler shards 1..10 so shard 11 is an overflow shard (>10)
    for idx in range(1, 11):
        with contextlib.closing(sqlite3.connect(msg_dir / f"message_{idx}.db")) as ms, ms:
            ms.execute("CREATE TABLE TimeStamp(timestamp INT);")
            ms.execute("INSERT INTO TimeStamp VALUES(1200);")
            ms.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
            ms.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES (1, 'wxid_alice01', 0), (2, 'wxid_bob0002', 0);")
            ms.commit()

    with contextlib.closing(sqlite3.connect(msg_dir / "message_11.db")) as m11, m11:
        m11.execute("CREATE TABLE TimeStamp(timestamp INT);")
        m11.execute("INSERT INTO TimeStamp VALUES(2000);")
        m11.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        m11.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES (1, 'wxid_alice01', 0), (2, 'wxid_bob0002', 0);")
        _create_msg_table(m11, room_t)
        file_xml = (
            "<msg><appmsg><title>architecture-spec.pdf</title><type>6</type>"
            "<appattach><totallen>2097152</totallen></appattach></appmsg></msg>"
        )
        m11.executemany(
            f'INSERT INTO "{room_t}" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0);',
            [
                (5, 105, 49, 50, 2, 1900, 2, "", file_xml),
                (6, 106, 1, 60, 1, 2000, 2, "", "Latest deploy ok for release"),
            ],
        )
        m11.commit()

    return HistoryReader(db_dir)


def test_format_message_variants_and_security():
    # Normal colons in prose are untouched; XML group prefix is stripped even without sender_wxid
    assert strip_group_sender_prefix("Agenda: review at 3pm") == "Agenda: review at 3pm"
    assert strip_group_sender_prefix("wxid_u1:\nhello", sender_wxid="wxid_u1") == "hello"
    assert strip_group_sender_prefix("wxid_u1:\n<msg><emoji /></msg>").startswith("<msg>")

    # Image + sticker never leak aeskey or cdnurl
    img_fmt = format_message_for_agent(
        '<msg><img aeskey="LEAK_ME" cdnmidimgurl="https://mmbiz.qpic.cn/p?authkey=SECRET" width="640" height="480" /></msg>',
        3,
    )
    assert img_fmt["text"] == "[图片 640x480]"
    assert "LEAK_ME" not in img_fmt["text"]
    assert "SECRET" not in img_fmt["text"]

    sticker_fmt = format_message_for_agent(
        '<msg><emoji aeskey="LEAK_EMOJI" cdnurl="https://v.qq.com/x?token=TOK" /></msg>',
        47,
    )
    assert sticker_fmt == {"text": "[表情]", "kind": "sticker", "is_compact_summary": True}

    # Voice, video, location, contact card, sysmsg
    assert format_message_for_agent('<msg><voicemsg voicelength="6400"/></msg>', 34)["text"] == "[语音 6s]"
    assert format_message_for_agent('<msg><videomsg playlength="18"/></msg>', 43)["text"] == "[视频 18s]"

    loc_fmt = format_message_for_agent(
        '<msg><location x="31.23" y="121.47" label="Shanghai" poiname="Bund" /></msg>',
        48,
    )
    assert loc_fmt["text"] == "[位置] Bund (Shanghai)"
    assert loc_fmt["location"]["name"] == "Bund"

    card_fmt = format_message_for_agent(
        '<msg username="wxid_private_999" nickname="Carol" />',
        42,
    )
    assert card_fmt["text"] == "[名片] Carol"
    assert "wxid_private_999" not in card_fmt["text"]

    sys_fmt = format_message_for_agent(
        'Bob invited <_wc_custom_link_ color="#576B95">Carol</_wc_custom_link_> to join',
        10000,
    )
    assert sys_fmt["text"] == "Bob invited Carol to join"

    # Link strips auth query params; mini program; merged forward; transfer; XXE rejected
    link_fmt = format_message_for_agent(
        "<msg><appmsg><title>Release Notes</title><des>Summary</des><type>5</type>"
        "<url>https://example.com/post?id=42&amp;token=SECRET_TOK</url></appmsg></msg>",
        49,
    )
    assert "Release Notes" in link_fmt["text"]
    assert "SECRET_TOK" not in link_fmt["text"]
    assert link_fmt["url"] == "https://example.com/post?id=42"

    mp_fmt = format_message_for_agent(
        "<msg><appmsg><title>Order Status</title><type>33</type>"
        "<weappinfo><sourcedisplayname>ShopApp</sourcedisplayname></weappinfo></appmsg></msg>",
        49,
    )
    assert mp_fmt["text"] == "[小程序:ShopApp] Order Status"

    fwd_fmt = format_message_for_agent(
        "<msg><appmsg><title>Group Chat History</title><des>Alice: hi</des><type>19</type></appmsg></msg>",
        49,
    )
    assert fwd_fmt["text"].startswith("[聊天记录] Group Chat History")

    pay_fmt = format_message_for_agent(
        "<msg><appmsg><type>2000</type><wcpayinfo><pay_memo>Lunch</pay_memo></wcpayinfo></appmsg></msg>",
        49,
    )
    assert pay_fmt["text"] == "[转账] Lunch"

    xxe_fmt = format_message_for_agent(
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><msg><appmsg><title>&xxe;</title><type>5</type></appmsg></msg>',
        49,
    )
    assert "etc/passwd" not in xxe_fmt["text"]

    snip = extract_match_snippet("A" * 40 + " important TARGET phrase here " + "B" * 40, "target", radius=15)
    assert "TARGET" in snip
    assert snip.startswith("…") and snip.endswith("…")


def test_list_chats_filters_and_resolve_session(tmp_path: Path):
    reader = _setup_multi_shard_db(tmp_path)

    all_chats = reader.list_chats()
    assert len(all_chats) == 4
    assert all("last_time" in c and c["last_time"] for c in all_chats)

    groups = reader.list_chats(is_group=True)
    assert [c["username"] for c in groups] == ["room1@chatroom", "room_old@chatroom"]

    unread = reader.list_chats(unread_only=True)
    assert [c["username"] for c in unread] == ["room1@chatroom", "wxid_bob0002"]

    recent_groups = reader.list_chats(is_group=True, since_time=1000, query="Core")
    assert [c["username"] for c in recent_groups] == ["room1@chatroom"]

    # Fuzzy + exact + ambiguous session resolution
    by_nick = reader.resolve_session("Bob")
    assert by_nick["found"] is True
    assert by_nick["ambiguous"] is False
    assert by_nick["session"] == "wxid_bob0002"

    by_id = reader.resolve_session("wxid_alice01")
    assert by_id["found"] is True
    assert by_id["ambiguous"] is False
    assert by_id["session"] == "wxid_alice01"

    ambig = reader.resolve_session("Alice")
    assert ambig["found"] is True
    assert ambig["ambiguous"] is True
    assert ambig["session"] is None
    assert len(ambig["candidates"]) == 2

    missing = reader.resolve_session("nonexistent_person")
    assert missing["found"] is False
    assert missing["session"] is None


def test_get_messages_latest_sender_until_and_compact_overflow(tmp_path: Path):
    reader = _setup_multi_shard_db(tmp_path)

    # Latest 3 messages across shard_0 + overflow shard_11, returned chronologically ASC
    latest_res = reader.get_messages("room1@chatroom", limit=3, latest=True, compact=True)
    assert latest_res["total"] == 6
    assert [m["server_id"] for m in latest_res["messages"]] == [104, 105, 106]
    assert latest_res["messages"][0]["content"] == "[表情]"
    assert latest_res["messages"][1]["content"] == "[文件] architecture-spec.pdf (2.0 MB)"
    assert latest_res["messages"][1]["file_size"] == 2097152
    assert latest_res["messages"][2]["content"] == "Latest deploy ok for release"

    # Quoted reply compact check + zero secret leakage
    q_page = reader.get_messages("room1@chatroom", limit=1, offset=2, compact=True)
    q_msg = q_page["messages"][0]
    assert q_msg["server_id"] == 103
    assert q_msg["content_kind"] == "quote_reply"
    assert q_msg["quoted"]["sender"] == "Alice PM"
    assert q_msg["quoted"]["content"] == "[图片 800x600]"
    assert q_msg["quoted"]["server_id"] == 102
    assert "SECRET" not in q_msg["content"]

    # Sender filter + until_time + descending order across overflow shards
    bob_msgs = reader.get_messages("room1@chatroom", sender="Bob Eng", until_time=1950, order="desc", compact=True)
    assert bob_msgs["total"] == 2
    assert [m["server_id"] for m in bob_msgs["messages"]] == [105, 103]

    with pytest.raises(ValueError):
        reader.get_messages("room1@chatroom", order="invalid")


def test_get_context_and_search_messages_upgrades(tmp_path: Path):
    reader = _setup_multi_shard_db(tmp_path)

    # Context window spanning boundary between shard_0 (104) and overflow shard_11 (105)
    ctx = reader.get_context("room1@chatroom", server_id=104, before=2, after=2, compact=True)
    assert ctx["found"] is True
    assert ctx["chat_name"] == "Core Eng Group"
    assert ctx["is_group"] is True
    assert ctx["before_count"] == 2
    assert ctx["after_count"] == 2
    assert [m["server_id"] for m in ctx["messages"]] == [102, 103, 104, 105, 106]
    assert ctx["messages"][2]["is_anchor"] is True
    assert "is_anchor" not in ctx["messages"][0]

    # Context by around_time
    ctx_ts = reader.get_context("room1@chatroom", around_time=1905, before=1, after=1, compact=True)
    assert ctx_ts["found"] is True
    assert ctx_ts["anchor_server_id"] == 105
    assert [m["server_id"] for m in ctx_ts["messages"]] == [104, 105, 106]

    # Search with recency order (Alice DM ts=1800 beats old room ts=500) + enrichment
    hits = reader.search_messages("keyword", limit=10, compact=True)
    assert len(hits) == 2
    assert hits[0]["session"] == "wxid_alice01"
    assert hits[0]["chat_name"] == "Alice PM"
    assert hits[0]["is_group"] is False
    assert "snippet" in hits[0]
    assert hits[1]["session"] == "room_old@chatroom"

    # Search offset, time filter, and type pushdown
    paged_hits = reader.search_messages("keyword", offset=1, limit=1, compact=True)
    assert len(paged_hits) == 1
    assert paged_hits[0]["session"] == "room_old@chatroom"

    # Phantom XML attribute queries do NOT return compact media noise hits
    assert reader.search_messages("SUPERSECRET", session="room1@chatroom", compact=True) == []

    # File title search works across overflow shard with compact snippet
    spec_hits = reader.search_messages("architecture-spec", sender="Bob", type_=49, compact=True)
    assert len(spec_hits) == 1
    assert spec_hits[0]["session"] == "room1@chatroom"
    assert spec_hits[0]["chat_name"] == "Core Eng Group"
    assert spec_hits[0]["is_group"] is True
    assert "[文件]" in spec_hits[0]["content"]


def test_safe_error_actionable_hints_preserve_contract():
    base_err = safe_error(ValueError("bad /Users/test_user/file"))
    assert base_err["schema"] == ERROR_SCHEMA
    assert "/Users/[USER]" in base_err["message"]
    assert "hint" not in base_err

    locked_err = safe_error(sqlite3.OperationalError("database is locked"), retryable=True)
    assert locked_err["schema"] == ERROR_SCHEMA
    assert locked_err["retryable"] is True
    assert "locked" in locked_err["hint"].lower()

    missing_err = safe_error(FileNotFoundError("/Users/mock/decrypted/contact.db"))
    assert "doctor" in missing_err["hint"] or "sync" in missing_err["hint"]

    custom_err = safe_error("fail", hint="check /Users/mock/cfg", retryable=False)
    assert custom_err["hint"] == "check /Users/[USER]/cfg"
    assert custom_err["retryable"] is False

    short_wxid_err = safe_error("lookup failed for wxid_alice01")
    assert "wxid_alice01" not in short_wxid_err["message"]
    assert "[REDACTED_WXID]" in short_wxid_err["message"]


def test_p2_redaction_and_edge_cases(tmp_path: Path):
    # 1. Type 50 voip call, empty sysmsg with aeskey, and unknown XML type never leak raw XML/secrets
    assert format_message_for_agent('<voip><aeskey>SECRET</aeskey></voip>', 50)["text"] == "[语音/视频通话]"
    assert format_message_for_agent('<sysmsg aeskey="SECRET"></sysmsg>', 10000)["text"] == "[系统消息]"
    assert format_message_for_agent('<msg><custom aeskey="SECRET"/></msg>', 99)["text"] == "[类型99消息]"
    assert format_message_for_agent('<msg aeskey="SECRET" unclosed', 99)["text"] == "[类型99消息]"

    # 2. Quote reply without displayname never leaks fromusr wxid
    q_fmt = format_message_for_agent(
        "<msg><appmsg><title>Noted</title><type>57</type>"
        "<refermsg><type>1</type><svrid>11</svrid><fromusr>wxid_secret_sender</fromusr>"
        "<content>original text</content></refermsg></appmsg></msg>",
        49,
    )
    assert "wxid_secret_sender" not in q_fmt["text"]
    assert q_fmt["quoted"]["sender"] == ""

    # 3. strip_group_sender_prefix strips wxid_...:\n even without sender_wxid
    assert strip_group_sender_prefix("wxid_fallback01:\nplain group message") == "plain group message"

    # 4. mp.weixin.qq.com preserves canonical article query params and strips auth params
    wx_art = format_message_for_agent(
        "<msg><appmsg><title>Deep Dive</title><type>5</type>"
        "<url>https://mp.weixin.qq.com/s?__biz=MzA=&amp;mid=123&amp;idx=1&amp;sn=abc&amp;chksm=SECRET&amp;pass_ticket=TOK</url>"
        "</appmsg></msg>",
        49,
    )
    assert wx_art["url"] == "https://mp.weixin.qq.com/s?__biz=MzA%3D&mid=123&idx=1&sn=abc"
    assert "SECRET" not in wx_art["url"]
    assert "TOK" not in wx_art["url"]

    # 5. list_chats without session.db sorts across ALL tables before slicing offset/limit
    no_sess_dir = tmp_path / "no_session_db"
    msg_dir = no_sess_dir / "message"
    msg_dir.mkdir(parents=True)
    t_old = "Msg_" + "0" * 32
    t_new = "Msg_" + "f" * 32
    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INT);")
        db.execute("INSERT INTO TimeStamp VALUES(300);")
        _create_msg_table(db, t_old)
        _create_msg_table(db, t_new)
        db.execute(f'INSERT INTO "{t_old}" VALUES (1, 1, 1, 1, 1, 100, 2, "", "old", NULL, 0, 0);')
        db.execute(f'INSERT INTO "{t_new}" VALUES (1, 2, 1, 1, 1, 300, 2, "", "new", NULL, 0, 0);')
        db.commit()
    no_sess_reader = HistoryReader(no_sess_dir)
    top1 = no_sess_reader.list_chats(limit=1)
    assert len(top1) == 1
    assert top1[0]["username"] == t_new
    assert top1[0]["last_timestamp"] == 300

    # 6. Malformed SessionTable.last_timestamp does not abort _ensure_table_map
    mal_dir = tmp_path / "malformed_ts"
    (mal_dir / "message").mkdir(parents=True)
    (mal_dir / "session").mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(mal_dir / "session" / "session.db")) as sdb, sdb:
        sdb.execute(
            "CREATE TABLE SessionTable(username TEXT, type INT, unread_count INT, summary TEXT, last_timestamp TEXT, last_msg_sender TEXT);"
        )
        sdb.execute("INSERT INTO SessionTable VALUES ('wxid_badts1', 1, 0, '', 'not_an_int', '');")
        sdb.execute("INSERT INTO SessionTable VALUES ('wxid_goodts2', 1, 0, '', 500, '');")
        sdb.commit()
    mal_reader = HistoryReader(mal_dir)
    assert mal_reader.resolve_table_info(md5_table("wxid_goodts2"))["last_timestamp"] == 500

    # 7. _safe_http_url drops userinfo@ authority while keeping canonical mp.weixin params
    spoof_mp = format_message_for_agent(
        "<msg><appmsg><title>Article</title><type>5</type>"
        "<url>https://evil.com@mp.weixin.qq.com/s?__biz=MzA=&amp;sn=abc&amp;chksm=SECRET</url>"
        "</appmsg></msg>",
        49,
    )
    assert spoof_mp["url"] == "https://mp.weixin.qq.com/s?__biz=MzA%3D&sn=abc"
    assert "evil.com" not in spoof_mp["url"]

    spoof_gen = format_message_for_agent(
        "<msg><appmsg><title>Site</title><type>5</type>"
        "<url>https://user:pass@example.com/a?token=SECRET</url></appmsg></msg>",
        49,
    )
    assert spoof_gen["url"] == "https://example.com/a"
    assert "user:pass" not in spoof_gen["url"]

    # 8. get_messages(sender=...) SQL pushdown pagination & nonexistent sender
    multi_reader = _setup_multi_shard_db(tmp_path / "pushdown")
    bob_p1 = multi_reader.get_messages("room1@chatroom", sender="Bob Eng", limit=1, offset=0, latest=True, compact=True)
    bob_p2 = multi_reader.get_messages("room1@chatroom", sender="Bob Eng", limit=1, offset=1, latest=True, compact=True)
    assert bob_p1["total"] == 2
    assert bob_p1["messages"][0]["server_id"] == 105
    assert bob_p2["messages"][0]["server_id"] == 103
    nobody = multi_reader.get_messages("room1@chatroom", sender="NoSuchPerson")
    assert nobody["total"] == 0 and nobody["messages"] == []
    multi_reader.shards.close()


def test_phase_b_mcp_agent_ux_tools_and_privacy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase B MCP wiring: upgraded existing tools, 5 new tools, zero-write startup, and PrivacyPolicy."""
    import json
    from wechat_mcp.config import Config
    from wechat_mcp.mcp.server import create_mcp_server

    reader = _setup_multi_shard_db(tmp_path)
    dec_dir = reader.db_dir
    fav_dir = dec_dir / "favorite"
    fav_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(fav_dir / "favorite.db")) as fdb, fdb:
        fdb.execute(
            "CREATE TABLE fav_db_item(local_id INT PRIMARY KEY, server_id INT, type INT, update_time INT, "
            "content TEXT, source_id TEXT, fromusr TEXT, realchatname TEXT, star INT);"
        )
        fdb.executemany(
            "INSERT INTO fav_db_item VALUES (?, ?, 5, ?, ?, ?, ?, ?, 0);",
            [
                (
                    1,
                    901,
                    1900,
                    "<favitem><title>Architecture RFC</title><link>https://example.com/rfc?token=SECRET</link>"
                    "<fromusr>wxid_alice01</fromusr><taglist><tag>arch</tag></taglist></favitem>",
                    "f1",
                    "wxid_alice01",
                    "",
                ),
                (
                    2,
                    902,
                    1950,
                    "<favitem><title>Bob Private Fav</title><link>https://example.com/bob</link>"
                    "<fromusr>wxid_bob0002</fromusr><taglist><tag>arch</tag></taglist></favitem>",
                    "f2",
                    "wxid_bob0002",
                    "",
                ),
            ],
        )
        fdb.commit()

    # Clear env privacy vars first so baseline behavior is deterministic
    for var in ("WECHAT_EXCLUDED_CONTACTS", "WECHAT_EXCLUDED_GROUPS", "WECHAT_EXCLUDED_TAGS"):
        monkeypatch.delenv(var, raising=False)

    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self_mock",
    )
    server = create_mcp_server(config=cfg, reader=reader, core_only=True)

    # 1. Zero-write cold start + recalls compact mode
    assert not (dec_dir / "recall-archive.sqlite").exists()
    empty_rec = server.call_tool_sync("wechat_core_recalls", {"refresh": False, "compact": True})
    assert empty_rec["total"] == 0
    assert not (dec_dir / "recall-archive.sqlite").exists()

    # 2. wechat_core_sessions filters
    unread_only = server.call_tool_sync("wechat_core_sessions", {"unread_only": True})
    assert [s["username"] for s in unread_only["sessions"]] == ["room1@chatroom", "wxid_bob0002"]
    group_q = server.call_tool_sync("wechat_core_sessions", {"query": "Core Eng", "is_group": True, "since": 1600})
    assert [s["username"] for s in group_q["sessions"]] == ["room1@chatroom"]

    # 3. wechat_core_messages: latest=True, compact=True, until, sender, max_chars, exact-multiple cursor
    latest_compact = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "limit": 2, "latest": True, "compact": True, "sender": "Bob Eng"},
    )
    assert latest_compact["count"] == 2
    assert latest_compact["next_cursor"] is None
    assert [m["server_id"] for m in latest_compact["messages"]] == [103, 105]
    assert "[文件] architecture-spec.pdf" in latest_compact["messages"][1]["content"]
    assert "aeskey" not in json.dumps(latest_compact)

    # Exact multiple pagination (2 messages with limit=2 => has_more=False)
    exact_page = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "sender": "Bob Eng", "limit": 2, "offset": 0},
    )
    assert exact_page["count"] == 2
    assert exact_page["has_more"] is False
    assert exact_page["next_cursor"] is None

    # max_chars budget enforcement
    budgeted = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "limit": 10, "latest": True, "compact": True, "max_chars": 250},
    )
    assert budgeted["truncated"] is True
    assert budgeted["omitted_count"] >= 4
    assert budgeted["count"] == 1

    # 4. wechat_core_search & wechat_core_search_all: filters, compact dedup, multi-page cursor
    s_compact = server.call_tool_sync(
        "wechat_core_search",
        {"query": "deploy", "session": "room1@chatroom", "compact": True, "since": 1500, "until": 2500},
    )
    assert "messages" not in s_compact
    assert s_compact["matches"] == 1
    assert s_compact["results"][0]["server_id"] == 106
    assert "snippet" in s_compact["results"][0]

    s_raw = server.call_tool_sync(
        "wechat_core_search",
        {"query": "deploy", "session": "room1@chatroom", "compact": False},
    )
    assert s_raw["messages"] == s_raw["results"]

    sa_p1 = server.call_tool_sync("wechat_core_search_all", {"query": "Deploy", "limit": 1, "compact": True})
    assert sa_p1["matches"] == 1
    assert sa_p1["has_more"] is True
    assert sa_p1["next_cursor"] == "cursor_1"
    sa_p2 = server.call_tool_sync(
        "wechat_core_search_all", {"query": "Deploy", "limit": 2, "cursor": sa_p1["next_cursor"], "compact": True}
    )
    assert sa_p2["offset"] == 1
    assert sa_p2["matches"] == 2
    assert sa_p2["has_more"] is False

    # 5. 5 new Core tools (unfiltered)
    amb = server.call_tool_sync("wechat_core_resolve_session", {"query": "Alice"})
    assert amb["found"] is True and amb["ambiguous"] is True
    assert len(amb["candidates"]) == 2

    ctx_sid = server.call_tool_sync(
        "wechat_core_context", {"session": "room1@chatroom", "server_id": 103, "before": 1, "after": 1}
    )
    assert ctx_sid["found"] is True
    assert ctx_sid["anchor_index"] == 1
    assert ctx_sid["count"] == 3
    assert [m["server_id"] for m in ctx_sid["messages"]] == [102, 103, 104]
    ctx_ts = server.call_tool_sync(
        "wechat_core_context", {"session": "room1@chatroom", "around_time": 1025, "before": 1, "after": 1}
    )
    assert ctx_ts["found"] is True
    ctx_err = server.call_tool_sync("wechat_core_context", {"session": "room1@chatroom"})
    assert ctx_err["schema"] == ERROR_SCHEMA

    unread = server.call_tool_sync("wechat_core_unread", {"preview_messages": 2, "compact": True})
    assert unread["total_unread_sessions"] == 2
    assert unread["total_unread_messages"] == 7
    assert unread["unread_sessions"][0]["username"] == "room1@chatroom"
    assert len(unread["unread_sessions"][0]["recent_messages"]) == 2

    dos_md = server.call_tool_sync("wechat_core_dossier", {"contact": "wxid_alice01", "days": 0, "format": "markdown"})
    assert dos_md["found"] is True
    assert "Person Dossier" in dos_md["markdown"]
    dos_json = server.call_tool_sync("wechat_core_dossier", {"contact": "wxid_alice01", "days": 0, "format": "json"})
    assert dos_json["found"] is True and dos_json["format"] == "json"
    dos_err = server.call_tool_sync("wechat_core_dossier", {"contact": "wxid_alice01", "format": "xml"})
    assert dos_err["schema"] == ERROR_SCHEMA

    favs = server.call_tool_sync("wechat_core_favorites", {"query": "RFC", "tag": "arch"})
    assert favs["available"] is True and favs["total"] == 1
    assert "SECRET" not in favs["favorites"][0]["url"]

    # 6. PrivacyPolicy enforcement across upgraded + new MCP tools
    priv_cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_images",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self_mock",
        excluded_contacts=["wxid_bob0002", "Alice Design"],
    )
    priv_server = create_mcp_server(config=priv_cfg, reader=reader, core_only=True)

    # wxid_alice02 excluded -> "Alice" becomes unambiguously wxid_alice01!
    priv_res = priv_server.call_tool_sync("wechat_core_resolve_session", {"query": "Alice"})
    assert priv_res["found"] is True and priv_res["ambiguous"] is False
    assert priv_res["session"] == "wxid_alice01"

    # Excluded sender in group filtered out & anchor_index recomputed
    priv_ctx = priv_server.call_tool_sync(
        "wechat_core_context", {"session": "room1@chatroom", "server_id": 103, "before": 2, "after": 2}
    )
    assert priv_ctx["found"] is False
    assert priv_ctx["anchor_index"] is None
    assert all(m["sender_wxid"] != "wxid_bob0002" for m in priv_ctx["messages"])

    priv_ctx2 = priv_server.call_tool_sync(
        "wechat_core_context", {"session": "room1@chatroom", "server_id": 102, "before": 1, "after": 2}
    )
    assert priv_ctx2["found"] is True
    assert priv_ctx2["anchor_index"] == 1
    assert [m["server_id"] for m in priv_ctx2["messages"]] == [101, 102, 104]

    # Excluded session hidden from unread, dossier, favorites
    priv_unread = priv_server.call_tool_sync("wechat_core_unread", {"preview_messages": 2})
    assert [s["username"] for s in priv_unread["unread_sessions"]] == ["room1@chatroom"]
    assert all(m["sender_wxid"] != "wxid_bob0002" for m in priv_unread["unread_sessions"][0]["recent_messages"])

    priv_dos = priv_server.call_tool_sync("wechat_core_dossier", {"contact": "wxid_bob0002"})
    assert priv_dos["excluded"] is True and priv_dos["found"] is False

    priv_favs = priv_server.call_tool_sync("wechat_core_favorites", {})
    assert priv_favs["total"] == 1 and priv_favs["favorites"][0]["local_id"] == 1

    # Mock compact recalls compatibility
    class _CompactRecallStub:
        def scan(self, _sess):
            return []

        def list_recalls(self, limit=50, chatroom=None, since=None, offset=0, compact=False):
            return [{"server_id": 9, "content": "[图片]" if compact else "<msg><img /></msg>"}]

    recall_srv = create_mcp_server(config=cfg, reader=reader, recall_archive=_CompactRecallStub(), core_only=True)
    assert recall_srv.call_tool_sync("wechat_core_recalls", {"refresh": False, "compact": True})["recalls"][0]["content"] == "[图片]"
    assert recall_srv.call_tool_sync("wechat_core_recalls", {"refresh": False, "compact": False})["recalls"][0]["content"] == "<msg><img /></msg>"

    reader.shards.close()


def test_phase_b_rest_api_and_cli_agent_ux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase B REST API & CLI endpoints expose filters, resolve, and context with PrivacyPolicy."""
    import json
    from click.testing import CliRunner
    from fastapi.testclient import TestClient
    from wechat_mcp.api.server import create_api_app
    from wechat_mcp.cli import main

    reader = _setup_multi_shard_db(tmp_path)
    dec_dir = reader.db_dir
    for var in ("WECHAT_EXCLUDED_CONTACTS", "WECHAT_EXCLUDED_GROUPS", "WECHAT_EXCLUDED_TAGS"):
        monkeypatch.delenv(var, raising=False)

    # REST API checks
    token = "A" * 43
    app = create_api_app(reader=reader, api_token=token)
    client = TestClient(app)
    hdrs = {"Authorization": f"Bearer {token}"}

    chats = client.get("/api/chats?q=Core&is_group=true&unread_only=true&since_time=1500", headers=hdrs)
    assert chats.status_code == 200
    assert [c["username"] for c in chats.json()] == ["room1@chatroom"]

    res_ep = client.get("/api/sessions/resolve?q=Alice&limit=5", headers=hdrs)
    assert res_ep.status_code == 200
    assert res_ep.json()["ambiguous"] is True

    msgs_ep = client.get("/api/chats/room1@chatroom/messages?limit=2&latest=true&compact=true&sender=Bob%20Eng", headers=hdrs)
    assert msgs_ep.status_code == 200
    assert [m["server_id"] for m in msgs_ep.json()["messages"]] == [103, 105]

    ctx_ep = client.get("/api/chats/room1@chatroom/context?server_id=103&before=1&after=1", headers=hdrs)
    assert ctx_ep.status_code == 200
    assert [m["server_id"] for m in ctx_ep.json()["messages"]] == [102, 103, 104]

    ctx_422 = client.get("/api/chats/room1@chatroom/context", headers=hdrs)
    assert ctx_422.status_code == 422

    srch_ep = client.get("/api/search?q=deploy&session=room1@chatroom&since_time=1500&compact=true", headers=hdrs)
    assert srch_ep.status_code == 200
    assert len(srch_ep.json()) == 1 and srch_ep.json()[0]["server_id"] == 106

    # CLI checks
    runner = CliRunner()
    r_find = runner.invoke(
        main,
        ["find", "Deploy", "--db-dir", str(dec_dir), "--since", "1000", "--sender", "Alice PM", "--compact", "--json"],
    )
    assert r_find.exit_code == 0, r_find.output
    find_data = json.loads(r_find.output)
    assert len(find_data["chats"]) >= 2

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_alice02")
    r_res = runner.invoke(main, ["resolve", "Alice", "--db-dir", str(dec_dir), "--json"])
    assert r_res.exit_code == 0, r_res.output
    res_data = json.loads(r_res.output)
    assert res_data["found"] is True and res_data["ambiguous"] is False
    assert res_data["session"] == "wxid_alice01"

    r_ctx = runner.invoke(
        main, ["context", "room1@chatroom", "--db-dir", str(dec_dir), "--server-id", "103", "--before", "1", "--after", "1", "--json"]
    )
    assert r_ctx.exit_code == 0, r_ctx.output
    ctx_data = json.loads(r_ctx.output)
    assert ctx_data["found"] is True and ctx_data["anchor_index"] == 1

    reader.shards.close()


def test_p1_excluded_quoted_sender_scrubbed_across_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Excluded quoted senders and nested media brackets must be redacted across all read surfaces."""
    from wechat_mcp.db.shards import md5_table
    from wechat_mcp.mcp.server import create_mcp_server

    reader = _setup_multi_shard_db(tmp_path)
    tbl = md5_table("room1@chatroom")
    quoted_xml = (
        "<msg><appmsg><title>Sounds good!</title><type>57</type>"
        "<refermsg><type>1</type><svrid>103</svrid>"
        "<fromusr>wxid_bob0002</fromusr><displayname>Bob Eng</displayname>"
        "<content>Deploy secret [图片 800x600]</content>"
        "</refermsg></appmsg></msg>"
    )
    with contextlib.closing(sqlite3.connect(reader.msg_dir / "message_0.db")) as db, db:
        db.execute(
            f'INSERT INTO "{tbl}" VALUES(199, 199, 49, 199, 1, 2500, 2, "", ?, NULL, 0, 0);',
            (quoted_xml,),
        )
        db.commit()
    reader.refresh()

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    server = create_mcp_server(reader=reader)

    def _assert_clean_reply(msg: dict, *, compact: bool) -> None:
        assert msg["sender"] == "Alice PM"
        assert msg.get("sender_wxid") == "wxid_alice01"
        assert "quoted" not in msg
        assert "Sounds good!" in msg["content"]
        assert "Bob Eng" not in msg["content"]
        assert "Deploy secret" not in msg["content"]
        assert "wxid_bob0002" not in msg["content"]
        if compact:
            assert "800x600" not in msg["content"]
            assert "[回复 已隐藏]" in msg["content"]
        else:
            assert "<refermsg/>" in msg["content"]

    msgs_compact = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "compact": True, "order": "desc", "limit": 10},
    )
    assert all(
        m.get("sender_wxid") != "wxid_bob0002" and m.get("sender") != "Bob Eng"
        for m in msgs_compact["messages"]
    )
    reply_compact = next(m for m in msgs_compact["messages"] if m["server_id"] == 199)
    _assert_clean_reply(reply_compact, compact=True)

    msgs_raw = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "compact": False, "order": "desc", "limit": 10},
    )
    reply_raw = next(m for m in msgs_raw["messages"] if m["server_id"] == 199)
    _assert_clean_reply(reply_raw, compact=False)

    ctx_res = server.call_tool_sync(
        "wechat_core_context",
        {"session": "room1@chatroom", "server_id": 199, "before": 2, "after": 0, "compact": True},
    )
    assert all(
        m.get("sender_wxid") != "wxid_bob0002" and m.get("sender") != "Bob Eng"
        for m in ctx_res["messages"]
    )
    reply_ctx = next(m for m in ctx_res["messages"] if m["server_id"] == 199)
    _assert_clean_reply(reply_ctx, compact=True)

    unread_res = server.call_tool_sync(
        "wechat_core_unread",
        {"preview_messages": 5, "compact": True},
    )
    assert all(c["username"] != "wxid_bob0002" for c in unread_res["unread_sessions"])
    room_unread = next(c for c in unread_res["unread_sessions"] if c["username"] == "room1@chatroom")
    reply_unread = next(m for m in room_unread["recent_messages"] if m["server_id"] == 199)
    _assert_clean_reply(reply_unread, compact=True)

    search_res = server.call_tool_sync(
        "wechat_core_search",
        {"query": "Sounds good", "session": "room1@chatroom", "compact": True},
    )
    reply_search = next(m for m in search_res["results"] if m["server_id"] == 199)
    _assert_clean_reply(reply_search, compact=True)
    if "snippet" in reply_search:
        assert "Bob Eng" not in reply_search["snippet"]
        assert "Deploy secret" not in reply_search["snippet"]

    search_all_res = server.call_tool_sync(
        "wechat_core_search_all",
        {"query": "Sounds good", "compact": True},
    )
    reply_all = next(m for m in search_all_res["results"] if m["server_id"] == 199)
    _assert_clean_reply(reply_all, compact=True)

    reader.shards.close()


def test_p2_mcp_privacy_ordering_and_pagination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact has_more on sessions, desc max_chars keeping newest head, and excluded sender empty page."""
    from wechat_mcp.mcp.server import create_mcp_server

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)

    reader = _setup_multi_shard_db(tmp_path)
    server = create_mcp_server(reader=reader)

    # P2 #9: exact limit matching total SessionTable count returns has_more=False
    sessions_exact = server.call_tool_sync("wechat_core_sessions", {"limit": 4})
    assert len(sessions_exact["sessions"]) == 4
    assert sessions_exact["total"] == 4
    assert sessions_exact["has_more"] is False

    sessions_partial = server.call_tool_sync("wechat_core_sessions", {"limit": 3})
    assert len(sessions_partial["sessions"]) == 3
    assert sessions_partial["total"] == 3
    assert sessions_partial["has_more"] is True

    # P2 #6: order="desc" with tight max_chars keeps newest message at index 0 (server_id=106)
    desc_budget = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "order": "desc", "compact": True, "max_chars": 250},
    )
    assert desc_budget["truncated"] is True
    assert desc_budget["messages"][0]["server_id"] == 106

    # P2 #2: excluded sender filter returns zero messages and has_more=False without leaking count
    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    bob_res = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "sender": "Bob Eng"},
    )
    assert bob_res["messages"] == []
    assert bob_res["count"] == 0
    assert bob_res["total"] == 0
    assert bob_res["has_more"] is False

    reader.shards.close()


def test_p2_cli_find_privacy_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI `find` must exclude privacy-excluded senders across chat_hits, favorites, and index_hits."""
    import json

    from click.testing import CliRunner

    from wechat_mcp.cli import main
    from wechat_mcp.db.favorites import FavoritesReader
    from wechat_mcp.db.multimodal_index import MultimodalIndex
    from wechat_mcp.db.shards import md5_table

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_GROUPS", raising=False)
    monkeypatch.delenv("WECHAT_EXCLUDED_TAGS", raising=False)

    reader = _setup_multi_shard_db(tmp_path)
    room_tbl = md5_table("room1@chatroom")
    with contextlib.closing(sqlite3.connect(reader.msg_dir / "message_0.db")) as db, db:
        db.execute(
            f'INSERT INTO "{room_tbl}" VALUES(201, 201, 1, 201, 1, 2200, 2, "", "DeployPlan approved by Alice", NULL, 0, 0);'
        )
        db.execute(
            f'INSERT INTO "{room_tbl}" VALUES(202, 202, 1, 202, 2, 2205, 2, "", "DeployPlan secret from Bob", NULL, 0, 0);'
        )
        db.commit()
    reader.refresh()

    fav_dir = reader.db_dir / "favorite"
    fav_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(fav_dir / "favorite.db")) as fdb, fdb:
        fdb.execute(
            "CREATE TABLE fav_db_item(local_id INT, server_id INT, type INT, update_time INT, fromusr TEXT, realchatname TEXT, source_id TEXT, content TEXT);"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(1, 501, 1, 2210, 'wxid_alice01', 'wxid_alice01', 's1', '<favitem><title>DeployPlan Alice Fav</title></favitem>');"
        )
        fdb.execute(
            "INSERT INTO fav_db_item VALUES(2, 502, 1, 2215, 'wxid_bob0002', 'wxid_bob0002', 's2', '<favitem><title>DeployPlan Bob Fav</title></favitem>');"
        )
        fdb.commit()

    idx = MultimodalIndex(reader.db_dir)
    idx.index_chats(reader)
    idx.index_favorites(FavoritesReader(reader.db_dir, reader=reader))

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    res = CliRunner().invoke(
        main,
        ["find", "DeployPlan", "--db-dir", str(reader.db_dir), "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)

    assert len(data["chats"]) == 1
    assert data["chats"][0]["sender"] == "Alice PM"
    assert data["chats"][0].get("sender_wxid") == "wxid_alice01"
    assert len(data["favorites"]) == 1
    assert data["favorites"][0]["from_user"] == "wxid_alice01"
    assert len(data["index"]) >= 1
    assert all("Bob" not in (h.get("text", "") + h.get("title", "")) for h in data["index"])

    reader.shards.close()


def test_p2_search_minimal_mock_without_offset_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Minimal readers without offset kwarg still paginate page 2 cleanly across core search tools."""
    from wechat_mcp.mcp.server import create_mcp_server

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)

    class _MinimalSearchReader:
        def search_messages(self, query: str, limit: int = 20, session: str = ""):
            rows = [
                {
                    "server_id": i,
                    "session": session or f"u{i}",
                    "sender": f"u{i}",
                    "content": f"{query} #{i}",
                    "timestamp": 1700 + i,
                }
                for i in range(1, 6)
            ]
            return rows[:limit]

        def list_chats(self, limit: int = 100, offset: int = 0):
            return []

    server = create_mcp_server(reader=_MinimalSearchReader())

    r_sess = server.call_tool_sync(
        "wechat_core_search",
        {"query": "hello", "session": "room_x@chatroom", "cursor": "cursor_1", "limit": 2},
    )
    assert [m["server_id"] for m in r_sess["results"]] == [2, 3]
    assert r_sess["has_more"] is True
    assert r_sess["next_cursor"] == "cursor_3"

    r_all = server.call_tool_sync(
        "wechat_core_search_all",
        {"query": "hello", "cursor": "cursor_1", "limit": 2},
    )
    assert [m["server_id"] for m in r_all["results"]] == [2, 3]
    assert r_all["has_more"] is True
    assert r_all["next_cursor"] == "cursor_3"


def test_p2_favorites_name_fallback_exclusion_and_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Favorites exclude matches via display-name fallback when from_user is empty and keep underlying total when unfiltered."""
    from wechat_mcp.mcp.server import create_mcp_server

    reader = _setup_multi_shard_db(tmp_path)

    class _FakeFavoritesReader:
        def __init__(self, *args, **kwargs):
            self._items = [
                {
                    "local_id": 1,
                    "type": 1,
                    "title": "Secret Bob Plan",
                    "from_user": "",
                    "from_name": "Bob Eng",
                    "chat": "",
                    "chat_name": "",
                    "tags": [],
                },
                {
                    "local_id": 2,
                    "type": 1,
                    "title": "Alice Public Note",
                    "from_user": "wxid_alice01",
                    "from_name": "Alice PM",
                    "chat": "wxid_alice01",
                    "chat_name": "Alice PM",
                    "tags": [],
                },
            ]

        def available(self) -> bool:
            return True

        def list_favorites(self, **kwargs):
            off = int(kwargs.get("offset", 0) or 0)
            lim = int(kwargs.get("limit", 50) or 50)
            return {
                "available": True,
                "favorites": self._items[off : off + lim],
                "total": 5,
            }

        def search_favorites(self, query: str, **kwargs):
            return self.list_favorites(**kwargs)

    monkeypatch.setattr("wechat_mcp.mcp.server.FavoritesReader", _FakeFavoritesReader)
    server = create_mcp_server(reader=reader)

    monkeypatch.delenv("WECHAT_EXCLUDED_CONTACTS", raising=False)
    unfiltered = server.call_tool_sync("wechat_core_favorites", {"limit": 1})
    assert unfiltered["count"] == 1
    assert unfiltered["total"] == 5

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    filtered = server.call_tool_sync("wechat_core_favorites", {"limit": 10})
    assert [f["local_id"] for f in filtered["favorites"]] == [2]
    assert filtered["count"] == 1

    reader.shards.close()


def test_r2_p1_timeline_excludes_sender_and_scrubs_quoted_refermsg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-A: wechat_core_timeline hides excluded group senders and scrubs excluded <refermsg> blocks."""
    from wechat_mcp.db.shards import md5_table
    from wechat_mcp.mcp.server import create_mcp_server

    reader = _setup_multi_shard_db(tmp_path)
    room_tbl = md5_table("room1@chatroom")
    quoted_xml = (
        "wxid_alice01:\n"
        "<msg><appmsg><title>Timeline reply</title><type>57</type>"
        "<refermsg><type>1</type><svrid>103</svrid>"
        "<fromusr>wxid_bob0002</fromusr><displayname>Bob Eng</displayname>"
        "<content>Bob timeline secret quote</content>"
        "</refermsg></appmsg></msg>"
    )
    with contextlib.closing(sqlite3.connect(reader.msg_dir / "message_0.db")) as db, db:
        db.execute(
            f'INSERT INTO "{room_tbl}" VALUES(299, 299, 49, 299, 1, 2600, 2, "", ?, NULL, 0, 0);',
            (quoted_xml,),
        )
        db.commit()
    reader.refresh()

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    server = create_mcp_server(reader=reader)

    tl = server.call_tool_sync("wechat_core_timeline", {"limit": 20})
    assert all(
        m.get("sender_wxid") != "wxid_bob0002" and m.get("sender") != "Bob Eng"
        for m in tl["messages"]
    )
    m299 = next(m for m in tl["messages"] if m["server_id"] == 299)
    assert "<refermsg/>" in m299["content"]
    assert "Bob Eng" not in m299["content"]
    assert "Bob timeline secret quote" not in m299["content"]
    assert "wxid_bob0002" not in m299["content"]
    assert "Timeline reply" in m299["content"]

    tl_oracle = server.call_tool_sync(
        "wechat_core_timeline",
        {"query": "Bob timeline secret quote", "limit": 20},
    )
    assert tl_oracle["messages"] == []

    reader.shards.close()


def test_r2_p1_dossier_scrubs_quoted_dms_and_recalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-C & P2-E: wechat_core_dossier (json/markdown/resource) scrubs excluded quoted content and local media_path."""
    import asyncio
    import json

    from wechat_mcp.db.shards import md5_table
    from wechat_mcp.mcp.server import create_mcp_server
    from wechat_mcp.watcher.recall import RecallArchive

    reader = _setup_multi_shard_db(tmp_path)
    alice_tbl = md5_table("wxid_alice01")
    dm_xml = (
        "<msg><appmsg><title>Alice DM reply</title><type>57</type>"
        "<refermsg><type>1</type><svrid>888</svrid>"
        "<fromusr>wxid_bob0002</fromusr><displayname>Bob Eng</displayname>"
        "<content>Bob dossier secret quote</content>"
        "</refermsg></appmsg></msg>"
    )
    with contextlib.closing(sqlite3.connect(reader.msg_dir / "message_0.db")) as db, db:
        db.execute(
            f'INSERT INTO "{alice_tbl}" VALUES(501, 501, 49, 501, 1, 2500, 2, "", ?, NULL, 0, 0);',
            (dm_xml,),
        )
        db.commit()
    reader.refresh()

    class _RecallSeedReader:
        def __init__(self) -> None:
            self.msgs = [
                {
                    "server_id": 701,
                    "sender": "Alice PM",
                    "sender_wxid": "wxid_alice01",
                    "content": (
                        "<msg><appmsg><title>Withdrawn ok</title><type>57</type>"
                        "<refermsg><type>1</type><svrid>700</svrid>"
                        "<fromusr>wxid_bob0002</fromusr><displayname>Bob Eng</displayname>"
                        "<content>Bob recall secret</content>"
                        "</refermsg></appmsg></msg>"
                    ),
                    "create_time": 2510,
                    "type": 49,
                    "media_path": "/Users/mock/WeChat/secret.jpg",
                }
            ]

        def get_messages(self, session: str, limit: int = 1000, offset: int = 0):
            return {"messages": self.msgs, "count": len(self.msgs)}

    seed_reader = _RecallSeedReader()
    archive = RecallArchive(reader.db_dir, reader=seed_reader)
    archive.index_current_messages("wxid_alice01")
    seed_reader.msgs = [
        {"server_id": 702, "sender": "Alice PM", "content": "new msg", "create_time": 2520, "type": 1}
    ]
    assert len(archive.scan("wxid_alice01")) == 1

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    server = create_mcp_server(reader=reader, recall_archive=archive)

    res_json = server.call_tool_sync(
        "wechat_core_dossier", {"contact": "wxid_alice01", "format": "json", "days": 0}
    )
    assert res_json["found"] is True
    dm_joined = "\n".join(str(m.get("content") or "") for m in res_json["direct_messages"])
    assert "Alice DM reply" in dm_joined
    assert "Bob dossier secret quote" not in dm_joined
    assert "Bob Eng" not in dm_joined
    assert "wxid_bob0002" not in dm_joined
    assert len(res_json["recalls"]) == 1
    rec0 = res_json["recalls"][0]
    assert rec0["media_path"] is None
    assert "Withdrawn ok" in rec0["content"]
    assert "Bob recall secret" not in rec0["content"]
    assert "Bob Eng" not in rec0["content"]
    assert "wxid_bob0002" not in rec0["content"]

    res_md = server.call_tool_sync(
        "wechat_core_dossier", {"contact": "wxid_alice01", "format": "markdown", "days": 0}
    )
    md_text = res_md["markdown"]
    assert "Alice DM reply" in md_text
    assert "Withdrawn ok" in md_text
    assert "Bob dossier secret quote" not in md_text
    assert "Bob recall secret" not in md_text
    assert "Bob Eng" not in md_text

    async def _read_res():
        items = await server.read_resource("wechat-core://dossier/wxid_alice01")
        return json.loads(items[0].content)

    res_uri = asyncio.run(_read_res())
    assert len(res_uri["recalls"]) == 1
    assert res_uri["recalls"][0]["media_path"] is None
    assert "Bob recall secret" not in res_uri["recalls"][0]["content"]
    assert "Bob dossier secret quote" not in "\n".join(
        str(m.get("content") or "") for m in res_uri["direct_messages"]
    )

    reader.shards.close()


def test_r2_p1_compact_quote_no_displayname_and_snippet_truncate_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-D & P1-E: Quote without <displayname> and truncated long-quote search snippets never leak excluded content."""
    from wechat_mcp.db.shards import md5_table
    from wechat_mcp.mcp.server import create_mcp_server

    reader = _setup_multi_shard_db(tmp_path)
    room_tbl = md5_table("room1@chatroom")
    anon_quote_xml = (
        "<msg><appmsg><title>Reply body</title><type>57</type>"
        "<refermsg><type>1</type><svrid>103</svrid>"
        "<fromusr>wxid_bob0002</fromusr>"
        "<content>Bob secret no displayname</content>"
        "</refermsg></appmsg></msg>"
    )
    long_body = "LONGSECRET_START " + ("Q" * 130) + " LONGSECRET_END"
    long_quote_xml = (
        "<msg><appmsg><title>After long quote NEEDLE_IN_BODY tail</title><type>57</type>"
        "<refermsg><type>1</type><svrid>105</svrid>"
        "<fromusr>wxid_bob0002</fromusr><displayname>Bob Eng</displayname>"
        f"<content>{long_body}</content>"
        "</refermsg></appmsg></msg>"
    )
    with contextlib.closing(sqlite3.connect(reader.msg_dir / "message_0.db")) as db, db:
        db.execute(
            f'INSERT INTO "{room_tbl}" VALUES(601, 601, 49, 601, 1, 2600, 2, "", ?, NULL, 0, 0);',
            (anon_quote_xml,),
        )
        db.execute(
            f'INSERT INTO "{room_tbl}" VALUES(602, 602, 49, 602, 1, 2610, 2, "", ?, NULL, 0, 0);',
            (long_quote_xml,),
        )
        db.commit()
    reader.refresh()

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    server = create_mcp_server(reader=reader)

    def _assert_anon_clean(m: dict) -> None:
        assert "quoted" not in m
        assert "[回复 已隐藏]" in m["content"]
        assert "Reply body" in m["content"]
        assert "Bob secret no displayname" not in m["content"]
        assert "wxid_bob0002" not in m["content"]

    m_res = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "order": "desc", "limit": 5, "compact": True},
    )
    _assert_anon_clean(next(m for m in m_res["messages"] if m["server_id"] == 601))

    c_res = server.call_tool_sync(
        "wechat_core_context",
        {"session": "room1@chatroom", "server_id": 601, "before": 0, "after": 0, "compact": True},
    )
    _assert_anon_clean(c_res["messages"][0])

    u_res = server.call_tool_sync("wechat_core_unread", {"preview_messages": 5, "compact": True})
    u_room = next(s for s in u_res["unread_sessions"] if s["username"] == "room1@chatroom")
    _assert_anon_clean(next(m for m in u_room["recent_messages"] if m["server_id"] == 601))

    for tool, extra in (
        ("wechat_core_search", {"session": "room1@chatroom"}),
        ("wechat_core_search_all", {}),
    ):
        r_anon = server.call_tool_sync(tool, {"query": "Reply body", "compact": True, **extra})
        _assert_anon_clean(next(m for m in r_anon["results"] if m["server_id"] == 601))

        r_needle = server.call_tool_sync(tool, {"query": "NEEDLE_IN_BODY", "compact": True, **extra})
        hit = next(m for m in r_needle["results"] if m["server_id"] == 602)
        assert "[回复 已隐藏]" in hit["content"]
        assert "LONGSECRET_START" not in hit["content"]
        assert "LONGSECRET_START" not in hit.get("snippet", "")
        assert "LONGSECRET_END" not in hit.get("snippet", "")
        assert "NEEDLE_IN_BODY" in hit.get("snippet", "")

        # Oracle check: query appearing solely in excluded quote must return empty
        r_oracle = server.call_tool_sync(tool, {"query": "LONGSECRET_START", "compact": True, **extra})
        assert r_oracle["results"] == []

    reader.shards.close()


def test_r2_p2_search_minimal_filters_messages_total_and_session_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-A, P2-B, P2-C, P2-F: minimal reader filter/offset pagination, exact visible total, and session summary scrubbing."""
    from wechat_mcp.mcp.server import create_mcp_server

    # 1. P2-A & P2-B: reader supports sender & compact, but NOT offset
    class _MinimalSenderReader:
        def search_messages(
            self,
            query: str,
            limit: int = 20,
            session: str = "",
            sender: str | None = None,
            compact: bool = False,
        ):
            rows = []
            for i in range(1, 31):
                s_name = "Alice PM" if i % 2 == 1 else "Bob Eng"
                s_wxid = "wxid_alice01" if i % 2 == 1 else "wxid_bob0002"
                if sender and sender.lower() not in s_name.lower():
                    continue
                rows.append(
                    {
                        "server_id": i,
                        "session": session or "room_x@chatroom",
                        "sender": s_name,
                        "sender_wxid": s_wxid,
                        "content": f"{query} #{i}",
                        "timestamp": 1700 + i,
                    }
                )
            return rows[:limit]

        def list_chats(self, limit: int = 100, offset: int = 0):
            return []

    monkeypatch.setenv("WECHAT_EXCLUDED_CONTACTS", "wxid_bob0002")
    min_server = create_mcp_server(reader=_MinimalSenderReader())
    p2 = min_server.call_tool_sync(
        "wechat_core_search",
        {
            "query": "hello",
            "session": "room_x@chatroom",
            "sender": "Alice",
            "cursor": "cursor_10",
            "limit": 3,
        },
    )
    assert len(p2["results"]) == 3
    assert all(m["sender"] == "Alice PM" for m in p2["results"])
    assert p2["results"][0]["server_id"] == 21
    assert p2["has_more"] is True

    # 2. P2-C & P2-F on real multi-shard DB
    reader = _setup_multi_shard_db(tmp_path)
    with contextlib.closing(sqlite3.connect(reader.session_db)) as sdb, sdb:
        sdb.execute(
            "UPDATE SessionTable SET summary = ?, last_msg_sender = ? WHERE username = ?;",
            ("Bob Eng: Bob secret preview", "wxid_bob0002", "room1@chatroom"),
        )
        sdb.commit()
    reader.refresh()

    server = create_mcp_server(reader=reader)
    msg_res = server.call_tool_sync(
        "wechat_core_messages",
        {"session": "room1@chatroom", "limit": 2, "latest": True},
    )
    assert len(msg_res["messages"]) == 2
    assert msg_res["total"] == 4
    assert msg_res["has_more"] is True
    assert "total_is_exact" not in msg_res

    sess_res = server.call_tool_sync("wechat_core_sessions", {"limit": 10})
    room_sess = next(s for s in sess_res["sessions"] if s["username"] == "room1@chatroom")
    assert room_sess["summary"] == "[已隐藏]"
    assert room_sess["last_msg_sender"] == ""

    unread_res = server.call_tool_sync("wechat_core_unread", {"preview_messages": 2})
    room_unread = next(s for s in unread_res["unread_sessions"] if s["username"] == "room1@chatroom")
    assert room_unread["summary"] == "[已隐藏]"
    assert room_unread["last_msg_sender"] == ""

    reader.shards.close()




