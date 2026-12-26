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

"""Tests for biz_message_*.db mounting, sync classification, search, and mmreader formatting."""
from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3

from wechat_mcp.config import WeChatConfig
from wechat_mcp.crypto.sync import DatabaseCatalog, DatabaseCategory, SyncManager
from wechat_mcp.db.message_format import format_message_for_agent
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.db.shards import ShardManager, md5_table


_PAY_TEMPLATE_XML = """<msg>
<appmsg appid="" sdkver="0">
  <title>微信支付凭证</title>
  <des>付款金额￥18.50</des>
  <type>5</type>
  <url>https://payapp.weixin.qq.com/receipt?token=SECRET_TOK</url>
  <mmreader>
    <template_header>
      <title>微信支付凭证</title>
      <display_name>微信支付</display_name>
      <first_data>已支付成功</first_data>
      <pub_time>1733300000</pub_time>
    </template_header>
    <template_detail>
      <line_content>
        <topline>
          <key><word>付款金额</word></key>
          <value><word>￥18.50</word></value>
        </topline>
        <lines>
          <line>
            <key><word>付款方式</word></key>
            <value><word>零钱</word></value>
          </line>
          <line>
            <key><word>收款方</word></key>
            <value><word>校园图文打印中心</word></value>
          </line>
          <line>
            <key><word>交易状态</word></key>
            <value><word>支付成功，对方已收款</word></value>
          </line>
        </lines>
      </line_content>
      <opitems>
        <opitem>
          <word>查看账单详情</word>
          <hint_word>含电子小票</hint_word>
          <url>https://pay.weixin.qq.com/bill?id=123&amp;authkey=HIDE_ME</url>
          <weapp_username>gh_demo_mini@app</weapp_username>
          <weapp_path>pages/bill/detail?secret=drop_me</weapp_path>
        </opitem>
      </opitems>
    </template_detail>
  </mmreader>
</appmsg>
</msg>"""


_MULTI_ARTICLE_XML = """<msg>
<appmsg appid="" sdkver="0">
  <title>周报推送第一篇</title>
  <type>5</type>
  <mmreader>
    <category type="20" count="3">
      <item>
        <title>周报推送第一篇</title>
        <url>https://mp.weixin.qq.com/s?__biz=MzA1&amp;mid=100&amp;idx=1&amp;sn=abc&amp;chksm=DROP&amp;pass_ticket=SECRET</url>
        <digest>第一篇摘要</digest>
        <author>编辑甲</author>
        <pub_time>1733300100</pub_time>
      </item>
      <item>
        <title>深度技术解析第二篇</title>
        <url>https://mp.weixin.qq.com/s?__biz=MzA1&amp;mid=100&amp;idx=2&amp;sn=def&amp;chksm=DROP2</url>
        <digest>第二篇摘要</digest>
      </item>
      <item>
        <title>活动预告第三篇</title>
        <url>https://example.org/events?id=7&amp;token=LEAK</url>
      </item>
    </category>
  </mmreader>
</appmsg>
</msg>"""


def _build_biz_env(tmp_path: Path) -> Path:
    db_root = tmp_path / "decrypted"
    msg_dir = db_root / "message"
    contact_dir = db_root / "contact"
    session_dir = db_root / "session"
    msg_dir.mkdir(parents=True)
    contact_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as db, db:
        db.execute(
            "CREATE TABLE contact(id INTEGER PRIMARY KEY, username TEXT UNIQUE, alias TEXT, remark TEXT, nick_name TEXT);"
        )
        db.execute("INSERT INTO contact VALUES(1, 'wxid_alice', '', '', 'Alice');")
        db.execute("INSERT INTO contact VALUES(2, 'gh_pay_demo', 'wxpay', '', '微信支付');")
        db.execute("INSERT INTO contact VALUES(3, 'gh_news_demo', '', '', '技术周报');")
        db.commit()

    with contextlib.closing(sqlite3.connect(session_dir / "session.db")) as db, db:
        db.execute(
            "CREATE TABLE SessionTable(username TEXT PRIMARY KEY, type INTEGER, unread_count INTEGER, summary TEXT, last_timestamp INTEGER, last_msg_sender TEXT);"
        )
        db.execute("INSERT INTO SessionTable VALUES('wxid_alice', 1, 0, 'hi', 1733300200, 'wxid_alice');")
        db.execute("INSERT INTO SessionTable VALUES('gh_pay_demo', 0, 0, '微信支付凭证', 1733300000, 'gh_pay_demo');")
        db.commit()

    t_alice = md5_table("wxid_alice")
    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INTEGER);")
        db.execute("INSERT INTO TimeStamp VALUES(1733300200);")
        db.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        db.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(1, 'wxid_alice', 0);")
        db.execute(
            f"""
            CREATE TABLE "{t_alice}"(
                local_id INTEGER PRIMARY KEY AUTOINCREMENT, server_id INTEGER, local_type INTEGER,
                sort_seq INTEGER, real_sender_id INTEGER, create_time INTEGER, status INTEGER,
                source TEXT, message_content TEXT, compress_content TEXT,
                WCDB_CT_message_content INTEGER, WCDB_CT_source INTEGER
            );
            """
        )
        db.execute(
            f'INSERT INTO "{t_alice}" VALUES(1, 1001, 1, 1, 1, 1733300200, 2, "", "普通聊天消息", NULL, 0, 0);'
        )
        db.commit()

    t_pay = md5_table("gh_pay_demo")
    t_news = md5_table("gh_news_demo")
    with contextlib.closing(sqlite3.connect(msg_dir / "biz_message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INTEGER);")
        db.execute("INSERT INTO TimeStamp VALUES(1733300100);")
        db.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INTEGER);")
        db.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(1, 'gh_pay_demo', 0);")
        db.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(2, 'gh_news_demo', 0);")
        for tbl in (t_pay, t_news):
            db.execute(
                f"""
                CREATE TABLE "{tbl}"(
                    local_id INTEGER PRIMARY KEY AUTOINCREMENT, server_id INTEGER, local_type INTEGER,
                    sort_seq INTEGER, real_sender_id INTEGER, create_time INTEGER, status INTEGER,
                    source TEXT, message_content TEXT, compress_content TEXT,
                    WCDB_CT_message_content INTEGER, WCDB_CT_source INTEGER
                );
                """
            )
        lt_link = (5 << 32) | 49
        db.execute(
            f'INSERT INTO "{t_pay}" VALUES(1, 2001, ?, 1, 1, 1733300000, 2, "", ?, NULL, 0, 0);',
            (lt_link, _PAY_TEMPLATE_XML),
        )
        db.execute(
            f'INSERT INTO "{t_news}" VALUES(1, 3001, ?, 1, 2, 1733300100, 2, "", ?, NULL, 0, 0);',
            (lt_link, _MULTI_ARTICLE_XML),
        )
        db.commit()

    return db_root


def test_biz_shard_discovery_labels_and_sender_resolution(tmp_path: Path):
    db_root = _build_biz_env(tmp_path)
    sm = ShardManager(db_root / "message")
    try:
        discovered = [p.name for p in sm.discover_shards()]
        assert discovered == ["message_0.db", "biz_message_0.db"]
        assert sm.attached_labels() == ["main", "biz_0"]
    finally:
        sm.close()

    with HistoryReader(db_root) as reader:
        pay_msgs = reader.get_messages("gh_pay_demo", compact=True)
        assert pay_msgs["count"] == 1
        m = pay_msgs["messages"][0]
        assert m["shard"] == "biz_0"
        assert m["sender_wxid"] == "gh_pay_demo"
        assert m["sender"] == "微信支付"
        assert m["content_kind"] == "template_card"
        assert "校园图文打印中心" in m["content"]
        assert "￥18.50" in m["content"]
        tf = m["template_fields"]
        assert tf["fields"]["付款金额"] == "￥18.50"
        assert tf["fields"]["收款方"] == "校园图文打印中心"
        assert tf["fields"]["付款方式"] == "零钱"
        assert tf["actions"][0]["word"] == "查看账单详情"
        assert "HIDE_ME" not in tf["actions"][0]["url"]
        assert "drop_me" not in tf["actions"][0]["weapp_path"]

        # Global search scans biz_message_0.db even for service accounts not in SessionTable
        hits_pay = reader.search_messages("校园图文打印中心", compact=True)
        assert len(hits_pay) == 1
        assert hits_pay[0]["session"] == "gh_pay_demo"
        assert hits_pay[0]["chat_name"] == "微信支付"
        assert hits_pay[0]["shard"] == "biz_0"

        hits_news = reader.search_messages("深度技术解析第二篇", compact=True)
        assert len(hits_news) == 1
        assert hits_news[0]["session"] == "gh_news_demo"
        assert hits_news[0]["chat_name"] == "技术周报"
        assert hits_news[0]["content_kind"] == "article_list"
        assert len(hits_news[0]["articles"]) == 3


def test_format_mmreader_template_and_multi_article():
    tpl = format_message_for_agent(_PAY_TEMPLATE_XML, 49, 5)
    assert tpl["kind"] == "template_card"
    assert tpl["title"] == "微信支付凭证"
    assert tpl["template_fields"]["header"]["display_name"] == "微信支付"
    assert tpl["template_fields"]["topline"] == {"key": "付款金额", "value": "￥18.50"}
    assert len(tpl["template_fields"]["lines"]) == 3
    assert "SECRET_TOK" not in tpl.get("url", "")
    assert "HIDE_ME" not in str(tpl)

    arts = format_message_for_agent(_MULTI_ARTICLE_XML, 49, 5)
    assert arts["kind"] == "article_list"
    assert len(arts["articles"]) == 3
    assert arts["articles"][0]["title"] == "周报推送第一篇"
    assert "pass_ticket" not in arts["articles"][0]["url"]
    assert "chksm" not in arts["articles"][0]["url"]
    assert "__biz=MzA1" in arts["articles"][0]["url"]
    assert arts["articles"][1]["title"] == "深度技术解析第二篇"
    assert "token=LEAK" not in arts["articles"][2]["url"]
    assert "深度技术解析第二篇" in arts["text"]
    assert "活动预告第三篇" in arts["text"]


def test_sync_classifies_biz_message_as_core_message(tmp_path: Path):
    db_dir = tmp_path / "db_storage"
    msg_dir = db_dir / "message"
    msg_dir.mkdir(parents=True)
    for name in ("message_0.db", "biz_message_0.db", "media_0.db", "message_fts.db"):
        with contextlib.closing(sqlite3.connect(msg_dir / name)) as c:
            c.execute("CREATE TABLE t(x INT);")
            c.commit()

    entries = DatabaseCatalog(db_dir).scan()
    assert entries["message/message_0.db"].category == DatabaseCategory.CORE_MESSAGE
    assert entries["message/biz_message_0.db"].category == DatabaseCategory.CORE_MESSAGE
    assert entries["message/media_0.db"].category == DatabaseCategory.MEDIA
    assert entries["message/message_fts.db"].category == DatabaseCategory.AUXILIARY

    cfg = WeChatConfig(
        wechat_base_dir=tmp_path,
        db_dir=db_dir,
        decrypted_dir=tmp_path / "out",
        decoded_image_dir=tmp_path / "decoded",
        runtime_dir=tmp_path / "runtime",
        keys_file=tmp_path / "keys.json",
        wxid="wxid_test_biz",
    )
    mgr = SyncManager(cfg)
    core_entries = mgr._scan_core_entries()
    assert "message/message_0.db" in core_entries
    assert "message/biz_message_0.db" in core_entries
    assert "message/media_0.db" not in core_entries
