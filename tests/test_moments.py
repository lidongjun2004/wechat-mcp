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

"""Tests for the decrypted Moments (朋友圈) reader."""
from __future__ import annotations

import sqlite3
import sys

import pytest

from wechat_mcp.db.moments import MomentsReader

ROW = (
    "<SnsDataItem><TimelineObject>"
    "<id>42</id><username>wxid_alice</username><createTime>1700000000</createTime>"
    "<contentDesc>hello moments</contentDesc>"
    "<location latitude=\"0\" longitude=\"0\"/>"
    "<ContentObject><type>7</type><mediaList><media>"
    "<id>m1</id><type>2</type>"
    "<thumb type=\"1\" token=\"TT\">http://example/thumb</thumb>"
    "<url type=\"1\" md5=\"84b3348d5b91c55145be1733fec7a00c\" key=\"9582828648172248965\" token=\"UT\">http://example/full</url>"
    "</media></mediaList></ContentObject>"
    "</TimelineObject><LocalExtraInfo><tid>42</tid><nickname>Alice</nickname></LocalExtraInfo></SnsDataItem>"
)


def _make_db(tmp_path):
    sns_dir = tmp_path / "sns"
    sns_dir.mkdir(parents=True)
    db = sns_dir / "sns.db"
    connection = sqlite3.connect(db)
    connection.execute(
        "CREATE TABLE SnsTimeLine(tid INTEGER PRIMARY KEY DESC, user_name TEXT, content TEXT, pack_info_buf TEXT)"
    )
    connection.execute(
        "INSERT INTO SnsTimeLine(tid, user_name, content, pack_info_buf) VALUES (?,?,?,?)",
        (42, "wxid_alice", ROW, ""),
    )
    connection.commit()
    connection.close()
    return tmp_path


def test_moments_posts(tmp_path):
    reader = MomentsReader(_make_db(tmp_path))
    result = reader.posts(limit=10)
    assert result["total"] == 1
    post = result["posts"][0]
    assert post["tid"] == 42
    assert post["text"] == "hello moments"
    assert post["nickname"] == "Alice"
    assert post["media"][0]["type"] == "image"
    assert post["media"][0]["url"] == "http://example/full"


def test_moments_search_and_filter(tmp_path):
    reader = MomentsReader(_make_db(tmp_path))
    assert reader.search("moments")["matches"] == 1
    assert reader.search("nope")["matches"] == 0
    assert reader.search("alice")["matches"] == 1
    assert reader.posts(user="wxid_alice")["total"] == 1
    assert reader.posts(user="wxid_bob")["total"] == 0


def test_moments_missing_db(tmp_path):
    result = MomentsReader(tmp_path / "missing").posts(limit=5)
    assert result["total"] == 0
    assert result["posts"] == []


def test_moments_media_metadata(tmp_path):
    reader = MomentsReader(_make_db(tmp_path))
    media = reader.posts(limit=1)["posts"][0]["media"][0]
    assert media["id"] == "m1"
    assert media["md5"] == "84b3348d5b91c55145be1733fec7a00c"


def test_export_image_writes_jpeg(tmp_path, monkeypatch):
    reader = MomentsReader(_make_db(tmp_path))
    monkeypatch.setattr(
        MomentsReader, "_fetch", staticmethod(lambda url, token=None, timeout=30: b"\xff\xd8\xff\xe0" + b"0" * 64)
    )
    result = reader.export_image(42, output_dir=tmp_path / "out")
    assert result["status"] == "exported"
    assert result["bytes"] > 0
    assert (tmp_path / "out").is_dir()


def test_export_image_decrypts_xor_payload(tmp_path, monkeypatch):
    from wechat_mcp.db import sns_crypto

    plain = b"\xff\xd8\xff\xe0" + bytes(range(256)) * 4
    encrypted = sns_crypto.decrypt(plain, 9582828648172248965)
    reader = MomentsReader(_make_db(tmp_path))
    monkeypatch.setattr(
        MomentsReader, "_fetch", staticmethod(lambda url, token=None, timeout=30: encrypted)
    )
    result = reader.export_image(42, output_dir=tmp_path / "out")
    assert result["status"] == "exported"
    assert result["decrypted"] is True
    assert result["format"] == "jpg"


def test_export_image_reports_encrypted(tmp_path, monkeypatch):
    reader = MomentsReader(_make_db(tmp_path))
    monkeypatch.setattr(
        MomentsReader, "_fetch", staticmethod(lambda url, token=None, timeout=30: b"\x00" * 128)
    )
    result = reader.export_image(42, output_dir=tmp_path / "out")
    assert result["status"] == "encrypted"
    assert "decrypted" in result["note"]


def test_cache_media_missing_container(tmp_path):
    reader = MomentsReader(tmp_path, container_dir=tmp_path / "nocontainer")
    assert reader.cache_media() == []


def test_export_image_sanitizes_media_id_and_sets_private_mode(tmp_path, monkeypatch):
    reader = MomentsReader(_make_db(tmp_path))
    monkeypatch.setattr(
        MomentsReader, "_fetch", staticmethod(lambda url, token=None, timeout=30: b"\xff\xd8\xff\xe0" + b"0" * 64)
    )
    out_dir = tmp_path / "out"
    result = reader.export_image(42, media_id="../../etc/passwd", output_dir=out_dir)
    assert result["status"] == "exported"
    exported = out_dir / "moment_42_m1.jpg"
    assert exported.is_file()
    if sys.platform != "win32":
        assert (exported.stat().st_mode & 0o777) == 0o600


def test_moments_posts_strip_seeds_and_tokens_and_skip_malformed_rows(tmp_path):
    base = _make_db(tmp_path)
    bad_xml = (
        "<SnsDataItem><TimelineObject>"
        "<id>99</id><username>wxid_bob</username><createTime>not-a-number</createTime>"
        "<contentDesc>bad row</contentDesc>"
        "</TimelineObject></SnsDataItem>"
    )
    db = sqlite3.connect(base / "sns" / "sns.db")
    db.execute(
        "INSERT INTO SnsTimeLine(tid, user_name, content, pack_info_buf) VALUES (?,?,?,?)",
        (99, "wxid_bob", bad_xml, ""),
    )
    db.commit()
    db.close()

    reader = MomentsReader(base)
    posts = reader.posts(limit=10)
    assert posts["total"] == 1
    post = posts["posts"][0]
    assert "enc_key" not in post
    assert "token" not in post["media"][0]
    assert "thumb_token" not in post["media"][0]
    assert "key" not in post["media"][0]

    searched = reader.search("moments")
    assert searched["matches"] == 1
    assert "enc_key" not in searched["posts"][0]


def test_moments_fetch_rejects_non_http_and_redacts_error_tokens(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Unsupported Moments media URL scheme"):
        MomentsReader._fetch("file:///etc/passwd")

    reader = MomentsReader(_make_db(tmp_path))

    def boom(url, token=None, timeout=30):
        raise RuntimeError(f"GET {url}?token=secret123 failed")

    monkeypatch.setattr(MomentsReader, "_fetch", staticmethod(boom))
    failed = reader.export_image(42, output_dir=tmp_path / "out")
    assert failed["status"] == "fetch_failed"
    assert "secret123" not in failed["error"]
    assert "token=[REDACTED]" in failed["error"]

def test_moments_rich_metadata_and_search(tmp_path):
    rich_row = (
        "<SnsDataItem><TimelineObject>"
        "<id>99</id><username>wxid_bob</username><createTime>1733300000</createTime>"
        "<contentDesc>周末打卡</contentDesc>"
        '<location latitude="39.98" longitude="116.35" poiName="海淀图书城" city="北京市" country="中国" poiAddress="中关村大街"/>'
        "<ContentObject>"
        "<type>3</type>"
        "<title>深度好文推荐</title>"
        "<description>这是一篇技术回顾</description>"
        "<contentUrl>https://example.org/post?id=42&amp;token=HIDE_ME</contentUrl>"
        "<finderFeed>"
        "<nickname>科技频道</nickname><desc>机器人演示视频</desc><username>v2_demo@finder</username><objectId>obj_123</objectId><feedType>4</feedType>"
        "</finderFeed>"
        "</ContentObject>"
        "</TimelineObject><LocalExtraInfo><tid>99</tid><nickname>Bob</nickname></LocalExtraInfo></SnsDataItem>"
    )
    sns_dir = tmp_path / "sns"
    sns_dir.mkdir(parents=True)
    conn = sqlite3.connect(sns_dir / "sns.db")
    conn.execute("CREATE TABLE SnsTimeLine(tid INTEGER PRIMARY KEY DESC, user_name TEXT, content TEXT, pack_info_buf TEXT)")
    conn.execute("INSERT INTO SnsTimeLine VALUES (99, 'wxid_bob', ?, '')", (rich_row,))
    conn.commit()
    conn.close()

    reader = MomentsReader(tmp_path)
    posts = reader.posts(limit=10)["posts"]
    assert len(posts) == 1
    p = posts[0]
    assert p["title"] == "深度好文推荐"
    assert p["description"] == "这是一篇技术回顾"
    assert p["content_url"] == "https://example.org/post?id=42"
    assert "HIDE_ME" not in p["content_url"]
    assert p["finder_feed"]["nickname"] == "科技频道"
    assert p["finder_feed"]["desc"] == "机器人演示视频"
    assert p["location"]["poi_name"] == "海淀图书城"
    assert p["location"]["city"] == "北京市"

    # Search covers title, POI, and finderFeed
    assert reader.search("海淀图书城")["matches"] == 1
    assert reader.search("机器人演示")["matches"] == 1
    assert reader.search("深度好文")["matches"] == 1


def test_moments_interactions_from_sns_message_tmp3(tmp_path):
    sns_dir = tmp_path / "sns"
    sns_dir.mkdir(parents=True)
    conn = sqlite3.connect(sns_dir / "sns.db")
    conn.execute("CREATE TABLE SnsTimeLine(tid INTEGER PRIMARY KEY DESC, user_name TEXT, content TEXT, pack_info_buf TEXT)")
    conn.execute(
        """
        CREATE TABLE SnsMessage_tmp3(
            local_id INTEGER PRIMARY KEY, create_time INTEGER, type INTEGER, feed_id INTEGER,
            is_unread INTEGER, from_username TEXT, from_nickname TEXT,
            to_username TEXT, to_nickname TEXT, content TEXT,
            serialized_comment_buf BLOB, serialized_ref_buf BLOB,
            comment_id INTEGER, client_id TEXT, comment64_id INTEGER,
            comment_flag INTEGER, del_status INTEGER, is_relative_me INTEGER
        )
        """
    )
    # Protobuf field 8 fallback comment text: tag=(8<<3)|2=0x42
    fallback_text = "赞一个".encode("utf-8")
    proto_buf = bytes([0x42, len(fallback_text)]) + fallback_text
    conn.execute(
        "INSERT INTO SnsMessage_tmp3 VALUES (1, 1733300100, 1, 99, 0, 'wxid_alice', 'Alice', 'wxid_bob', 'Bob', '', X'', X'', 1, 'c1', 0, 0, 0, 1)"
    )
    conn.execute(
        "INSERT INTO SnsMessage_tmp3 VALUES (2, 1733300200, 2, 99, 0, 'wxid_charlie', 'Charlie', 'wxid_bob', 'Bob', '拍得真好', X'', X'', 2, 'c2', 0, 0, 0, 1)"
    )
    conn.execute(
        "INSERT INTO SnsMessage_tmp3 VALUES (3, 1733300300, 2, 99, 0, 'wxid_alice', 'Alice', 'wxid_bob', 'Bob', '', ?, X'', 3, 'c3', 0, 0, 0, 1)",
        (proto_buf,),
    )
    conn.execute(
        "INSERT INTO SnsMessage_tmp3 VALUES (4, 1733300400, 2, 99, 0, 'wxid_alice', 'Alice', 'wxid_bob', 'Bob', 'deleted', X'', X'', 4, 'c4', 0, 0, 1, 1)"
    )
    conn.commit()
    conn.close()

    reader = MomentsReader(tmp_path)
    all_res = reader.interactions(feed_id=99)
    assert all_res["total"] == 3
    assert all_res["interactions"][0]["content"] == "赞一个"
    assert all_res["interactions"][1]["content"] == "拍得真好"
    assert all_res["interactions"][2]["type"] == "like"

    likes_only = reader.interactions(feed_id=99, interaction_type="like")
    assert likes_only["total"] == 1
    comments_only = reader.interactions(feed_id=99, interaction_type="comment")
    assert comments_only["total"] == 2

