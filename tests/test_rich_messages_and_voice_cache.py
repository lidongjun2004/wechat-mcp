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

"""Tests for rich appmsg expansion (19/33/36/62/87/2000/2001) and cached voice transcripts."""
from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3

from wechat_mcp.db.message_format import format_message_for_agent
from wechat_mcp.db.reader import HistoryReader, extract_voice_transcript
from wechat_mcp.db.shards import md5_table


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_len_delim(field_no: int, payload: bytes) -> bytes:
    tag = (field_no << 3) | 2
    return _encode_varint(tag) + _encode_varint(len(payload)) + payload


def _build_voice_packed_info(transcript: str, status: int = 2) -> bytes:
    f1 = _encode_varint((1 << 3) | 0) + _encode_varint(14)
    sub = (
        _encode_varint((1 << 3) | 0)
        + _encode_varint(status)
        + _encode_len_delim(2, transcript.encode("utf-8"))
    )
    f5 = _encode_len_delim(5, sub)
    return f1 + f5


def test_extract_voice_transcript_protobuf():
    blob = _build_voice_packed_info("明天下午三点开会确认方案")
    assert extract_voice_transcript(blob) == "明天下午三点开会确认方案"
    assert extract_voice_transcript(_build_voice_packed_info("", status=0)) is None
    assert extract_voice_transcript(b"") is None
    assert extract_voice_transcript(None) is None
    assert extract_voice_transcript(b"\xff\xff\xff") is None


def test_format_merged_forward_mini_program_transfer_red_packet_announcement_pat():
    # 1. sub=19 merged forward
    mf_xml = """<msg><appmsg><type>19</type><title>群聊的聊天记录</title><des>Alice: 晚上开会</des>
    <recorditem><![CDATA[<recordinfo><datalist>
      <dataitem datatype="1"><sourcename>Alice</sourcename><sourcetime>2026-12-01 10:00</sourcetime><datadesc>记得带打印稿</datadesc></dataitem>
      <dataitem datatype="1"><sourcename>Bob</sourcename><sourcetime>2026-12-01 10:01</sourcetime><datadesc>好的收到</datadesc></dataitem>
    </datalist></recordinfo>]]></recorditem></appmsg></msg>"""
    mf = format_message_for_agent(mf_xml, 49, 19)
    assert mf["kind"] == "merged_forward"
    assert mf["item_count"] == 2
    assert len(mf["forwarded_items"]) == 2
    assert mf["forwarded_items"][0]["text"] == "记得带打印稿"
    assert "记得带打印稿" in mf["text"]

    # 2. sub=2000 transfer
    tr_xml = """<msg><appmsg><type>2000</type><title>微信转账</title>
    <wcpayinfo><paysubtype>3</paysubtype><feedesc>￥88.50</feedesc><pay_memo>证书打印费</pay_memo>
    <transferid>tx_001</transferid><transcationid>tr_002</transcationid></wcpayinfo></appmsg></msg>"""
    tr = format_message_for_agent(tr_xml, 49, 2000)
    assert tr["kind"] == "transfer"
    assert tr["transfer"]["amount"] == "￥88.50"
    assert tr["transfer"]["status"] == "已收款"
    assert tr["transfer"]["memo"] == "证书打印费"
    assert "￥88.50" in tr["text"] and "已收款" in tr["text"]

    # 3. sub=2001 red packet
    rp_xml = """<msg><appmsg><type>2001</type><title>微信红包</title>
    <wcpayinfo><sendertitle>恭喜发财</sendertitle><receivertitle>恭喜发财</receivertitle>
    <receiverdes>领取红包</receiverdes><paymsgid>hb_001</paymsgid></wcpayinfo></appmsg></msg>"""
    rp = format_message_for_agent(rp_xml, 49, 2001)
    assert rp["kind"] == "red_packet"
    assert rp["red_packet"]["title"] == "恭喜发财"
    assert "恭喜发财" in rp["text"]

    # 4. sub=33 mini-program with appid/pagepath/username
    mp_xml = """<msg><appmsg><type>33</type><title>活动报名表</title><sourcedisplayname>群接龙</sourcedisplayname>
    <weappinfo><appid>wx_test_app_id</appid><username>gh_mini_demo@app</username>
    <pagepath>pages/form/index.html?token=DROP_ME&amp;id=9</pagepath></weappinfo></appmsg></msg>"""
    mp = format_message_for_agent(mp_xml, 49, 33)
    assert mp["kind"] == "mini_program"
    assert mp["mini_program"]["appid"] == "wx_test_app_id"
    assert mp["mini_program"]["username"] == "gh_mini_demo@app"
    assert mp["mini_program"]["pagepath"] == "pages/form/index.html"
    assert "DROP_ME" not in str(mp)

    # 5. sub=87 group announcement
    ann_xml = """<msg><appmsg><type>87</type><announcement_id>ann_42</announcement_id>
    <textannouncement>请各位周五前提交报销凭证</textannouncement></appmsg></msg>"""
    ann = format_message_for_agent(ann_xml, 49, 87)
    assert ann["kind"] == "group_announcement"
    assert ann["announcement"]["announcement_id"] == "ann_42"
    assert "请各位周五前提交报销凭证" in ann["text"]

    # 6. sub=62 pat
    pat_xml = """<msg><appmsg><type>62</type><patinfo>
    <fromusername>wxid_alice</fromusername><pattedusername>wxid_bob</pattedusername>
    <patsuffix>的肩膀</patsuffix><template>${wxid_alice}拍了拍${wxid_bob}的肩膀</template>
    </patinfo></appmsg></msg>"""
    pat = format_message_for_agent(pat_xml, 49, 62)
    assert pat["kind"] == "pat"
    assert pat["pat"]["suffix"] == "的肩膀"
    assert "${" not in pat["text"]
    assert "拍了拍" in pat["text"]


def test_reader_surfaces_voice_transcript_and_general_payment_status(tmp_path: Path):
    db_root = tmp_path / "decrypted"
    msg_dir = db_root / "message"
    contact_dir = db_root / "contact"
    general_dir = db_root / "general"
    msg_dir.mkdir(parents=True)
    contact_dir.mkdir(parents=True)
    general_dir.mkdir(parents=True)

    with contextlib.closing(sqlite3.connect(contact_dir / "contact.db")) as db, db:
        db.execute("CREATE TABLE contact(id INTEGER PRIMARY KEY, username TEXT UNIQUE, alias TEXT, remark TEXT, nick_name TEXT);")
        db.execute("INSERT INTO contact VALUES(1, 'wxid_alice', '', '', 'Alice');")
        db.execute("INSERT INTO contact VALUES(2, 'wxid_bob', '', '', 'Bob');")
        db.commit()

    with contextlib.closing(sqlite3.connect(general_dir / "general.db")) as gdb, gdb:
        gdb.execute(
            "CREATE TABLE transferTable(transfer_id TEXT, transcation_id TEXT, message_server_id INT, second_message_server_id INT, session_name TEXT, pay_sub_type INT, pay_receiver TEXT, pay_payer TEXT, begin_transfer_time INT, last_modified_time INT);"
        )
        gdb.execute(
            "INSERT INTO transferTable VALUES('tx1', 'tr1', 5002, 0, 'wxid_alice', 3, 'wxid_bob', 'wxid_alice', 1733300000, 1733300060);"
        )
        gdb.execute(
            "CREATE TABLE redEnvelopeTable(message_server_id INT, session_name TEXT, sender_user_name TEXT, native_url TEXT, send_id TEXT, scene_id INT, hb_status INT, hb_type INT, receive_status INT);"
        )
        gdb.execute(
            "INSERT INTO redEnvelopeTable VALUES(5003, 'wxid_alice', 'wxid_alice', '', 's1', 1, 2, 1, 1);"
        )
        gdb.commit()

    tname = md5_table("wxid_alice")
    with contextlib.closing(sqlite3.connect(msg_dir / "message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INT);")
        db.execute("INSERT INTO TimeStamp VALUES(1733300500);")
        db.execute("CREATE TABLE Name2Id(user_name TEXT PRIMARY KEY, is_session INT);")
        db.execute("INSERT INTO Name2Id(rowid, user_name, is_session) VALUES(1, 'wxid_alice', 0);")
        db.execute(
            f"""
            CREATE TABLE "{tname}"(
                local_id INT, server_id INT, local_type INT, sort_seq INT,
                real_sender_id INT, create_time INT, status INT, source TEXT,
                message_content TEXT, compress_content TEXT, packed_info_data BLOB,
                WCDB_CT_message_content INT, WCDB_CT_source INT
            );
            """
        )
        db.execute(
            f'INSERT INTO "{tname}" VALUES(1, 5001, 34, 1, 1, 1733300100, 2, "", ?, NULL, ?, 0, 0);',
            ('<msg><voicemsg voicelength="5200" /></msg>', _build_voice_packed_info("楼下打印店已经关门了")),
        )
        db.execute(
            f'INSERT INTO "{tname}" VALUES(2, 5002, ?, 2, 1, 1733300200, 2, "", ?, NULL, NULL, 0, 0);',
            (
                (2000 << 32) | 49,
                "<msg><appmsg><type>2000</type><wcpayinfo><paysubtype>1</paysubtype><feedesc>￥25.00</feedesc></wcpayinfo></appmsg></msg>",
            ),
        )
        db.execute(
            f'INSERT INTO "{tname}" VALUES(3, 5003, ?, 3, 1, 1733300300, 2, "", ?, NULL, NULL, 0, 0);',
            (
                (2001 << 32) | 49,
                "<msg><appmsg><type>2001</type><wcpayinfo><sendertitle>辛苦了</sendertitle></wcpayinfo></appmsg></msg>",
            ),
        )
        db.commit()

    with HistoryReader(db_root) as reader:
        res = reader.get_messages("wxid_alice", compact=True)
        assert res["count"] == 3
        m_voice, m_transfer, m_rp = res["messages"]
        assert m_voice["voice_transcript"] == "楼下打印店已经关门了"
        assert "楼下打印店已经关门了" in m_voice["content"]
        assert m_transfer["transfer"]["status"] == "已收款"
        assert m_transfer["transfer"]["receiver"] == "Bob"
        assert m_rp["red_packet"]["status"] == "已领取"

        # Searching finds voice messages via cached transcript!
        hits = reader.search_messages("打印店已经关门", compact=True)
        assert len(hits) == 1
        assert hits[0]["server_id"] == 5001
        assert hits[0]["voice_transcript"] == "楼下打印店已经关门了"
