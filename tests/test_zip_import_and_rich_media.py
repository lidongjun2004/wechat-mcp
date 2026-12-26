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

"""Tests for M3 zero-SIP forward-ZIP importer, OPUS_RAW_V1, doc_parser, and rich XML/emoticons."""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import types
import wave
import zipfile

import pytest

from wechat_mcp.db import doc_parser, opus_audio
from wechat_mcp.db.emoticons import EmoticonResolver, parse_rich_message
from wechat_mcp.importers import (
    ImportedArchiveReader,
    ZipImportError,
    import_forward_zip,
)
from wechat_mcp.importers import forward_zip


def _write_zip(path: Path, entries: list[tuple[str, bytes, int | None, int]]) -> Path:
    """Create a ZIP file with optional custom external_attr and compression."""
    with zipfile.ZipFile(path, "w") as zf:
        for arcname, data, ext_attr, compress_type in entries:
            zi = zipfile.ZipInfo(arcname)
            zi.compress_type = compress_type
            if ext_attr is not None:
                zi.external_attr = ext_attr
            zf.writestr(zi, data)
    return path


def _make_docx(path: Path, paragraphs: list[str]) -> Path:
    p_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    return _write_zip(
        path,
        [("word/document.xml", doc_xml.encode("utf-8"), None, zipfile.ZIP_DEFLATED)],
    )


def _make_xlsx(path: Path, shared: list[str], sheets: list[list[list[tuple[str, str]]]]) -> Path:
    si_xml = "".join(f"<si><t>{s}</t></si>" for s in shared)
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{si_xml}</sst>"
    )
    entries = [("xl/sharedStrings.xml", ss_xml.encode("utf-8"), None, zipfile.ZIP_DEFLATED)]
    for idx, rows in enumerate(sheets, start=1):
        row_xml_parts = []
        for r_idx, cells in enumerate(rows, start=1):
            c_parts = []
            for ctype, val in cells:
                if ctype == "inlineStr":
                    c_parts.append(f'<c t="inlineStr"><is><t>{val}</t></is></c>')
                elif ctype == "s":
                    c_parts.append(f'<c t="s"><v>{val}</v></c>')
                else:
                    c_parts.append(f"<c><v>{val}</v></c>")
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(c_parts)}</row>')
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData></worksheet>'
        )
        entries.append(
            (f"xl/worksheets/sheet{idx}.xml", sheet_xml.encode("utf-8"), None, zipfile.ZIP_DEFLATED)
        )
    return _write_zip(path, entries)


def _make_pptx(path: Path, slides: list[list[str]]) -> Path:
    entries = []
    for idx, lines in enumerate(slides, start=1):
        p_xml = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
        slide_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<p:cSld><p:spTree><p:sp><p:txBody>{p_xml}</p:txBody></p:sp></p:spTree></p:cSld>"
            "</p:sld>"
        )
        entries.append(
            (f"ppt/slides/slide{idx}.xml", slide_xml.encode("utf-8"), None, zipfile.ZIP_DEFLATED)
        )
    return _write_zip(path, entries)


# ---------------------------------------------------------------------------
# 1. Forward ZIP Importer & ImportedArchiveReader
# ---------------------------------------------------------------------------


def test_import_forward_zip_cn_en_attachments_and_dedup(tmp_path: Path):
    cn_transcript = (
        "与 研发团队 的聊天记录\n\n"
        "Alice 2026-12-01 10:20:30\n"
        "早安！请查看附件里的会议纪要。\n"
        "第二行补充内容。\n\n"
        "Bob 2026-12-01 10:21:05\n"
        "[图片: Images/board.png]\n"
        "[文件: Files/budget.txt]\n"
    ).encode("utf-8")

    en_transcript = (
        "2026-12-01 11:00:00 Charlie: Hello team!\n"
        "2026-12-01 11:05:10 Dana: [Video: Videos/demo.mp4] Please review.\n"
    ).encode("utf-8")

    zip_path = tmp_path / "forward_bundle.zip"
    _write_zip(
        zip_path,
        [
            ("chat.txt", cn_transcript, None, zipfile.ZIP_DEFLATED),
            ("english_sync.txt", en_transcript, None, zipfile.ZIP_DEFLATED),
            ("Images/board.png", b"\x89PNG\r\n\x1a\nfake_png", None, zipfile.ZIP_DEFLATED),
            ("Files/budget.txt", b"Q4 Budget Line Items", None, zipfile.ZIP_DEFLATED),
            ("Videos/demo.mp4", b"ftypmp42fakevideo", None, zipfile.ZIP_DEFLATED),
        ],
    )

    archive_db = tmp_path / "private" / "imported.sqlite"
    media_dir = tmp_path / "private" / "media"

    res1 = import_forward_zip(zip_path, archive_db, media_dir=media_dir)
    assert res1["status"] == "ok"
    assert res1["imported"] == 4
    assert res1["deduplicated"] == 0
    assert res1["attachments_extracted"] == 3
    if sys.platform != "win32":
        assert (archive_db.stat().st_mode & 0o777) == 0o600
    if sys.platform != "win32":
        assert (media_dir.stat().st_mode & 0o777) == 0o700

    board_file = media_dir / "Images" / "board.png"
    budget_file = media_dir / "Files" / "budget.txt"
    assert board_file.is_file()
    assert budget_file.is_file()
    if sys.platform != "win32":
        assert (board_file.parent.stat().st_mode & 0o777) == 0o700
    if sys.platform != "win32":
        assert (board_file.stat().st_mode & 0o777) == 0o600

    reader = ImportedArchiveReader(archive_db)
    sessions = reader.list_sessions()
    assert {s["session"] for s in sessions} == {"研发团队", "english_sync"}

    cn_msgs = reader.get_messages("研发团队")
    assert cn_msgs["total"] == 2
    assert "第二行补充内容" in cn_msgs["messages"][0]["body"]
    assert cn_msgs["messages"][1]["msg_type"] == "mixed"
    att_paths = {a["zip_entry"]: a["extracted_path"] for a in cn_msgs["messages"][1]["attachments"]}
    assert att_paths["Images/board.png"] == str(board_file)
    assert att_paths["Files/budget.txt"] == str(budget_file)

    # Re-importing the exact same ZIP deduplicates 100%
    res2 = import_forward_zip(zip_path, archive_db, media_dir=media_dir)
    assert res2["imported"] == 0
    assert res2["deduplicated"] == 4

    # Overlapping transcript with one additional message adds only the new one
    overlap_zip = tmp_path / "overlap.zip"
    overlap_txt = (
        "与 研发团队 的聊天记录\n\n"
        "Bob 2026-12-01 10:21:05\n"
        "[图片: Images/board.png]\n"
        "[文件: Files/budget.txt]\n\n"
        "Alice 2026-12-01 10:25:00\n"
        "确认无误，批准执行！\n"
    ).encode("utf-8")
    _write_zip(
        overlap_zip,
        [
            ("chat.txt", overlap_txt, None, zipfile.ZIP_DEFLATED),
            ("Images/board.png", b"\x89PNG\r\n\x1a\nfake_png", None, zipfile.ZIP_DEFLATED),
            ("Files/budget.txt", b"Q4 Budget Line Items", None, zipfile.ZIP_DEFLATED),
        ],
    )
    res3 = import_forward_zip(overlap_zip, archive_db, media_dir=media_dir)
    assert res3["imported"] == 1
    assert res3["deduplicated"] == 1
    assert reader.get_messages("研发团队")["total"] == 3

    # Time range & pagination
    all_cn = reader.get_messages("研发团队")["messages"]
    mid_ts = all_cn[1]["ts"]
    ranged = reader.get_messages("研发团队", since=mid_ts, until=mid_ts)
    assert ranged["total"] == 1
    assert ranged["messages"][0]["sender"] == "Bob"

    # FTS5 trigram search (CJK >=3 chars, EN >=3 chars, and short <3 char LIKE fallback)
    s_cn = reader.search("会议纪要")
    assert s_cn["total"] == 1
    assert s_cn["results"][0]["sender"] == "Alice"
    s_en = reader.search("review", session="english_sync")
    assert s_en["total"] == 1
    assert s_en["results"][0]["sender"] == "Dana"
    s_short = reader.search("早安")
    assert s_short["total"] == 1


def test_import_forward_zip_unicode61_fallback_search(tmp_path: Path, monkeypatch):
    zip_path = tmp_path / "uni.zip"
    txt = "2026-12-01 09:00:00 Alice: Alpha_budget review pending\n".encode("utf-8")
    _write_zip(zip_path, [("notes.txt", txt, None, zipfile.ZIP_DEFLATED)])
    archive_db = tmp_path / "uni.sqlite"

    orig_ensure = forward_zip._ensure_archive_schema
    monkeypatch.setattr(
        forward_zip,
        "_ensure_archive_schema",
        lambda conn: orig_ensure(conn, prefer_trigram=False),
    )

    res = import_forward_zip(zip_path, archive_db, session_label="UniSession")
    assert res["fts_tokenizer"] == "unicode61"

    reader = ImportedArchiveReader(archive_db)
    found_word = reader.search("pending")
    assert found_word["tokenizer"] == "unicode61"
    assert found_word["total"] == 1

    # Substring within underscore token still falls back cleanly to LIKE
    found_sub = reader.search("budget")
    assert found_sub["total"] == 1


@pytest.mark.parametrize(
    "bad_name",
    ["../escape.txt", "sub/../../escape.txt", "/etc/passwd", "C:\\evil.txt"],
)
def test_import_forward_zip_rejects_path_traversal(tmp_path: Path, bad_name: str):
    zp = tmp_path / "bad_path.zip"
    _write_zip(zp, [(bad_name, b"evil", None, zipfile.ZIP_STORED)])
    db_out = tmp_path / "out.sqlite"
    media_out = tmp_path / "media"

    with pytest.raises(ZipImportError, match="traversal|Absolute|Drive"):
        import_forward_zip(zp, db_out, media_dir=media_out)

    assert not db_out.exists()
    assert not media_out.exists()


def test_import_forward_zip_rejects_zip_bomb_and_limits(tmp_path: Path, monkeypatch):
    # Ratio > 100 bomb: 200 KiB of NUL bytes compresses under 1 KiB
    bomb_zp = tmp_path / "bomb.zip"
    _write_zip(
        bomb_zp,
        [("bomb.txt", b"\x00" * (200 * 1024), None, zipfile.ZIP_DEFLATED)],
    )
    db_out = tmp_path / "bomb.sqlite"
    with pytest.raises(ZipImportError, match="Compression ratio"):
        import_forward_zip(bomb_zp, db_out)
    assert not db_out.exists()

    # File count cap
    monkeypatch.setattr(forward_zip, "MAX_FILES", 2)
    many_zp = tmp_path / "many.zip"
    _write_zip(
        many_zp,
        [
            ("a.txt", b"a", None, zipfile.ZIP_STORED),
            ("b.txt", b"b", None, zipfile.ZIP_STORED),
            ("c.txt", b"c", None, zipfile.ZIP_STORED),
        ],
    )
    with pytest.raises(ZipImportError, match="maximum entry count"):
        import_forward_zip(many_zp, db_out)

    # Total uncompressed size cap
    monkeypatch.setattr(forward_zip, "MAX_FILES", 2000)
    monkeypatch.setattr(forward_zip, "MAX_TOTAL_UNCOMPRESSED", 10)
    big_zp = tmp_path / "big.zip"
    _write_zip(big_zp, [("big.txt", b"0123456789abcdef", None, zipfile.ZIP_STORED)])
    with pytest.raises(ZipImportError, match="uncompressed size"):
        import_forward_zip(big_zp, db_out)


def test_import_forward_zip_rejects_symlinks(tmp_path: Path):
    real_zip = tmp_path / "real.zip"
    _write_zip(real_zip, [("chat.txt", b"2026-12-01 10:00:00 A: hi\n", None, zipfile.ZIP_STORED)])
    sym_zip = tmp_path / "link.zip"
    sym_zip.symlink_to(real_zip)

    with pytest.raises(ZipImportError, match="symlink"):
        import_forward_zip(sym_zip, tmp_path / "db1.sqlite")

    # Entry with Unix symlink mode 0o120000
    entry_sym_zip = tmp_path / "entry_sym.zip"
    _write_zip(
        entry_sym_zip,
        [("secret_link", b"/etc/passwd", (0o120777 << 16), zipfile.ZIP_STORED)],
    )
    with pytest.raises(ZipImportError, match="Symlink entry"):
        import_forward_zip(entry_sym_zip, tmp_path / "db2.sqlite")


# ---------------------------------------------------------------------------
# 2. OPUS_RAW_V1 Audio Decoder
# ---------------------------------------------------------------------------


def _build_opus_raw(frames: list[bytes], *, width: int = 2, nul_pad: bool = False) -> bytes:
    fmt = "<H" if width == 2 else "<I"
    buf = bytearray(b"OPUS_RAW_V1")
    if nul_pad:
        buf.append(0)
    for f in frames:
        buf.extend(struct.pack(fmt, len(f)))
        buf.extend(f)
    return bytes(buf)


class _FakeLibOpus:
    def __init__(self, *, samples_per_frame: int = 320, fail_decode: bool = False):
        self.samples_per_frame = samples_per_frame
        self.fail_decode = fail_decode
        self.created = False
        self.destroyed = False

    def opus_decoder_create(self, sample_rate: int, channels: int, err_ptr) -> int:
        assert channels == 1
        self.created = True
        return 0x123456

    def opus_decode(self, dec: int, pkt_buf, pkt_len: int, pcm_buf, frame_size: int, fec: int) -> int:
        assert dec == 0x123456
        if self.fail_decode:
            return -1
        n = min(self.samples_per_frame, frame_size)
        for i in range(n):
            pcm_buf[i] = int(8000 * math.sin(2 * math.pi * 440 * i / 16000))
        return n

    def opus_decoder_destroy(self, dec: int) -> None:
        assert dec == 0x123456
        self.destroyed = True


def test_opus_raw_v1_detection_and_mocked_decode(tmp_path: Path):
    assert opus_audio.is_opus_raw_v1(b"OPUS_RAW_V1\x02\x00\xaa\xbb") is True
    assert opus_audio.is_opus_raw_v1(b"#!OPUS_RAW_V1\x02\x01\x00\x02\x00\xb8\x01") is True
    assert opus_audio.is_opus_raw_v1(b"\x02#!SILK_V3") is False
    assert opus_audio.is_opus_raw_v1(b"") is False

    # WeChat 4.x #!OPUS_RAW_V1 with 3-byte sub-header (0x02 0x01 0x00) + <H frames
    hashbang_stream = (
        b"#!OPUS_RAW_V1\x02\x01\x00"
        + struct.pack("<H", 3)
        + b"\xb8\x01\x02"
        + struct.pack("<H", 2)
        + b"\xb8\x03"
    )
    hb_frames = opus_audio.parse_opus_raw_v1_frames(hashbang_stream)
    assert hb_frames == [b"\xb8\x01\x02", b"\xb8\x03"]
    hb_fake = _FakeLibOpus(samples_per_frame=320)
    hb_wav = tmp_path / "voice_hashbang.wav"
    hb_res = opus_audio.decode_opus_raw_to_wav(hashbang_stream, hb_wav, sample_rate=16000, libopus=hb_fake)
    assert hb_res["status"] == "ok"
    assert hb_res["packet_count"] == 2
    assert hb_res["duration_ms"] == 40
    assert hb_fake.destroyed

    # Hashbang without sub-header is also accepted
    hb_nosub = b"#!OPUS_RAW_V1" + struct.pack("<H", 3) + b"\xf8\xff\xfe"
    assert opus_audio.parse_opus_raw_v1_frames(hb_nosub) == [b"\xf8\xff\xfe"]

    for width in (2, 4):
        stream = _build_opus_raw([b"\xf8\xff\xfe", b"\xf8\x01\x02"], width=width)
        fake = _FakeLibOpus(samples_per_frame=320)
        wav_path = tmp_path / f"voice_{width}.wav"
        res = opus_audio.decode_opus_raw_to_wav(stream, wav_path, sample_rate=16000, libopus=fake)
        assert fake.created and fake.destroyed
        assert res["status"] == "ok"
        assert res["sample_rate"] == 16000
        assert res["packet_count"] == 2
        assert res["duration_ms"] == 40
        if sys.platform != "win32":
            assert (wav_path.stat().st_mode & 0o777) == 0o600
        with wave.open(str(wav_path), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getframerate() == 16000
            assert w.getnframes() == 640

    # In-memory output when output_path is None
    mem_fake = _FakeLibOpus(samples_per_frame=160)
    mem_res = opus_audio.decode_opus_raw_to_wav(
        _build_opus_raw([b"\xf8\x00"], nul_pad=True),
        output_path=None,
        libopus=mem_fake,
    )
    assert mem_res["wav_path"] is None
    assert mem_res["wav_bytes"].startswith(b"RIFF")


def test_opus_raw_v1_errors_and_caps(tmp_path: Path, monkeypatch):
    # Missing libopus raises OpusDecodeError
    monkeypatch.setattr(opus_audio, "find_libopus", lambda: None)
    valid_stream = _build_opus_raw([b"\xf8\xff\xfe"])
    with pytest.raises(opus_audio.OpusDecodeError, match="not found"):
        opus_audio.decode_opus_raw_to_wav(valid_stream)

    # Corrupt frame headers / truncated / zero length / trailing bytes
    for bad in (
        b"NOT_OPUS",
        b"OPUS_RAW_V1",
        b"OPUS_RAW_V1\x00\x00",
        b"OPUS_RAW_V1\x10\x00abc",
        _build_opus_raw([b"\x01\x02"]) + b"\xff",
    ):
        with pytest.raises(opus_audio.OpusDecodeError):
            opus_audio.decode_opus_raw_to_wav(bad, libopus=_FakeLibOpus())

    # Decoder failure cleans up decoder handle
    failing = _FakeLibOpus(fail_decode=True)
    with pytest.raises(opus_audio.OpusDecodeError, match="opus_decode failed"):
        opus_audio.decode_opus_raw_to_wav(valid_stream, libopus=failing)
    assert failing.destroyed

    # Packet cap and duration cap enforcement
    monkeypatch.setattr(opus_audio, "MAX_PACKET_COUNT", 1)
    with pytest.raises(opus_audio.OpusDecodeError, match="packet count"):
        opus_audio.decode_opus_raw_to_wav(
            _build_opus_raw([b"\xf8\x01", b"\xf8\x02"]), libopus=_FakeLibOpus()
        )
    monkeypatch.setattr(opus_audio, "MAX_PACKET_COUNT", 30000)
    monkeypatch.setattr(opus_audio, "MAX_DURATION_SECONDS", 1)
    with pytest.raises(opus_audio.OpusDecodeError, match="duration exceeds"):
        opus_audio.decode_opus_raw_to_wav(
            _build_opus_raw([b"\xf8\x01"] * 60),
            sample_rate=16000,
            libopus=_FakeLibOpus(samples_per_frame=320),
        )


def test_opus_find_libopus_search_order(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(opus_audio.ctypes.util, "find_library", lambda name: "libopus.so")
    monkeypatch.setattr(opus_audio, "_LIBOPUS_CANDIDATES", (str(tmp_path / "missing.dylib"),))
    assert opus_audio.find_libopus() == "libopus.so"

    cand = tmp_path / "libopus.dylib"
    cand.write_bytes(b"")
    monkeypatch.setattr(opus_audio, "_LIBOPUS_CANDIDATES", (str(cand),))
    assert opus_audio.find_libopus() == str(cand)


def test_opus_raw_v1_real_libopus_if_installed(tmp_path: Path):
    lib_path = opus_audio.find_libopus()
    if not lib_path:
        pytest.skip("libopus not installed on host")
    # Valid 20 ms SILK/CELT Opus TOC packet decoded via host libopus
    stream = _build_opus_raw([b"\xf8\xff\xfe", b"\xf8\xff\xfe"], width=2)
    out_wav = tmp_path / "real_opus.wav"
    res = opus_audio.decode_opus_raw_to_wav(stream, out_wav, sample_rate=16000)
    assert res["status"] == "ok"
    assert res["duration_ms"] == 40
    if sys.platform != "win32":
        assert (out_wav.stat().st_mode & 0o777) == 0o600
    with wave.open(str(out_wav), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getnframes() == 640


# ---------------------------------------------------------------------------
# 3. Document Parser (.txt, .docx, .xlsx, .pptx, .pdf)
# ---------------------------------------------------------------------------


def test_doc_parser_text_and_ooxml_formats(tmp_path: Path):
    txt = tmp_path / "notes.txt"
    txt.write_text("Hello\nWorld\n" * 5, encoding="utf-8")
    r_txt = doc_parser.extract_document_text(txt, max_chars=12)
    assert r_txt["status"] == "ok"
    assert r_txt["format"] == "txt"
    assert r_txt["truncated"] is True
    assert len(r_txt["text"]) == 12

    docx = _make_docx(tmp_path / "spec.docx", ["Section 1: Overview", "Section 2: Budget"])
    r_docx = doc_parser.extract_document_text(docx)
    assert r_docx["status"] == "ok"
    assert r_docx["format"] == "docx"
    assert "Section 1: Overview" in r_docx["text"]
    assert "Section 2: Budget" in r_docx["text"]

    xlsx = _make_xlsx(
        tmp_path / "sheet.xlsx",
        ["Quarter", "Revenue"],
        [
            [[("s", "0"), ("s", "1")], [("inlineStr", "Q4"), ("n", "42000")]],
            [[("inlineStr", "Summary"), ("n", "99")]],
        ],
    )
    r_xlsx = doc_parser.extract_document_text(xlsx, page_start=1, page_limit=1)
    assert r_xlsx["status"] == "ok"
    assert r_xlsx["total_pages"] == 2
    assert len(r_xlsx["pages"]) == 1
    assert "Quarter\tRevenue" in r_xlsx["text"]
    assert "Q4\t42000" in r_xlsx["text"]

    pptx = _make_pptx(tmp_path / "deck.pptx", [["Slide 1 Title"], ["Slide 2 Roadmap"]])
    r_pptx = doc_parser.extract_document_text(pptx, page_start=2, page_limit=1)
    assert r_pptx["status"] == "ok"
    assert r_pptx["total_pages"] == 2
    assert r_pptx["pages"] == [{"page": 2, "text": "Slide 2 Roadmap"}]


def test_doc_parser_security_guards(tmp_path: Path, monkeypatch):
    real_txt = tmp_path / "real.txt"
    real_txt.write_text("secret", encoding="utf-8")
    sym = tmp_path / "link.txt"
    sym.symlink_to(real_txt)
    assert doc_parser.extract_document_text(sym)["status"] == "error"

    d = tmp_path / "folder.txt"
    d.mkdir()
    assert doc_parser.extract_document_text(d)["status"] == "error"

    monkeypatch.setattr(doc_parser, "MAX_DOC_BYTES", 10)
    big = tmp_path / "big.txt"
    big.write_text("0123456789abcdef", encoding="utf-8")
    assert doc_parser.extract_document_text(big)["status"] == "error"
    monkeypatch.setattr(doc_parser, "MAX_DOC_BYTES", 50 * 1024 * 1024)

    # OOXML zip bomb rejection
    ooxml_bomb = tmp_path / "bomb.docx"
    _write_zip(
        ooxml_bomb,
        [("word/document.xml", b"A" * (200 * 1024), None, zipfile.ZIP_DEFLATED)],
    )
    res_bomb = doc_parser.extract_document_text(ooxml_bomb)
    assert res_bomb["status"] == "error"
    assert "Compression ratio" in res_bomb["error"]

    # OOXML symlink entry & XXE inside XML rejection
    ooxml_sym = tmp_path / "sym.docx"
    _write_zip(
        ooxml_sym,
        [("word/document.xml", b"/etc/passwd", (0o120777 << 16), zipfile.ZIP_STORED)],
    )
    assert doc_parser.extract_document_text(ooxml_sym)["status"] == "error"

    ooxml_xxe = tmp_path / "xxe.docx"
    _write_zip(
        ooxml_xxe,
        [
            (
                "word/document.xml",
                b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><w:document><w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>',
                None,
                zipfile.ZIP_DEFLATED,
            )
        ],
    )
    assert doc_parser.extract_document_text(ooxml_xxe)["status"] == "error"

    # Unsupported extension
    unknown = tmp_path / "image.png"
    unknown.write_bytes(b"\x89PNG")
    assert doc_parser.extract_document_text(unknown)["status"] == "unsupported"


def test_doc_parser_pdf_pagination_and_unavailable(tmp_path: Path, monkeypatch):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")

    # 1. Mock pdftotext
    monkeypatch.setattr(doc_parser, "_extract_pdf_via_pypdf", lambda _p: None)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/pdftotext" if name == "pdftotext" else None)

    class _Proc:
        returncode = 0
        stdout = "Page One\x0cPage Two\x0cPage Three\x0c"
        stderr = ""

    monkeypatch.setattr(doc_parser.subprocess, "run", lambda *a, **kw: _Proc())
    r_pdf = doc_parser.extract_document_text(pdf, page_start=2, page_limit=1)
    assert r_pdf["status"] == "ok"
    assert r_pdf["format"] == "pdf"
    assert r_pdf["total_pages"] == 3
    assert r_pdf["pages"] == [{"page": 2, "text": "Page Two"}]
    assert r_pdf["has_more"] is True
    assert r_pdf["truncated"] is False

    # 2. Mock pypdf library
    fake_pypdf = types.ModuleType("pypdf")

    class _FakePage:
        def __init__(self, t: str):
            self._t = t

        def extract_text(self) -> str:
            return self._t

    class _FakeReader:
        def __init__(self, _fh):
            self.pages = [_FakePage("P1"), _FakePage("P2")]

    fake_pypdf.PdfReader = _FakeReader  # type: ignore[attr-defined]
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)
    r_pypdf = doc_parser.extract_document_text(pdf, page_start=1, page_limit=5)
    assert r_pypdf["status"] == "ok"
    assert r_pypdf["backend"] == "pypdf"
    assert r_pypdf["total_pages"] == 2

    # 3. Unavailable when all PDF extractors absent
    monkeypatch.setattr(doc_parser, "_extract_pdf_via_pypdf", lambda _p: None)
    monkeypatch.setattr(doc_parser, "_extract_pdf_via_pdftotext", lambda _p: None)
    monkeypatch.setattr(doc_parser, "_extract_pdf_via_swift", lambda _p: None)
    r_unavail = doc_parser.extract_document_text(pdf)
    assert r_unavail["status"] == "unavailable"


# ---------------------------------------------------------------------------
# 4. EmoticonResolver & Rich XML/SysMsg Parser
# ---------------------------------------------------------------------------


def test_emoticon_resolver_strips_urls_and_keys(tmp_path: Path):
    db_dir = tmp_path / "decrypted"
    emo_dir = db_dir / "emoticon"
    emo_dir.mkdir(parents=True)
    emo_db = emo_dir / "emoticon.db"

    with contextlib.closing(sqlite3.connect(emo_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE kEmoticonPackageTable (
                product_id TEXT PRIMARY KEY,
                pack_name TEXT
            );
            CREATE TABLE kNonStoreEmoticonTable (
                md5 TEXT PRIMARY KEY,
                desc TEXT,
                product_id TEXT,
                width INTEGER,
                height INTEGER,
                cdn_url TEXT,
                encrypt_url TEXT,
                aes_key TEXT,
                auth_key TEXT
            );
            """
        )
        conn.execute(
            "INSERT INTO kEmoticonPackageTable VALUES ('pack_001', 'Cute Cats');"
        )
        conn.execute(
            """
            INSERT INTO kNonStoreEmoticonTable VALUES (
                'abc123def456', 'Happy Cat', 'pack_001', 240, 240,
                'https://emoji.qpic.cn/secret?token=abc',
                'https://emoji.qpic.cn/enc?authkey=xyz',
                'supersecret_aes_key',
                'supersecret_auth_key'
            );
            """
        )
        conn.commit()

    resolver = EmoticonResolver(db_dir)
    assert resolver.available() is True
    resolved = resolver.resolve("ABC123DEF456")
    assert resolved == {
        "md5": "abc123def456",
        "description": "Happy Cat",
        "pack_name": "Cute Cats",
        "width": 240,
        "height": 240,
    }
    assert resolver.resolve("missing_md5") is None

    # Sticker rich message uses resolver and never exposes CDN URL / AES keys
    sticker_xml = (
        '<msg><emoji md5="ABC123DEF456" width="240" height="240" '
        'cdnurl="https://emoji.qpic.cn/foo?authkey=leak" aeskey="deadbeef"/></msg>'
    )
    parsed = parse_rich_message(47, sticker_xml, emoticon_resolver=resolver)
    assert parsed["kind"] == "sticker"
    assert parsed["description"] == "Happy Cat"
    assert parsed["pack_name"] == "Cute Cats"
    serialized = str(parsed)
    assert "qpic.cn" not in serialized
    assert "authkey" not in serialized
    assert "deadbeef" not in serialized
    assert "supersecret" not in serialized

    # Missing or symlink emoticon.db returns None safely
    assert EmoticonResolver(tmp_path / "missing_dir").resolve("abc123def456") is None
    sym_dir = tmp_path / "sym_dec" / "emoticon"
    sym_dir.mkdir(parents=True)
    (sym_dir / "emoticon.db").symlink_to(emo_db)
    assert EmoticonResolver(tmp_path / "sym_dec").available() is False
    assert EmoticonResolver(tmp_path / "sym_dec").resolve("abc123def456") is None


def test_parse_rich_message_all_categories_and_xxe_resilience():
    # 1. Pat (拍一拍)
    pat_xml = (
        '<sysmsg type="pat"><pat>'
        "<fromusername>wxid_alice</fromusername>"
        "<chatusername>12345@chatroom</chatusername>"
        "<pattedusername>wxid_bob</pattedusername>"
        "<template><![CDATA[Alice patted Bob]]></template>"
        "</pat></sysmsg>"
    )
    r_pat = parse_rich_message(10000, pat_xml)
    assert r_pat["kind"] == "pat"
    assert r_pat["from_user"] == "wxid_alice"
    assert r_pat["patted_user"] == "wxid_bob"

    # 2. Recall
    recall_xml = (
        '<sysmsg type="revokemsg"><revokemsg>'
        "<session>wxid_alice</session><msgid>11</msgid><newmsgid>22</newmsgid>"
        "<replacemsg><![CDATA[Alice recalled a message]]></replacemsg>"
        "</revokemsg></sysmsg>"
    )
    assert parse_rich_message(10002, recall_xml)["kind"] == "recall"

    # 3. Red packet & Transfer
    rp_xml = (
        "<msg><appmsg><type>2001</type><title>恭喜发财</title>"
        "<wcpayinfo><sendertitle>Best Wishes</sendertitle><sceneid>1002</sceneid></wcpayinfo>"
        "</appmsg></msg>"
    )
    assert parse_rich_message(49, rp_xml)["kind"] == "red_packet"

    tr_xml = (
        "<msg><appmsg><type>2000</type><title>微信转账</title>"
        "<wcpayinfo><paysubtype>1</paysubtype><feedesc>￥188.00</feedesc>"
        "<pay_memo>Lunch</pay_memo></wcpayinfo></appmsg></msg>"
    )
    r_tr = parse_rich_message(49, tr_xml)
    assert r_tr["kind"] == "transfer"
    assert r_tr["metadata"]["amount"] == "￥188.00"
    assert r_tr["metadata"]["memo"] == "Lunch"

    # 4. Voice & Video call
    voip_voice = '<voipmsg type="VoIPBubbleMsg"><VoIPBubbleMsg><msg>通话时长 01:20</msg><room_type>1</room_type></VoIPBubbleMsg></voipmsg>'
    voip_video = '<voipmsg type="VoIPBubbleMsg"><VoIPBubbleMsg><msg>通话时长 05:00</msg><room_type>0</room_type></VoIPBubbleMsg></voipmsg>'
    assert parse_rich_message(50, voip_voice)["kind"] == "voice_call"
    assert parse_rich_message(50, voip_video)["kind"] == "video_call"

    # 5. Pin
    pin_xml = '<sysmsg type="topmsg"><topmsg><svrid>9901</svrid><fromusername>wxid_alice</fromusername><op>1</op></topmsg></sysmsg>'
    r_pin = parse_rich_message(10000, pin_xml)
    assert r_pin["kind"] == "pin"
    assert r_pin["pinned_svrid"] == "9901"

    # 6. Mini program
    mp_xml = (
        "<msg><appmsg><type>33</type><title>Flight Status</title>"
        "<sourcedisplayname>Travel Mini</sourcedisplayname>"
        "<weappinfo><appid>wx123456</appid><pagepath>pages/index?token=secret</pagepath></weappinfo>"
        "</appmsg></msg>"
    )
    r_mp = parse_rich_message(49, mp_xml)
    assert r_mp["kind"] == "mini_program"
    assert r_mp["metadata"]["app_name"] == "Travel Mini"
    assert r_mp["metadata"]["page_path"] == "pages/index"

    # 7. Channels video
    ch_xml = (
        "<msg><appmsg><type>51</type>"
        "<finderFeed><nickname>Tech Channel</nickname><desc>Demo Video</desc><objectId>999</objectId></finderFeed>"
        "</appmsg></msg>"
    )
    r_ch = parse_rich_message(49, ch_xml)
    assert r_ch["kind"] == "channels_video"
    assert r_ch["metadata"]["author"] == "Tech Channel"

    # 8. Quote reply (with group sender prefix)
    quote_xml = (
        "wxid_bob:\n<msg><appmsg><type>57</type><title>Sounds good!</title>"
        "<refermsg><type>1</type><svrid>888001</svrid>"
        "<displayname>Alice</displayname><content>Meet at 3pm?</content></refermsg>"
        "</appmsg></msg>"
    )
    r_q = parse_rich_message(49, quote_xml)
    assert r_q["kind"] == "quote_reply"
    assert r_q["quoted_sender"] == "Alice"
    assert r_q["quoted_text"] == "Meet at 3pm?"
    assert r_q["quoted_svrid"] == "888001"
    assert r_q["reply_text"] == "Sounds good!"

    # 9. Merged forward with escaped <recorditem>
    escaped_inner = (
        "&lt;recordinfo&gt;&lt;datalist&gt;"
        "&lt;dataitem datatype=&quot;1&quot;&gt;&lt;sourcename&gt;Alice&lt;/sourcename&gt;"
        "&lt;sourcetime&gt;2026-12-01 10:00&lt;/sourcetime&gt;"
        "&lt;datadesc&gt;First item&lt;/datadesc&gt;&lt;/dataitem&gt;"
        "&lt;dataitem datatype=&quot;8&quot;&gt;&lt;sourcename&gt;Bob&lt;/sourcename&gt;"
        "&lt;datatitle&gt;plan.pdf&lt;/datatitle&gt;&lt;datafmt&gt;pdf&lt;/datafmt&gt;&lt;/dataitem&gt;"
        "&lt;/datalist&gt;&lt;/recordinfo&gt;"
    )
    mf_xml = (
        f"<msg><appmsg><type>19</type><title>Project Notes</title>"
        f"<recorditem>{escaped_inner}</recorditem></appmsg></msg>"
    )
    r_mf = parse_rich_message(49, mf_xml)
    assert r_mf["kind"] == "merged_forward"
    assert len(r_mf["items"]) == 2
    assert r_mf["items"][0]["sender"] == "Alice"
    assert r_mf["items"][0]["text"] == "First item"
    assert r_mf["items"][1]["type_name"] == "file"

    # Direct nested <recordinfo> inside <recorditem>
    direct_mf_xml = (
        "<msg><appmsg><type>19</type><title>Nested Thread</title>"
        "<recorditem><recordinfo><datalist>"
        '<dataitem datatype="17"><sourcename>Carol</sourcename><datatitle>Sub-thread</datatitle>'
        "<recordinfo><datalist>"
        '<dataitem datatype="1"><sourcename>Dave</sourcename><datadesc>Nested note</datadesc></dataitem>'
        "</datalist></recordinfo></dataitem>"
        "</datalist></recordinfo></recorditem></appmsg></msg>"
    )
    r_dmf = parse_rich_message(49, direct_mf_xml)
    assert r_dmf["kind"] == "merged_forward"
    assert r_dmf["items"][0]["items"][0]["text"] == "Nested note"

    # 10. Group event
    grp_xml = (
        '<sysmsg type="sysmsgtemplate"><sysmsgtemplate>'
        '<content_template type="tmpl_type_profile">'
        "<template>Alice invited Bob to the group chat</template>"
        "</content_template></sysmsgtemplate></sysmsg>"
    )
    assert parse_rich_message(10000, grp_xml)["kind"] == "group_event"

    # 11. XXE, Billion Laughs, and malformed XML resilience
    xxe_xml = '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><msg><appmsg><title>&xxe;</title></appmsg></msg>'
    r_xxe = parse_rich_message(49, xxe_xml)
    assert r_xxe["parse_error"] is True
    assert "root:" not in str(r_xxe)

    lol_xml = '<!DOCTYPE lolz [<!ENTITY a "lol"><!ENTITY b "&a;&a;&a;">]><msg><appmsg><title>&b;</title></appmsg></msg>'
    r_lol = parse_rich_message(49, lol_xml)
    assert r_lol["parse_error"] is True
    assert "lollol" not in str(r_lol)

    broken_xml = "<msg><appmsg><title>unclosed"
    r_broken = parse_rich_message(49, broken_xml)
    assert r_broken["parse_error"] is True


# ---------------------------------------------------------------------------
# 5. P1 & High-Value P2 Edge Cases
# ---------------------------------------------------------------------------


def test_import_forward_zip_p1_dot_windows_dir_collision_encrypted_and_corrupt(
    tmp_path: Path, monkeypatch
):
    # Reject "." and "./." archive entries
    for dot_name in (".", "./.", "./"):
        zp = tmp_path / "dot.zip"
        _write_zip(zp, [(dot_name, b"", None, zipfile.ZIP_STORED)])
        with pytest.raises(ZipImportError, match="Empty or dot-only"):
            import_forward_zip(zp, tmp_path / "dot.sqlite")

    # Windows backslash directory entry "Images\\" with file_size == 0 is ignored cleanly
    win_zp = tmp_path / "win_dir.zip"
    _write_zip(
        win_zp,
        [
            ("Images\\", b"", None, zipfile.ZIP_STORED),
            ("Images\\1.png", b"pngbytes", None, zipfile.ZIP_STORED),
            (
                "chat.txt",
                b"Alice 2026-12-01 10:00:00\nok\nAlice 2026-12-01 10:00:00\nok\n",
                None,
                zipfile.ZIP_STORED,
            ),
        ],
    )
    media_dir = tmp_path / "win_media"
    db_path = tmp_path / "win.sqlite"
    res = import_forward_zip(win_zp, db_path, media_dir=media_dir, session_label="WinSess")
    assert res["imported"] == 2
    assert (media_dir / "Images" / "1.png").is_file()
    # Re-import still deduplicates both same-second messages cleanly
    res_dup = import_forward_zip(win_zp, db_path, media_dir=media_dir, session_label="WinSess")
    assert res_dup["imported"] == 0
    assert res_dup["deduplicated"] == 2

    # In-archive file/directory collision rejected before extraction
    coll_zp = tmp_path / "collision.zip"
    _write_zip(
        coll_zp,
        [
            ("Images", b"file-not-dir", None, zipfile.ZIP_STORED),
            ("Images/a.png", b"img", None, zipfile.ZIP_STORED),
        ],
    )
    with pytest.raises(ZipImportError, match="collision"):
        import_forward_zip(coll_zp, tmp_path / "coll.sqlite", media_dir=tmp_path / "coll_media")

    # Encrypted ZIP entry (RuntimeError from zipfile) -> ZipImportError
    enc_zp = tmp_path / "encrypted.zip"
    _write_zip(enc_zp, [("chat.txt", b"secret", None, zipfile.ZIP_STORED)])

    def _raise_encrypted(*_a, **_kw):
        raise RuntimeError("File 'chat.txt' is encrypted, password required for extraction")

    monkeypatch.setattr(forward_zip, "read_zip_member_bounded", _raise_encrypted)
    with pytest.raises(ZipImportError, match="encrypted"):
        import_forward_zip(enc_zp, tmp_path / "enc.sqlite")
    monkeypatch.undo()

    # Corrupt deflate stream (zlib.error) -> ZipImportError
    corrupt_zp = tmp_path / "corrupt_deflate.zip"
    _write_zip(corrupt_zp, [("chat.txt", b"2026-12-01 10:00:00 A: hi", None, zipfile.ZIP_DEFLATED)])
    raw = bytearray(corrupt_zp.read_bytes())
    # Corrupt payload bytes inside local file entry
    idx = raw.find(b"chat.txt") + len(b"chat.txt")
    raw[idx : idx + 2] = b"\xff\xff"
    corrupt_zp.write_bytes(bytes(raw))
    with pytest.raises(ZipImportError):
        import_forward_zip(corrupt_zp, tmp_path / "corrupt.sqlite")


def test_import_forward_zip_url_timestamp_line_and_ref_boundaries(tmp_path: Path):
    txt = (
        "Alice 2026-12-01 10:00:00\n"
        "2026-12-01 10:05:00 https://example.com/docs\n"
        "See 11.png for details\n"
    ).encode("utf-8")
    zp = tmp_path / "boundary.zip"
    _write_zip(
        zp,
        [
            ("chat.txt", txt, None, zipfile.ZIP_DEFLATED),
            ("1.png", b"one", None, zipfile.ZIP_STORED),
        ],
    )
    db_path = tmp_path / "boundary.sqlite"
    import_forward_zip(zp, db_path, session_label="Boundary")
    msgs = ImportedArchiveReader(db_path).get_messages("Boundary")["messages"]
    assert len(msgs) == 1
    assert msgs[0]["sender"] == "Alice"
    assert "https://example.com/docs" in msgs[0]["body"]
    # 1.png must NOT falsely match "11.png"
    assert msgs[0]["attachments"] == []


def test_doc_parser_non_utf8_pdftotext_dash_flag_and_xlsx_budget(tmp_path: Path, monkeypatch):
    pdf = tmp_path / "-leading-dash.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(doc_parser, "_extract_pdf_via_pypdf", lambda _p: None)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/pdftotext" if name == "pdftotext" else None)

    recorded_cmds = []
    recorded_kwargs = []

    class _FakeProc:
        returncode = 0
        stdout = "Hello\ufffdPage\x0c"
        stderr = ""

    def _fake_run(cmd, **kwargs):
        recorded_cmds.append(cmd)
        recorded_kwargs.append(kwargs)
        return _FakeProc()

    monkeypatch.setattr(doc_parser.subprocess, "run", _fake_run)
    res = doc_parser.extract_document_text(pdf)
    assert res["status"] == "ok"
    assert "--" in recorded_cmds[0]
    assert recorded_kwargs[0]["encoding"] == "utf-8"
    assert recorded_kwargs[0]["errors"] == "replace"

    # Non-UTF-8 stderr on failure raises DocumentParseError -> status="error"
    class _FailProc:
        returncode = 1
        stdout = ""
        stderr = "Error:\ufffdcorrupt"

    monkeypatch.setattr(doc_parser.subprocess, "run", lambda *a, **kw: _FailProc())
    fail_res = doc_parser.extract_document_text(pdf)
    assert fail_res["status"] == "error"
    monkeypatch.undo()

    # .xlsx strict shared budget: sharedStrings consumes budget before sheet fails
    xlsx = _make_xlsx(
        tmp_path / "budget.xlsx",
        ["Alpha" * 20],
        [[[("s", "0")]]],
    )
    monkeypatch.setattr(doc_parser, "MAX_ZIP_UNCOMPRESSED", 150)
    res_budget = doc_parser.extract_document_text(xlsx)
    assert res_budget["status"] == "error"
    assert "exceeds" in res_budget["error"]


def test_emoticons_p1_plain_text_standalone_sysmsg_and_batch_lookup(tmp_path: Path):
    # msg_type=1 preserves plain text without sysmsg misclassification or XML parse errors
    for txt in ("Alice invited Bob to lunch", "<3 you", "Alice 拍了拍 Bob"):
        r = parse_rich_message(1, txt)
        assert r["kind"] == "text"
        assert r["parse_error"] is False

    # Standalone <revokemsg> and nested <msg><sysmsg><pat>
    r_rev = parse_rich_message(
        10002,
        "<revokemsg><session>wxid_alice</session><newmsgid>77</newmsgid><replacemsg>Recalled</replacemsg></revokemsg>",
    )
    assert r_rev["kind"] == "recall"
    assert r_rev["newmsgid"] == "77"

    r_nested_pat = parse_rich_message(
        10000,
        '<msg><sysmsg type="pat"><pat><fromusername>wxid_alice</fromusername><pattedusername>wxid_bob</pattedusername><template>pat</template></pat></sysmsg></msg>',
    )
    assert r_nested_pat["kind"] == "pat"
    assert r_nested_pat["from_user"] == "wxid_alice"

    # Quoted XML inside <refermsg><content> (both unescaped and escaped) strips CDN URLs and AES keys
    for inner_content in (
        '<msg><img aeskey="leak_aes" cdnurl="https://cdn.qpic.cn/secret?token=xyz"/></msg>',
        '&lt;msg&gt;&lt;img aeskey=&quot;leak_aes&quot; cdnurl=&quot;https://cdn.qpic.cn/secret?token=xyz&quot;/&gt;&lt;/msg&gt;',
    ):
        quote_nested = (
            "<msg><appmsg><type>57</type><title>Look</title>"
            "<refermsg><type>3</type><svrid>55</svrid><displayname>Alice</displayname>"
            f"<content>{inner_content}</content>"
            "</refermsg></appmsg></msg>"
        )
        r_qn = parse_rich_message(49, quote_nested)
        assert r_qn["kind"] == "quote_reply"
        assert r_qn["quoted_text"] == "[image]"
        assert "leak_aes" not in str(r_qn)
        assert "qpic.cn" not in str(r_qn)

    # EmoticonResolver.resolve_many chunks >999 MD5s safely without SQLite variable overflow
    db_dir = tmp_path / "batch_dec"
    emo_dir = db_dir / "emoticon"
    emo_dir.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(emo_dir / "emoticon.db")) as conn:
        conn.execute(
            "CREATE TABLE kNonStoreEmoticonTable (md5 TEXT PRIMARY KEY, desc TEXT, width INTEGER, height INTEGER);"
        )
        conn.executemany(
            "INSERT INTO kNonStoreEmoticonTable VALUES (?, ?, 120, 120);",
            [(f"md5_{i:04d}", f"Sticker {i}") for i in range(1200)],
        )
        conn.commit()
    resolver = EmoticonResolver(db_dir)
    resolved = resolver.resolve_many([f"md5_{i:04d}" for i in range(1250)])
    assert len(resolved) == 1200
    assert resolved["md5_1199"]["description"] == "Sticker 1199"


def test_opus_non_numeric_sample_rate_raises_opus_decode_error():
    stream = _build_opus_raw([b"\xf8\xff\xfe"])
    for bad_rate in ("not_int", None, True):
        with pytest.raises(opus_audio.OpusDecodeError, match="Invalid Opus sample_rate"):
            opus_audio.decode_opus_raw_to_wav(stream, sample_rate=bad_rate, libopus=_FakeLibOpus())  # type: ignore[arg-type]

