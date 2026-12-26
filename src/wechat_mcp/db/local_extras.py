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

"""Read-only readers for decrypted group solitaires (solitaire.db) and friend requests (general.db)."""
from __future__ import annotations

import contextlib
import hashlib
import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("wechat_mcp.db.local_extras")

_SOLITAIRE_TABLE_RE = re.compile(r"^Solitaire_([0-9a-fA-F]{32})$")

_FMESSAGE_SCENE_LABELS: Dict[int, str] = {
    1: "qq_search",
    3: "wechat_id_search",
    6: "friend_verify",
    10: "mobile_contacts",
    13: "mobile_contacts",
    14: "group_chat",
    15: "phone_search",
    17: "contact_card",
    18: "nearby",
    25: "drift_bottle",
    30: "qr_code",
}


def _coerce_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _fmt_time(ts: int) -> str:
    if not ts:
        return ""
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(ts)))
    except (OverflowError, OSError, ValueError):
        return ""


def _read_varint(buf: bytes, pos: int, end: int) -> Optional[Tuple[int, int]]:
    val = 0
    shift = 0
    while pos < end and shift < 70:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return None


def _extract_fmessage_detail_text(buf: Any) -> str:
    """Extract greeting text from FMessageTable.fmessage_detail_buf_ (field 1 -> sub-field 2)."""
    if not isinstance(buf, (bytes, bytearray, memoryview)):
        return ""
    data = bytes(buf)
    if not data or len(data) > 65536:
        return ""

    pos = 0
    end = len(data)
    while pos < end:
        tag_res = _read_varint(data, pos, end)
        if tag_res is None:
            return ""
        tag, pos = tag_res
        fno = tag >> 3
        wt = tag & 7
        if wt == 0:
            v = _read_varint(data, pos, end)
            if v is None:
                return ""
            _, pos = v
        elif wt == 1:
            pos += 8
        elif wt == 2:
            ln_res = _read_varint(data, pos, end)
            if ln_res is None:
                return ""
            ln, pos = ln_res
            if ln < 0 or pos + ln > end:
                return ""
            chunk = data[pos : pos + ln]
            pos += ln
            if fno == 1 and ln > 0:
                sp = 0
                se = len(chunk)
                while sp < se:
                    st = _read_varint(chunk, sp, se)
                    if st is None:
                        break
                    s_tag, sp = st
                    sf = s_tag >> 3
                    sw = s_tag & 7
                    if sw == 0:
                        sv = _read_varint(chunk, sp, se)
                        if sv is None:
                            break
                        _, sp = sv
                    elif sw == 1:
                        sp += 8
                    elif sw == 2:
                        sl = _read_varint(chunk, sp, se)
                        if sl is None:
                            break
                        s_ln, sp = sl
                        if s_ln < 0 or sp + s_ln > se:
                            break
                        s_chunk = chunk[sp : sp + s_ln]
                        sp += s_ln
                        if sf == 2 and s_ln > 0:
                            text = s_chunk.decode("utf-8", errors="replace").strip()
                            if text:
                                return text
                    elif sw == 5:
                        sp += 4
                    else:
                        break
        elif wt == 5:
            pos += 4
        else:
            return ""
    return ""


def _load_contact_maps(decrypted_dir: Path) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    """Return (username -> display_name, md5(username) -> (username, display_name))."""
    names: Dict[str, str] = {}
    md5_map: Dict[str, Tuple[str, str]] = {}

    contact_db = decrypted_dir / "contact" / "contact.db"
    if not contact_db.is_symlink() and contact_db.is_file():
        try:
            with contextlib.closing(
                sqlite3.connect(f"{contact_db.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
            ) as db:
                db.execute("PRAGMA query_only = ON;")
                for uname, nick, remark, alias in db.execute(
                    "SELECT username, nick_name, remark, alias FROM contact;"
                ):
                    if not uname:
                        continue
                    disp = (remark or nick or alias or uname).strip()
                    names[uname] = disp
                    md5_map[hashlib.md5(uname.encode("utf-8")).hexdigest().lower()] = (uname, disp)
        except sqlite3.Error as exc:
            logger.debug("Failed loading contact map for local_extras: %s", exc)

    session_db = decrypted_dir / "session" / "session.db"
    if not session_db.is_symlink() and session_db.is_file():
        try:
            with contextlib.closing(
                sqlite3.connect(f"{session_db.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
            ) as db:
                db.execute("PRAGMA query_only = ON;")
                for (uname,) in db.execute("SELECT username FROM SessionTable;"):
                    if not uname:
                        continue
                    disp = names.get(uname, uname)
                    h = hashlib.md5(uname.encode("utf-8")).hexdigest().lower()
                    md5_map.setdefault(h, (uname, disp))
        except sqlite3.Error as exc:
            logger.debug("Failed loading session map for local_extras: %s", exc)

    return names, md5_map


class SolitaireReader:
    """Read-only reader for decrypted WeChat group solitaires (solitaire/solitaire.db)."""

    def __init__(self, decrypted_dir: Optional[Path | str]) -> None:
        self.decrypted_dir = Path(decrypted_dir) if decrypted_dir else Path("decrypted")
        self.db_path = self.decrypted_dir / "solitaire" / "solitaire.db"

    def _connect(self) -> Optional[sqlite3.Connection]:
        if self.db_path.is_symlink() or self.db_path.parent.is_symlink() or not self.db_path.is_file():
            return None
        try:
            conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
            conn.execute("PRAGMA query_only = ON;")
            return conn
        except sqlite3.Error:
            return None

    def list_solitaires(
        self,
        *,
        chat: Optional[str] = None,
        query: Optional[str] = None,
        since: int = 0,
        until: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        eff_limit = max(1, min(int(limit), 200))
        eff_offset = max(0, int(offset))
        empty = {
            "schema": "wechat.core.v1",
            "solitaires": [],
            "total": 0,
            "offset": eff_offset,
            "limit": eff_limit,
            "has_more": False,
            "freshness": int(time.time()),
        }
        conn = self._connect()
        if conn is None:
            return empty

        _, md5_map = _load_contact_maps(self.decrypted_dir)
        chat_filter = (chat or "").strip().lower()
        q_filter = (query or "").strip().lower()

        records: List[Dict[str, Any]] = []
        try:
            all_tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
            }
            for tname in sorted(all_tables):
                m = _SOLITAIRE_TABLE_RE.fullmatch(tname)
                if not m:
                    continue
                chat_hash = m.group(1).lower()
                chatroom, chat_name = md5_map.get(chat_hash, (f"chat_{chat_hash}", f"chat_{chat_hash}"))

                valid_table = f"SolitaireValid_{chat_hash}"
                fold_table = f"SolitaireFold_{chat_hash}"
                valid_entries: List[Dict[str, Any]] = []
                if valid_table in all_tables:
                    try:
                        for title, valid_flag, local_id, create_time in conn.execute(
                            f'SELECT title, valid, local_id, create_time FROM "{valid_table}" ORDER BY create_time DESC LIMIT 50;'
                        ):
                            valid_entries.append(
                                {
                                    "title": _coerce_text(title).strip(),
                                    "valid": bool(valid_flag),
                                    "local_id": int(local_id or 0),
                                    "create_time": int(create_time or 0),
                                    "time": _fmt_time(int(create_time or 0)),
                                }
                            )
                    except sqlite3.Error:
                        pass

                fold_count = 0
                if fold_table in all_tables:
                    try:
                        row_cnt = conn.execute(f'SELECT COUNT(*) FROM "{fold_table}";').fetchone()
                        fold_count = int(row_cnt[0] or 0) if row_cnt else 0
                    except sqlite3.Error:
                        pass

                try:
                    cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tname}");').fetchall()]
                    has_sid = "sid" in cols
                    select_cols = "header, footer, content, solitaire_string, active_time" + (", sid" if has_sid else "")
                    rows = conn.execute(f'SELECT {select_cols} FROM "{tname}";').fetchall()
                except sqlite3.Error:
                    continue

                for r in rows:
                    header = _coerce_text(r[0]).strip()
                    footer = _coerce_text(r[1]).strip()
                    content = _coerce_text(r[2]).strip()
                    sol_str = _coerce_text(r[3]).strip()
                    active_time = int(r[4] or 0)
                    sid = _coerce_text(r[5]).strip() if (has_sid and len(r) > 5) else ""

                    if since and active_time < int(since):
                        continue
                    if until is not None and active_time > int(until):
                        continue
                    if chat_filter and chat_filter not in chatroom.lower() and chat_filter not in chat_name.lower():
                        continue

                    body_text = sol_str or content
                    lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
                    haystack = " ".join([chatroom, chat_name, header, footer, body_text]).lower()
                    if q_filter and q_filter not in haystack:
                        continue

                    rec: Dict[str, Any] = {
                        "chatroom": chatroom,
                        "chat_name": chat_name,
                        "table_hash": chat_hash,
                        "header": header,
                        "footer": footer,
                        "content": body_text,
                        "items": lines,
                        "item_count": len(lines),
                        "active_time": active_time,
                        "time": _fmt_time(active_time),
                        "valid_entries": valid_entries,
                        "fold_count": fold_count,
                    }
                    if sid:
                        rec["sid"] = sid
                    records.append(rec)
        except sqlite3.Error:
            return empty
        finally:
            conn.close()

        records.sort(key=lambda item: (item["active_time"], item["chatroom"]), reverse=True)
        page = records[eff_offset : eff_offset + eff_limit]
        return {
            "schema": "wechat.core.v1",
            "solitaires": page,
            "total": len(records),
            "offset": eff_offset,
            "limit": eff_limit,
            "has_more": eff_offset + eff_limit < len(records),
            "freshness": int(time.time()),
        }


class FriendRequestReader:
    """Read-only reader for decrypted WeChat friend requests (general/general.db FMessageTable)."""

    def __init__(self, decrypted_dir: Optional[Path | str]) -> None:
        self.decrypted_dir = Path(decrypted_dir) if decrypted_dir else Path("decrypted")
        self.db_path = self.decrypted_dir / "general" / "general.db"

    def _connect(self) -> Optional[sqlite3.Connection]:
        if self.db_path.is_symlink() or self.db_path.parent.is_symlink() or not self.db_path.is_file():
            return None
        try:
            conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
            conn.execute("PRAGMA query_only = ON;")
            conn.text_factory = bytes
            return conn
        except sqlite3.Error:
            return None

    def list_requests(
        self,
        *,
        direction: str = "all",
        query: Optional[str] = None,
        since: int = 0,
        until: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        eff_limit = max(1, min(int(limit), 200))
        eff_offset = max(0, int(offset))
        dir_norm = (direction or "all").strip().lower()
        if dir_norm not in ("all", "incoming", "outgoing"):
            raise ValueError(f"Unsupported direction: {direction!r}; expected 'all', 'incoming', or 'outgoing'")

        empty = {
            "schema": "wechat.core.v1",
            "requests": [],
            "total": 0,
            "offset": eff_offset,
            "limit": eff_limit,
            "has_more": False,
            "freshness": int(time.time()),
        }
        conn = self._connect()
        if conn is None:
            return empty

        contact_names, _ = _load_contact_maps(self.decrypted_dir)
        q_filter = (query or "").strip().lower()

        try:
            tables = {
                _coerce_text(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
            }
            if "FMessageTable" not in tables:
                return empty

            clauses: List[str] = []
            params: List[Any] = []
            if dir_norm == "incoming":
                clauses.append("COALESCE(is_sender_, 0) = 0")
            elif dir_norm == "outgoing":
                clauses.append("COALESCE(is_sender_, 0) = 1")
            if since:
                clauses.append("timestamp_ >= ?")
                params.append(int(since))
            if until is not None:
                clauses.append("timestamp_ <= ?")
                params.append(int(until))

            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = conn.execute(
                f"""
                SELECT user_name_, type_, timestamp_, content_, is_sender_, scene_, remark_, fmessage_detail_buf_
                FROM FMessageTable
                {where_sql}
                ORDER BY timestamp_ DESC
                """,
                params,
            ).fetchall()
        except sqlite3.Error:
            return empty
        finally:
            conn.close()

        items: List[Dict[str, Any]] = []
        for r in rows:
            username = _coerce_text(r[0]).strip()
            msg_type = int(r[1] or 0)
            ts = int(r[2] or 0)
            content = _coerce_text(r[3]).strip()
            is_sender = bool(r[4])
            scene = int(r[5] or 0)
            remark = _coerce_text(r[6]).strip()
            if not content:
                content = _extract_fmessage_detail_text(r[7])

            display_name = remark or contact_names.get(username, username)
            item_dir = "outgoing" if is_sender else "incoming"
            scene_name = _FMESSAGE_SCENE_LABELS.get(scene, f"scene_{scene}")

            if q_filter:
                haystack = " ".join([username, display_name, remark, content, scene_name]).lower()
                if q_filter not in haystack:
                    continue

            items.append(
                {
                    "username": username,
                    "display_name": display_name,
                    "direction": item_dir,
                    "is_sender": is_sender,
                    "content": content,
                    "remark": remark,
                    "scene": scene,
                    "scene_name": scene_name,
                    "type": msg_type,
                    "timestamp": ts,
                    "time": _fmt_time(ts),
                }
            )

        page = items[eff_offset : eff_offset + eff_limit]
        return {
            "schema": "wechat.core.v1",
            "requests": page,
            "total": len(items),
            "offset": eff_offset,
            "limit": eff_limit,
            "has_more": eff_offset + eff_limit < len(items),
            "freshness": int(time.time()),
        }
