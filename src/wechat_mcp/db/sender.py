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

"""Multi-shard sender resolution mapping (shard, real_sender_id) -> username -> contact directory."""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("wechat_mcp.db.sender")


class SenderResolver:
    """Caches per-shard Name2Id mappings and contact.db directory.

    Resolves sender username and friendly display names cleanly without cross-shard collisions.
    """

    def __init__(self, db_root: Path | str):
        self.db_root = Path(db_root)
        self.contact_db = self.db_root / "contact" / "contact.db"
        self.msg_dir = self.db_root / "message"
        self._lock = threading.RLock()
        self._name2id_cache: Dict[str, Dict[int, str]] = {}
        self._contact_cache: Dict[str, Dict[str, str]] = {}
        self._loaded = False
        self._source_state: Tuple[Tuple[Path, int, int, int, int], ...] = ()

    def _discover_message_shards(self) -> List[Tuple[str, Path]]:
        if not self.msg_dir.exists():
            return []
        shards: List[Tuple[int, int, str, Path]] = []
        for p in self.msg_dir.iterdir():
            if p.is_symlink():
                continue
            m = re.fullmatch(r"message_([0-9]+)\.db", p.name)
            if m:
                idx = int(m.group(1))
                key = "main" if idx == 0 else f"shard_{idx}"
                shards.append((0, idx, key, p))
                continue
            bm = re.fullmatch(r"biz_message_([0-9]+)\.db", p.name)
            if bm:
                idx = int(bm.group(1))
                shards.append((1, idx, f"biz_{idx}", p))
        shards.sort(key=lambda x: (x[0], x[1]))
        return [(key, p) for _, _, key, p in shards]

    def _compute_source_state(self) -> Tuple[Tuple[Path, int, int, int, int], ...]:
        targets: List[Path] = [self.contact_db]
        targets.extend(p for _, p in self._discover_message_shards())
        fps: List[Tuple[Path, int, int, int, int]] = []
        for p in targets:
            try:
                st = os.stat(p)
                fps.append((p, int(st.st_dev), int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                fps.append((p, 0, 0, -1, -1))
        return tuple(fps)

    def reload(self) -> None:
        """Reload contact and Name2Id caches via atomic dict swap under lock."""
        with self._lock:
            new_contacts = self._read_contacts()
            new_name2id = self._read_all_name2id()
            new_state = self._compute_source_state()
            self._contact_cache = new_contacts
            self._name2id_cache = new_name2id
            self._source_state = new_state
            self._loaded = True

    def reload_if_changed(self) -> bool:
        """Reload contact/Name2Id caches only when disk files changed."""
        with self._lock:
            if not self._loaded or self._compute_source_state() != self._source_state:
                self.reload()
                return True
            return False

    def _ensure_loaded(self) -> None:
        with self._lock:
            if not self._loaded:
                self.reload()

    def snapshot_contacts(self) -> Dict[str, Dict[str, str]]:
        """Return a thread-safe shallow snapshot of the contact directory."""
        with self._lock:
            self.reload_if_changed()
            return {uname: dict(info) for uname, info in self._contact_cache.items()}

    def snapshot_name2id(self) -> Dict[str, Dict[int, str]]:
        """Return a thread-safe shallow snapshot of per-shard Name2Id mappings."""
        with self._lock:
            self.reload_if_changed()
            return {k: dict(v) for k, v in self._name2id_cache.items()}

    def _read_contacts(self) -> Dict[str, Dict[str, str]]:
        contacts: Dict[str, Dict[str, str]] = {}
        if not self.contact_db.exists():
            return contacts

        try:
            with contextlib.closing(
                sqlite3.connect(
                    f"{self.contact_db.resolve().as_uri()}?mode=ro",
                    uri=True,
                    timeout=15.0,
                )
            ) as db:
                db.execute("PRAGMA busy_timeout = 15000;")
                db.row_factory = sqlite3.Row
                cur = db.execute("SELECT username, nick_name, remark, alias FROM contact;")
                for r in cur.fetchall():
                    uname = r["username"]
                    if uname:
                        contacts[uname] = {
                            "nick_name": r["nick_name"] or "",
                            "remark": r["remark"] or "",
                            "alias": r["alias"] or "",
                        }
        except Exception as e:
            logger.debug("Failed to load contact.db: %s", e)
        return contacts

    def _read_all_name2id(self) -> Dict[str, Dict[int, str]]:
        name2id: Dict[str, Dict[int, str]] = {}
        shards = self._discover_message_shards()
        if not shards:
            return name2id

        for schema_key, shard_file in shards:
            shard_mapping: Dict[int, str] = {}
            try:
                with contextlib.closing(
                    sqlite3.connect(
                        f"{shard_file.resolve().as_uri()}?mode=ro",
                        uri=True,
                        timeout=15.0,
                    )
                ) as db:
                    db.execute("PRAGMA busy_timeout = 15000;")
                    cur = db.execute("SELECT rowid, user_name FROM Name2Id;")
                    for r in cur.fetchall():
                        shard_mapping[r[0]] = r[1]
            except sqlite3.OperationalError:
                pass  # Shard might not have Name2Id table
            except Exception as e:
                logger.debug("Error reading Name2Id from %s: %s", shard_file, e)

            # Map under both schema label ('main', 'shard_1', 'biz_0') and filename ('message_0.db', 'biz_message_0.db')
            name2id[schema_key] = shard_mapping
            name2id[shard_file.name] = shard_mapping
        return name2id

    def resolve_sender_wxid(self, shard_tag: Optional[str], real_sender_id: int) -> str:
        """Map (shard, real_sender_id) to wxid. Fallback to str(real_sender_id)."""
        with self._lock:
            self._ensure_loaded()
            if not shard_tag or not isinstance(shard_tag, str):
                shard_tag = "main"
            mapping = self._name2id_cache.get(shard_tag, {})
            # If not found directly, also try normalized keys
            if real_sender_id in mapping:
                return mapping[real_sender_id]

            # Check if shard_tag is a filename or schema
            candidates = [shard_tag]
            if shard_tag.startswith("shard_"):
                candidates.append(shard_tag.replace("shard_", "message_", 1) + ".db")
            elif shard_tag.startswith("biz_"):
                candidates.append(shard_tag.replace("biz_", "biz_message_", 1) + ".db")
            for key in candidates:
                if key in self._name2id_cache and real_sender_id in self._name2id_cache[key]:
                    return self._name2id_cache[key][real_sender_id]

            return str(real_sender_id)

    def resolve_display_name(self, username: str) -> str:
        """Resolve wxid to remark > nick_name > alias > username."""
        with self._lock:
            self._ensure_loaded()
            info = self._contact_cache.get(username)
            if not info:
                return username
            return info["remark"] or info["nick_name"] or info["alias"] or username

    def resolve(self, shard_tag: Optional[str], real_sender_id: int) -> Tuple[str, str]:
        """Return tuple of (sender_wxid, display_name) from a consistent cache generation."""
        with self._lock:
            if not shard_tag or not isinstance(shard_tag, str):
                shard_tag = "main"
            wxid = self.resolve_sender_wxid(shard_tag, real_sender_id)
            display = self.resolve_display_name(wxid)
            return wxid, display
