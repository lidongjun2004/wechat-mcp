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

"""Local-first media resolver, exporter, and container decoder for WeChat 4.x.

Resolves local images, videos, files, and SILK voice notes from decrypted
``hardlink.db`` + ``message/media_*.db`` and local WeChat attachment folders
without modifying source bytes or exposing encryption keys.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from wechat_mcp.crypto.image_keys import derive_v2_image_keys
from wechat_mcp.db.doc_parser import extract_document_text
from wechat_mcp.db.media_crypto import (
    MAX_AUDIO_BYTES,
    MAX_MEDIA_BYTES,
    MediaDecodeError,
    decode_audio_to_wav,
    decode_dat_bytes,
    detect_dat_container,
    parse_image_format_and_dimensions,
)
from wechat_mcp.db.media_output import MediaScope, publish_media
from wechat_mcp.db.opus_audio import is_opus_raw_v1
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.db.shards import md5_table

logger = logging.getLogger("wechat_mcp.db.media")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool) or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_subpath(allowed_root: Path, *parts: str) -> Optional[Path]:
    """Resolve relative segments strictly within *allowed_root* without following symlinks."""
    if allowed_root.is_symlink() or not allowed_root.is_dir():
        return None
    try:
        root_resolved = allowed_root.resolve()
    except OSError:
        return None

    curr = allowed_root
    for part in parts:
        if not isinstance(part, str) or not part or "\x00" in part:
            return None
        try:
            if part.startswith(("/", "\\")) or "\\" in part or Path(part).is_absolute():
                return None
            rel = Path(part)
        except (ValueError, OSError):
            return None
        if ".." in rel.parts:
            return None
        for seg in rel.parts:
            if seg in ("", "."):
                continue
            curr = curr / seg
            try:
                if curr.is_symlink():
                    return None
            except (ValueError, OSError):
                return None

    try:
        resolved = curr.resolve()
        if not resolved.is_relative_to(root_resolved):
            return None
        if curr.is_symlink() or not curr.is_file():
            return None
    except (ValueError, OSError):
        return None
    return curr


def _read_file_safe(path: Path, max_bytes: int) -> bytes:
    if path.is_symlink():
        raise MediaDecodeError("Symlinked media file is not permitted")
    fd = os.open(
        path,
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0),
    )
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise MediaDecodeError("Media path is not a regular file")
        if info.st_size > max_bytes:
            raise MediaDecodeError("Media file exceeds maximum allowed size")
        data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise MediaDecodeError("Media file exceeds maximum allowed size")
        after = os.fstat(fh.fileno())
        if (
            (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            != (len(data), after.st_mtime_ns, after.st_ctime_ns)
            or not os.path.samestat(info, path.lstat())
        ):
            raise MediaDecodeError("Media changed during read")
        return data


def _peek_dat_header(path: Path) -> Tuple[int, str]:
    if path.is_symlink():
        raise OSError("Symlink not permitted")
    fd = os.open(
        path,
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0),
    )
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError("Not a regular file")
        head = fh.read(16)
        return info.st_size, detect_dat_container(head)


def _safe_token(value: str, fallback: str = "item") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(value or "")).strip("._")
    return cleaned[:96] if cleaned else fallback


def _int_attr(el: Optional[ET.Element], name: str) -> int:
    if el is None:
        return 0
    try:
        return int(el.get(name) or 0)
    except (TypeError, ValueError):
        return 0


def _int_text(root: ET.Element, xpath: str) -> int:
    try:
        return int((root.findtext(xpath) or "").strip() or 0)
    except (TypeError, ValueError):
        return 0


def _image_variant(filename: str) -> Tuple[int, str]:
    lower = filename.lower()
    if lower.endswith("_h.dat"):
        return (0, "hd")
    if lower.endswith("_t.dat"):
        return (2, "thumb")
    return (1, "standard")


def _format_extension(fmt: str) -> str:
    mapping = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "GIF": ".gif",
        "WEBP": ".webp",
        "BMP": ".bmp",
        "WXGF": ".wxgf",
    }
    return mapping.get(fmt.upper(), ".bin")


class MediaManager:
    """Resolve, inspect, export, and decode locally stored WeChat chat media."""

    def __init__(
        self,
        reader: HistoryReader,
        wechat_base_dir: Optional[Path | str] = None,
        media_export_dir: Optional[Path | str] = None,
        decoded_image_dir: Optional[Path | str] = None,
        audio_export_dir: Optional[Path | str] = None,
        image_aes_key: Optional[str] = None,
        image_xor_key: Optional[int] = None,
        keys_file: Optional[Path | str] = None,
        *,
        account_id: str | None = None,
    ) -> None:
        self.reader = reader
        raw_db_dir = getattr(reader, "db_dir", None)
        self._db_dir: Optional[Path] = Path(raw_db_dir) if raw_db_dir is not None else None
        if wechat_base_dir is not None:
            self.wechat_base_dir: Optional[Path] = Path(wechat_base_dir).expanduser()
        elif self._db_dir is not None and self._db_dir.name == "db_storage":
            self.wechat_base_dir = self._db_dir.parent
        else:
            self.wechat_base_dir = None

        self._output_scope = MediaScope(self.wechat_base_dir, self._db_dir, account_id)
        base_share = Path.home() / ".local/share/wechat-mcp"
        self.media_export_dir = Path(media_export_dir).expanduser() if media_export_dir else base_share / "media_export"
        self.decoded_image_dir = Path(decoded_image_dir).expanduser() if decoded_image_dir else base_share / "decoded_images"
        self.audio_export_dir = Path(audio_export_dir).expanduser() if audio_export_dir else base_share / "decoded_audio"
        self.image_aes_key = image_aes_key
        self.image_xor_key = image_xor_key
        self.keys_file = Path(keys_file).expanduser() if keys_file else None
        self._derived_image_keys_loaded = False
        self._derived_image_keys: Optional[Dict[str, Any]] = None

    def _get_derived_image_keys(self) -> Optional[Dict[str, Any]]:
        if not self._derived_image_keys_loaded:
            self._derived_image_keys_loaded = True
            self._derived_image_keys = derive_v2_image_keys(self.wechat_base_dir)
        return self._derived_image_keys

    def _read_keys_json(self) -> Dict[str, Any]:
        if self.keys_file and not self.keys_file.is_symlink() and self.keys_file.is_file():
            try:
                raw = _read_file_safe(self.keys_file, 1024 * 1024).decode("utf-8")
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError, UnicodeDecodeError, MediaDecodeError):
                pass
        return {}

    def _hardlink_db_path(self) -> Optional[Path]:
        if self._db_dir is None:
            return None
        return self._db_dir / "hardlink" / "hardlink.db"

    def _media_db_paths(self) -> List[Path]:
        if self._db_dir is None:
            return []
        msg_dir = self._db_dir / "message"
        if msg_dir.is_symlink() or not msg_dir.is_dir():
            return []
        return sorted(p for p in msg_dir.glob("media_*.db") if p.is_file() and not p.is_symlink())

    def _resolve_aes_key(self) -> Optional[str]:
        if self.image_aes_key:
            return self.image_aes_key
        env_key = os.environ.get("WECHAT_IMAGE_AES_KEY")
        if env_key:
            return env_key
        data = self._read_keys_json()
        val = data.get("_image_aes_key") or data.get("image_aes_key")
        if isinstance(val, str) and val.strip():
            return val.strip()
        derived = self._get_derived_image_keys()
        if derived and isinstance(derived.get("image_aes_key"), str):
            return derived["image_aes_key"]
        return None

    def _resolve_explicit_xor_key(self) -> Optional[int]:
        if self.image_xor_key is not None:
            return self.image_xor_key & 0xFF
        raw = os.environ.get("WECHAT_IMAGE_XOR_KEY")
        if raw and raw.strip():
            try:
                return int(raw.strip(), 0) & 0xFF
            except ValueError as exc:
                raise MediaDecodeError("Invalid WECHAT_IMAGE_XOR_KEY environment value") from exc
        return None

    def _resolve_xor_key(self) -> Optional[int]:
        explicit = self._resolve_explicit_xor_key()
        if explicit is not None:
            return explicit
        data = self._read_keys_json()
        raw_json_xor = data.get("_image_xor_key")
        if raw_json_xor is None:
            raw_json_xor = data.get("image_xor_key")
        if raw_json_xor is not None and raw_json_xor != "":
            try:
                return int(str(raw_json_xor).strip(), 0) & 0xFF
            except ValueError as exc:
                raise MediaDecodeError("Invalid keys.json image_xor_key value") from exc
        derived = self._get_derived_image_keys()
        if derived and derived.get("image_xor_key") is not None:
            return int(derived["image_xor_key"]) & 0xFF
        return None

    @staticmethod
    def parse_media_reference(msg: Dict[str, Any]) -> Dict[str, Any]:
        """Extract media kind, MD5 candidates, and expected byte size from a message row."""
        base_type = _safe_int(msg.get("type"), 0)
        raw_content = msg.get("content")
        if isinstance(raw_content, bytes):
            content = raw_content.decode("utf-8", errors="replace")
        else:
            content = str(raw_content or "")
        idx = content.find("<")
        root: Optional[ET.Element] = None
        if idx >= 0:
            try:
                root = ET.fromstring(content[idx:])
            except (ET.ParseError, RecursionError, ValueError):
                root = None

        if base_type == 3:
            img = root.find(".//img") if root is not None else None
            md5 = (img.get("md5") if img is not None else "") or ""
            if not md5 and root is not None:
                md5 = root.findtext(".//md5") or ""
            md5 = md5.strip()
            expected = (
                _int_attr(img, "hdlength")
                or _int_attr(img, "length")
                or _int_attr(img, "cdnthumblength")
            )
            return {
                "is_media": True,
                "media_type": "image",
                "md5_candidates": [md5] if md5 else [],
                "expected_size": expected,
                "hd_size": _int_attr(img, "hdlength"),
                "title": "",
            }

        if base_type == 34:
            voice = root.find(".//voicemsg") if root is not None else None
            md5 = ((voice.get("voicemd5") if voice is not None else "") or "").strip()
            expected = _int_attr(voice, "length") or _int_attr(voice, "silklength")
            duration_ms = _int_attr(voice, "voicelength")
            return {
                "is_media": True,
                "media_type": "audio",
                "md5_candidates": [md5] if md5 else [],
                "expected_size": expected,
                "duration_ms": duration_ms,
                "title": "",
            }

        if base_type == 43:
            vid = root.find(".//videomsg") if root is not None else None
            rawmd5 = ((vid.get("rawmd5") if vid is not None else "") or "").strip()
            md5 = ((vid.get("md5") if vid is not None else "") or "").strip()
            cands = []
            for m in (rawmd5, md5):
                if m and m not in cands:
                    cands.append(m)
            expected = _int_attr(vid, "rawlength") or _int_attr(vid, "length")
            return {
                "is_media": True,
                "media_type": "video",
                "md5_candidates": cands,
                "expected_size": expected,
                "title": "",
            }

        if base_type == 49 and root is not None:
            app_type = (root.findtext(".//appmsg/type") or "").strip()
            appattach = root.find(".//appattach")
            totallen = _int_text(root, ".//appattach/totallen") or _int_text(root, ".//totallen")
            fileext = (root.findtext(".//appattach/fileext") or root.findtext(".//fileext") or "").strip()
            md5 = (root.findtext(".//appattach/md5") or root.findtext(".//md5") or "").strip()
            if app_type == "6" or (appattach is not None and (totallen > 0 or fileext or md5)):
                title = (root.findtext(".//appmsg/title") or "").strip()
                return {
                    "is_media": True,
                    "media_type": "file",
                    "md5_candidates": [md5] if md5 else [],
                    "expected_size": totallen,
                    "title": title,
                }

        return {"is_media": False, "media_type": "other", "md5_candidates": [], "expected_size": 0, "title": ""}

    def _query_hardlink_candidates(
        self,
        media_type: str,
        md5_list: List[str],
        session: str,
        create_time: int,
        file_title: str = "",
    ) -> List[Dict[str, Any]]:
        """Resolve local file candidates via hardlink.db and fallback disk conventions."""
        if not md5_list and media_type not in ("image", "video", "file"):
            return []

        table_map = {
            "image": ("image_hardlink_info_v4", "Img"),
            "video": ("video_hardlink_info_v4", "Video"),
            "file": ("file_hardlink_info_v4", "File"),
        }
        if media_type not in table_map:
            return []

        hl_table, attach_sub = table_map[media_type]
        hl_path = self._hardlink_db_path()
        resources: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()

        if (
            hl_path is not None
            and not hl_path.is_symlink()
            and not hl_path.parent.is_symlink()
            and hl_path.is_file()
            and md5_list
        ):
            try:
                with contextlib.closing(
                    sqlite3.connect(f"{hl_path.resolve().as_uri()}?mode=ro", uri=True)
                ) as db:
                    db.row_factory = sqlite3.Row
                    tables = {
                        r[0]
                        for r in db.execute(
                            "SELECT name FROM sqlite_master WHERE type='table';"
                        ).fetchall()
                    }
                    dir2id: Dict[int, str] = {}
                    if "dir2id" in tables:
                        for r in db.execute("SELECT rowid, username FROM dir2id;").fetchall():
                            if r[0] is not None and r[1] is not None:
                                try:
                                    dir2id[int(r[0])] = str(r[1])
                                except (TypeError, ValueError):
                                    continue
                    if hl_table in tables:
                        placeholders = ",".join("?" for _ in md5_list)
                        rows = db.execute(
                            f"SELECT _rowid_, md5, file_name, file_size, dir1, dir2, type "
                            f"FROM {hl_table} WHERE md5 IN ({placeholders});",
                            md5_list,
                        ).fetchall()
                        base_ok = (
                            self.wechat_base_dir is not None
                            and not self.wechat_base_dir.is_symlink()
                            and not (self.wechat_base_dir / "msg").is_symlink()
                        )
                        for r in rows:
                            fname = r["file_name"] or ""
                            if isinstance(fname, bytes):
                                fname = fname.decode("utf-8", errors="replace")
                            if not fname:
                                continue
                            d1 = dir2id.get(r["dir1"], "")
                            d2 = dir2id.get(r["dir2"], "")
                            disk_path: Optional[Path] = None
                            if base_ok and self.wechat_base_dir is not None:
                                msg_root = self.wechat_base_dir / "msg"
                                cand_specs: List[Tuple[Path, Tuple[str, ...]]] = []
                                if media_type == "image" and d1 and d2:
                                    attach_root = msg_root / "attach"
                                    cand_specs.append((attach_root, (d1, d2, "Img", fname)))
                                    cand_specs.append((attach_root, (d1, d2, fname)))
                                elif media_type == "video":
                                    if d1:
                                        cand_specs.append((msg_root / "video", (d1, fname)))
                                    if d1 and d2:
                                        cand_specs.append((msg_root / "attach", (d1, d2, "Video", fname)))
                                elif media_type == "file":
                                    if d1:
                                        cand_specs.append((msg_root / "file", (d1, fname)))
                                    if d1 and d2:
                                        cand_specs.append((msg_root / "attach", (d1, d2, "File", fname)))
                                for allowed_root, segs in cand_specs:
                                    cand = _safe_subpath(allowed_root, *segs)
                                    if cand is not None:
                                        disk_path = cand
                                        break
                            rank, variant = (
                                _image_variant(fname)
                                if media_type == "image"
                                else (1, media_type)
                            )
                            container: Optional[str] = None
                            actual_size = _safe_int(r["file_size"], 0)
                            if disk_path is not None:
                                try:
                                    if media_type == "image":
                                        actual_size, container = _peek_dat_header(disk_path)
                                    else:
                                        actual_size, _ = _peek_dat_header(disk_path)
                                    seen_paths.add(str(disk_path))
                                except OSError:
                                    disk_path = None
                                    container = None
                            res_id = f"{media_type}:{r['md5']}:{fname}"
                            resources.append(
                                {
                                    "resource_id": res_id,
                                    "kind": media_type,
                                    "variant": variant,
                                    "file_name": fname,
                                    "md5": r["md5"],
                                    "exists_locally": disk_path is not None,
                                    "size": actual_size,
                                    "encrypted_container": container,
                                    "_rank": rank,
                                    "_indexed_size": _safe_int(r["file_size"]),
                                    "_path": disk_path,
                                }
                            )
            except sqlite3.Error as exc:
                logger.debug("Error querying hardlink.db: %s", exc)

        # Fallback: direct disk probe under msg/attach/<chat_md5>/<YYYY-MM>/Img/
        if (
            media_type == "image"
            and self.wechat_base_dir is not None
            and not self.wechat_base_dir.is_symlink()
            and not (self.wechat_base_dir / "msg").is_symlink()
            and md5_list
            and session
        ):
            chat_md5 = hashlib.md5(session.encode("utf-8")).hexdigest()
            ym_candidates = []
            if create_time > 0:
                try:
                    ym_candidates.append(datetime.datetime.fromtimestamp(create_time).strftime("%Y-%m"))
                except (OverflowError, OSError, ValueError):
                    pass
            attach_root = self.wechat_base_dir / "msg" / "attach"
            attach_chat_dir = attach_root / chat_md5
            if (
                not attach_root.is_symlink()
                and not attach_chat_dir.is_symlink()
                and attach_chat_dir.is_dir()
            ):
                attach_resolved = attach_root.resolve()
                for ym in ym_candidates:
                    img_dir = attach_chat_dir / ym / attach_sub
                    if (
                        (attach_chat_dir / ym).is_symlink()
                        or img_dir.is_symlink()
                        or not img_dir.is_dir()
                    ):
                        continue
                    for md5 in md5_list:
                        if not re.fullmatch(r"[0-9a-fA-F]{16,64}", md5):
                            continue
                        for cand in sorted(img_dir.glob(f"{md5}*")):
                            if (
                                not re.fullmatch(re.escape(md5) + r"(?:_[ht])?\.dat", cand.name, re.IGNORECASE)
                                or cand.is_symlink()
                                or not cand.is_file()
                                or str(cand) in seen_paths
                            ):
                                continue
                            try:
                                if not cand.resolve().is_relative_to(attach_resolved):
                                    continue
                                cand_size, container = _peek_dat_header(cand)
                            except OSError:
                                continue
                            seen_paths.add(str(cand))
                            rank, variant = _image_variant(cand.name)
                            resources.append(
                                {
                                    "resource_id": f"image:{md5}:{cand.name}",
                                    "kind": "image",
                                    "variant": variant,
                                    "file_name": cand.name,
                                    "md5": md5,
                                    "exists_locally": True,
                                    "size": cand_size,
                                    "encrypted_container": container,
                                    "_rank": rank,
                                    "_session_path": True,
                                    "_path": cand,
                                }
                            )

        # Fallback for file attachments cached directly under msg/file/ or msg/attach/<chat_md5>/<YYYY-MM>/File/
        if (
            media_type == "file"
            and not any(r["exists_locally"] for r in resources)
            and self.wechat_base_dir is not None
            and not self.wechat_base_dir.is_symlink()
            and not (self.wechat_base_dir / "msg").is_symlink()
        ):
            cand_names: List[str] = []
            for raw_name in [file_title] + [str(r.get("file_name") or "") for r in resources]:
                clean_name = raw_name.strip()
                if (
                    clean_name
                    and "\x00" not in clean_name
                    and "/" not in clean_name
                    and "\\" not in clean_name
                    and clean_name not in (".", "..")
                    and clean_name not in cand_names
                ):
                    cand_names.append(clean_name)

            if cand_names:
                ym_val = ""
                if create_time > 0:
                    try:
                        ym_val = datetime.datetime.fromtimestamp(create_time).strftime("%Y-%m")
                    except (OverflowError, OSError, ValueError):
                        ym_val = ""

                msg_root = self.wechat_base_dir / "msg"
                file_root = msg_root / "file"
                probe_specs: List[Tuple[Path, Tuple[str, ...]]] = []

                if not file_root.is_symlink() and file_root.is_dir():
                    for cname in cand_names:
                        if ym_val:
                            probe_specs.append((file_root, (ym_val, cname)))
                        probe_specs.append((file_root, (cname,)))
                    try:
                        sub_dirs = sorted(
                            d.name
                            for d in file_root.iterdir()
                            if not d.is_symlink() and d.is_dir() and d.name != ym_val
                        )[:120]
                    except OSError:
                        sub_dirs = []
                    for sub_name in sub_dirs:
                        for cname in cand_names:
                            probe_specs.append((file_root, (sub_name, cname)))

                if session and ym_val:
                    attach_root = msg_root / "attach"
                    chat_md5 = hashlib.md5(session.encode("utf-8")).hexdigest()
                    if not attach_root.is_symlink() and attach_root.is_dir():
                        for cname in cand_names:
                            probe_specs.append((attach_root, (chat_md5, ym_val, "File", cname)))

                for allowed_root, segs in probe_specs:
                    cand = _safe_subpath(allowed_root, *segs)
                    if cand is None or str(cand) in seen_paths:
                        continue
                    try:
                        cand_size, _ = _peek_dat_header(cand)
                    except OSError:
                        continue
                    seen_paths.add(str(cand))
                    md5_tag = md5_list[0] if md5_list else _safe_token(cand.name, "file")
                    resources.append(
                        {
                            "resource_id": f"file:{md5_tag}:{cand.name}",
                            "kind": "file",
                            "variant": "file",
                            "file_name": cand.name,
                            "md5": md5_list[0] if md5_list else "",
                            "exists_locally": True,
                            "size": cand_size,
                            "encrypted_container": None,
                            "_rank": 1,
                            "_path": cand,
                        }
                    )

        resources.sort(key=lambda r: (not r["exists_locally"], r["_rank"], -r["size"]))
        return resources

    def _query_voice_candidates(
        self,
        session: str,
        server_id: int,
        local_id: int,
        create_time: int,
    ) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = []
        for db_path in self._media_db_paths():
            if db_path.is_symlink() or db_path.parent.is_symlink():
                continue
            try:
                with contextlib.closing(
                    sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
                ) as db:
                    db.row_factory = sqlite3.Row
                    tables = {
                        r[0]
                        for r in db.execute(
                            "SELECT name FROM sqlite_master WHERE type='table';"
                        ).fetchall()
                    }
                    if not session or not {"VoiceInfo", "Name2Id"} <= tables:
                        continue
                    rows = db.execute(
                        """
                        SELECT v.chat_name_id AS chat_id, v.svr_id, v.local_id, v.create_time, v.data_index,
                               length(v.voice_data) AS vlen,
                               substr(v.voice_data, 1, 16) AS vhead
                        FROM VoiceInfo v
                        JOIN Name2Id n ON n.rowid = v.chat_name_id
                        WHERE n.user_name = ?
                          AND (v.svr_id = ? OR (COALESCE(v.svr_id,0) = 0
                                AND v.local_id = ? AND v.create_time = ?));
                        """,
                        (session, server_id, local_id, create_time),
                    ).fetchall()
                    for r in rows:
                        vlen = _safe_int(r["vlen"], 0)
                        vhead = r["vhead"]
                        is_opus = isinstance(vhead, (bytes, bytearray, memoryview)) and is_opus_raw_v1(
                            bytes(vhead)
                        )
                        idx = str(r["data_index"] or "0")
                        svr = _safe_int(r["svr_id"], 0)
                        variant = "opus" if is_opus else "silk"
                        ext = "opus" if is_opus else "silk"
                        container = ("opus_raw_v1" if is_opus else "silk_v3") if vlen > 0 else None
                        resources.append(
                            {
                                "resource_id": f"voice:{svr}:{idx}",
                                "kind": "audio",
                                "variant": variant,
                                "file_name": f"voice_{svr}_{idx}.{ext}",
                                "md5": "",
                                "exists_locally": vlen > 0,
                                "size": vlen,
                                "encrypted_container": container,
                                "_rank": 0,
                                "_db_path": db_path,
                                "_chat_id": r["chat_id"],
                                "_session": session,
                                "_svr_id": svr,
                                "_local_id": _safe_int(r["local_id"], local_id),
                                "_create_time": _safe_int(r["create_time"], create_time),
                                "_data_index": idx,
                            }
                        )
            except sqlite3.Error as exc:
                logger.debug("Error querying VoiceInfo in %s: %s", db_path, exc)
        exact = [item for item in resources if item["_svr_id"] == server_id]
        return exact or resources

    def _resolve_message_and_resources(
        self, session: str, source_server_id: str
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        msg = self.reader.get_message_by_server_id(session, source_server_id)
        if msg is None:
            return None, {"is_media": False, "media_type": "unknown", "md5_candidates": [], "expected_size": 0}, []

        ref = self.parse_media_reference(msg)
        if not ref["is_media"]:
            return msg, ref, []

        if ref["media_type"] == "audio":
            resources = self._query_voice_candidates(
                session=session,
                server_id=_safe_int(msg.get("server_id"), 0),
                local_id=_safe_int(msg.get("local_id"), 0),
                create_time=_safe_int(msg.get("create_time"), 0),
            )
        else:
            resources = self._query_hardlink_candidates(
                media_type=ref["media_type"],
                md5_list=ref["md5_candidates"],
                session=session,
                create_time=_safe_int(msg.get("create_time"), 0),
                file_title=str(ref.get("title") or ""),
            )
        for item in resources:
            if item["variant"] == "hd":
                item["_hd_size"] = ref.get("hd_size", 0)
        return msg, ref, resources

    @staticmethod
    def _public_resource_view(res: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "resource_id": res["resource_id"],
            "kind": res["kind"],
            "variant": res["variant"],
            "file_name": res["file_name"],
            "md5": res["md5"],
            "exists_locally": res["exists_locally"],
            "size": res["size"],
            "encrypted_container": res["encrypted_container"],
        }

    def _pick_resource(
        self,
        resources: List[Dict[str, Any]],
        resource_id: str,
        session: str,
        source_server_id: str,
    ) -> Dict[str, Any]:
        available = [r for r in resources if r.get("exists_locally")]
        if not available:
            raise FileNotFoundError(
                f"No local media bytes available for session={session} server_id={source_server_id}"
            )
        rid = (resource_id or "").strip()
        if rid in ("", "default", "primary"):
            return available[0]
        if rid == "original" and available[0]["kind"] != "image":
            return available[0]
        if available[0]["kind"] == "image":
            if rid == "preview":
                return max(available, key=lambda r: r["_rank"])
            variant = {"normal": "standard", "thumbnail": "thumb", "original": "hd"}.get(rid, rid)
            if variant in ("thumb", "standard", "hd"):
                matches = [r for r in available if r["variant"] == variant]
                if not matches:
                    raise FileNotFoundError("Requested local image variant is unavailable")
                if len(matches) != 1:
                    raise MediaDecodeError("Ambiguous local image variant")
                result = matches[0]
                if rid == "original" and (
                    not result.get("_hd_size") or result["size"] != result["_hd_size"]
                ):
                    raise MediaDecodeError("HD length cannot be confirmed from message metadata")
                return result
        for res in available:
            if rid in (res["resource_id"], res["file_name"], res.get("md5", "")):
                return res
        raise FileNotFoundError(
            f"Requested resource_id={rid!r} not found locally for session={session} server_id={source_server_id}"
        )

    def _read_resource_bytes(
        self, res: Dict[str, Any], max_bytes: int = MAX_MEDIA_BYTES
    ) -> bytes:
        disk_path = res.get("_path")
        if disk_path is not None:
            path = Path(disk_path)
            if self.wechat_base_dir is not None:
                base_resolved = self.wechat_base_dir.resolve()
                if not path.resolve().is_relative_to(base_resolved):
                    raise MediaDecodeError("Media file path escapes WeChat base directory")
            data = _read_file_safe(path, max_bytes)
            if len(data) != res["size"]:
                raise MediaDecodeError("Media changed after selection")
            return data
        db_path = res.get("_db_path")
        if db_path is not None:
            db_p = Path(db_path)
            if db_p.is_symlink() or db_p.parent.is_symlink():
                raise MediaDecodeError("Symlinked media database is not permitted")
            with contextlib.closing(
                sqlite3.connect(f"{db_p.resolve().as_uri()}?mode=ro", uri=True)
            ) as db:
                where = "COALESCE(svr_id,0) = ? AND local_id = ? AND create_time = ? AND data_index = ?"
                params = [res["_svr_id"], res["_local_id"], res["_create_time"], res["_data_index"]]
                if res.get("_chat_id") is None or not res.get("_session"):
                    raise MediaDecodeError("Unbound voice message")
                where += " AND chat_name_id = ? AND chat_name_id IN (SELECT rowid FROM Name2Id WHERE user_name = ?)"
                params.extend([res["_chat_id"], res["_session"]])
                # Bound the blob in the same read that checks identity and size.
                rows = db.execute(
                    f"SELECT length(voice_data), substr(voice_data, 1, ?) FROM VoiceInfo WHERE {where} LIMIT 2",
                    [max_bytes, *params],
                ).fetchall()
                if len(rows) > 1:
                    raise MediaDecodeError("Ambiguous voice resource")
                if rows and rows[0][0]:
                    size, audio = rows[0]
                    if size > max_bytes or size != res["size"]:
                        raise MediaDecodeError("Audio payload changed or exceeds maximum allowed size")
                    return bytes(audio)
        raise FileNotFoundError(f"Local media bytes disappeared for {res['resource_id']}")

    def local_blob(
        self,
        session: str,
        source_server_id: str,
        variant: str = "default",
        *,
        observe: Callable[[Path], None] | None = None,
    ) -> tuple[bytes, Dict[str, Any]]:
        """Read a source-bound snapshot asset without creating files or resolving decoder keys."""
        msg, ref, resources = self._resolve_message_and_resources(session, source_server_id)
        if msg is None or not ref["is_media"]:
            raise FileNotFoundError("Media reference unavailable")
        kind = ref["media_type"]
        if variant != "default" and kind != "image":
            raise MediaDecodeError("An image variant requires an image")
        chosen = self._pick_resource(resources, variant, session, source_server_id)
        if sum(r["exists_locally"] and r["variant"] == chosen["variant"] for r in resources) != 1:
            raise MediaDecodeError("Ambiguous local media")
        if kind == "audio":
            if chosen.get("_chat_id") is None or chosen["_svr_id"] != int(source_server_id):
                raise MediaDecodeError("Unbound voice message")
        elif "_indexed_size" not in chosen and not chosen.get("_session_path"):
            raise MediaDecodeError("A filename alone does not identify a file")
        if chosen.get("_indexed_size") and chosen["_indexed_size"] != chosen["size"]:
            raise MediaDecodeError("Inconsistent local size")
        if kind in ("file", "video") and ref["expected_size"] and ref["expected_size"] != chosen["size"]:
            raise MediaDecodeError("Inconsistent attachment size")
        if observe is not None and chosen.get("_path") is not None:
            observe(chosen["_path"])
        data = self._read_resource_bytes(chosen, MAX_AUDIO_BYTES if kind == "audio" else MAX_MEDIA_BYTES)
        if not data:
            raise MediaDecodeError("Empty local asset")
        if kind in ("file", "video") and ref["md5_candidates"]:
            expected = chosen["md5"].lower()
            if not re.fullmatch("[a-f0-9]{32}", expected) or hashlib.md5(data).hexdigest() != expected:
                raise MediaDecodeError("Attachment checksum mismatch")
        return data, {
            "kind": kind,
            "variant": chosen["variant"],
            "container": chosen["encrypted_container"],
            "source": "voice_database" if kind == "audio" else "local_cache",
            "source_id": str(source_server_id),
            "original_verified": False,
            "source_sha256": hashlib.sha256(data).hexdigest(),
        }

    def media_status(
        self,
        group: str,
        source_server_id: str,
        verify_after_open: bool = False,
    ) -> Dict[str, Any]:
        """Inspect local availability and container format for one media message."""
        msg, ref, resources = self._resolve_message_and_resources(group, source_server_id)
        if msg is None:
            return {
                "schema": "wechat.core.v1",
                "media_schema": "wechat.core.media.v1",
                "recipient": group,
                "server_id": str(source_server_id),
                "found_message": False,
                "media_type": "unknown",
                "media_bytes_available": False,
                "encrypted_container": None,
                "resources": [],
                "acquisition_plan": {"type": "not_found", "verified": False},
            }

        available = [r for r in resources if r["exists_locally"]]
        available_flag = bool(available)
        primary_container = available[0]["encrypted_container"] if available else None
        if not ref["is_media"]:
            plan_type = "not_media"
        elif available_flag:
            plan_type = "local_db" if ref["media_type"] == "audio" else "local_cache"
        else:
            plan_type = "remote_download_required"

        return {
            "schema": "wechat.core.v1",
            "media_schema": "wechat.core.media.v1",
            "recipient": group,
            "server_id": str(source_server_id),
            "found_message": True,
            "media_type": ref["media_type"],
            "media_bytes_available": available_flag,
            "primary_variant": available[0]["variant"] if available else None,
            "original_verified": False,
            "encrypted_container": primary_container,
            "resources": [self._public_resource_view(r) for r in resources],
            "acquisition_plan": {"type": plan_type, "verified": available_flag},
        }

    def _collect_missing_originals(
        self,
        session: str = "",
        since: int = 0,
        until: Optional[int] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(_safe_int(limit, 50), 200))
        candidates = self.reader.iter_media_messages(
            session=session, since=since, until=until, limit=limit
        )
        missing: List[Dict[str, Any]] = []
        for msg in candidates:
            ref = self.parse_media_reference(msg)
            if not ref["is_media"]:
                continue
            sid = str(msg["server_id"] or "")
            if ref["media_type"] == "audio":
                resources = self._query_voice_candidates(
                    session=msg["session"],
                    server_id=_safe_int(msg.get("server_id"), 0),
                    local_id=_safe_int(msg.get("local_id"), 0),
                    create_time=_safe_int(msg.get("create_time"), 0),
                )
            else:
                resources = self._query_hardlink_candidates(
                    media_type=ref["media_type"],
                    md5_list=ref["md5_candidates"],
                    session=msg["session"],
                    create_time=_safe_int(msg.get("create_time"), 0),
                    file_title=str(ref.get("title") or ""),
                )
            present = [r for r in resources if r["exists_locally"] and r["size"] > 0]
            if ref["media_type"] == "image":
                # A thumbnail is always a fallback. An explicit HD size cannot
                # be satisfied by a different variant with the same byte count.
                present = [r for r in present if r["variant"] != "thumb"]
                if ref.get("hd_size"):
                    present = [r for r in present if r["variant"] == "hd" and r["size"] == ref["hd_size"]]
            if present:
                continue
            missing.append(
                {
                    "session": msg["session"],
                    "server_id": sid,
                    "local_id": msg["local_id"],
                    "media_type": ref["media_type"],
                    "create_time": msg["create_time"],
                    "expected_size": ref.get("expected_size", 0),
                    "md5": ref["md5_candidates"][0] if ref["md5_candidates"] else "",
                }
            )
            if len(missing) >= limit:
                break
        return missing

    def media_inbox(
        self,
        session: str = "",
        since: int = 0,
        until: Optional[int] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        """List media messages whose local original bytes are missing locally."""
        items = self._collect_missing_originals(
            session=session, since=since, until=until, limit=limit
        )
        return {
            "schema": "wechat.core.v1",
            "media_schema": "wechat.core.media.need-original.v1",
            "items": items,
            "total": len(items),
            "freshness": int(time.time()),
        }

    def media_retention(
        self,
        session: str = "",
        since: int = 0,
        until: Optional[int] = None,
        limit: int = 50,
        retention_seconds: int = 604800,
    ) -> Dict[str, Any]:
        """Annotate missing local media originals with age and server-retention risk hints."""
        now = int(time.time())
        window = max(1, _safe_int(retention_seconds, 604800))
        items = self._collect_missing_originals(
            session=session, since=since, until=until, limit=limit
        )
        expired_count = 0
        for item in items:
            ctime = _safe_int(item.get("create_time"), 0)
            age = max(0, now - ctime) if ctime > 0 else 0
            if ctime > 0 and age >= window:
                hint = "expired"
                expired_count += 1
            elif ctime > 0 and age >= int(window * 0.75):
                hint = "expiring_soon"
            else:
                hint = "within_window"
            item["age_seconds"] = age
            item["risk_hint"] = hint

        return {
            "schema": "wechat.core.v1",
            "media_schema": "wechat.core.media.retention.v1",
            "items": items,
            "total": len(items),
            "expired": expired_count,
            "retention_seconds": window,
            "freshness": now,
        }

    def export_media(
        self,
        resource_id: str,
        session: str,
        source_server_id: str,
    ) -> Dict[str, Any]:
        """Export unchanged local bytes to private ``media_export_dir``."""
        msg, ref, resources = self._resolve_message_and_resources(session, source_server_id)
        if msg is None or not ref["is_media"]:
            raise FileNotFoundError(
                f"Media message not found for session={session} server_id={source_server_id}"
            )
        chosen = self._pick_resource(resources, resource_id, session, source_server_id)
        raw_bytes = self._read_resource_bytes(chosen)
        digest = hashlib.sha256(raw_bytes).hexdigest()

        raw_fname = chosen.get("file_name") or chosen["resource_id"]
        fname_path = Path(raw_fname)
        stem_safe = _safe_token(fname_path.stem, "media")
        ext_chars = _SAFE_NAME_RE.sub("", fname_path.suffix.lstrip("."))[:16]
        ext_safe = f".{ext_chars}" if ext_chars else ""
        orig_name = f"{stem_safe}{ext_safe}"
        out_name = f"{_safe_token(session, 'chat')}_{_safe_token(source_server_id, '0')}_{orig_name}"
        dest = self._output_scope.destination(
            self.media_export_dir, out_name,
            version="attachment-" + digest,
        )
        publish_media(dest, raw_bytes)

        return {
            "schema": "wechat.core.media.export.v1",
            "exported_path": str(dest),
            "sha256": digest,
            "size": len(raw_bytes),
            "resource_id": chosen["resource_id"],
            "variant": chosen["variant"],
            "original_verified": False,
            "media_type": ref["media_type"],
        }

    def derive_image(
        self,
        resource_id: str,
        session: str,
        source_server_id: str,
    ) -> Dict[str, Any]:
        """Decode a local plain or V1/V2/XOR DAT image without mutating the source."""
        msg, ref, resources = self._resolve_message_and_resources(session, source_server_id)
        if msg is None or ref["media_type"] != "image":
            raise FileNotFoundError(
                f"Image message not found for session={session} server_id={source_server_id}"
            )
        chosen = self._pick_resource(resources, resource_id, session, source_server_id)
        raw_bytes = self._read_resource_bytes(chosen)

        container_hint = detect_dat_container(raw_bytes)
        if container_hint == "dat_v2":
            aes_key = self._resolve_aes_key()
            xor_key = self._resolve_xor_key()
        elif container_hint in ("dat_v1", "dat_xor"):
            aes_key = None
            xor_key = self._resolve_explicit_xor_key()
        else:
            aes_key = None
            xor_key = None

        decoded_bytes, container = decode_dat_bytes(
            raw_bytes,
            aes_key=aes_key,
            xor_key=xor_key,
        )
        fmt, width, height = parse_image_format_and_dimensions(decoded_bytes)
        ext = _format_extension(fmt)

        stem = _safe_token(Path(chosen["file_name"]).stem or chosen["md5"] or "image", "image")
        out_name = f"{_safe_token(session, 'chat')}_{_safe_token(source_server_id, '0')}_{stem}{ext}"
        digest = hashlib.sha256(decoded_bytes).hexdigest()
        dest = self._output_scope.destination(
            self.decoded_image_dir, out_name,
            version="decoded-" + digest,
        )
        publish_media(dest, decoded_bytes)

        return {
            "schema": "wechat.core.media.image-derivation.v1",
            "image_path": str(dest),
            "format": fmt,
            "width": width,
            "height": height,
            "size": len(decoded_bytes),
            "sha256": digest,
            "source_container": container,
            "resource_id": chosen["resource_id"],
            "variant": chosen["variant"],
            "original_verified": False,
        }

    def derive_audio(
        self,
        resource_id: str,
        session: str,
        source_server_id: str,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Decode a local SILK v3 or OPUS_RAW_V1 voice message into PCM WAV without mutating source DBs."""
        msg, ref, resources = self._resolve_message_and_resources(session, source_server_id)
        if msg is None or ref["media_type"] != "audio":
            raise FileNotFoundError(
                f"Voice message not found for session={session} server_id={source_server_id}"
            )
        chosen = self._pick_resource(resources, resource_id, session, source_server_id)
        audio_bytes = self._read_resource_bytes(chosen, max_bytes=MAX_AUDIO_BYTES)

        out_name = f"{_safe_token(session, 'chat')}_{_safe_token(source_server_id, '0')}_{_safe_token(chosen.get('_data_index', '0'), '0')}.wav"
        # The decoder computes the digest of the completed WAV, including its sample rate.
        with tempfile.TemporaryDirectory(prefix="wechat-audio-") as tmp:
            wav = Path(tmp) / "clip.wav"
            result = decode_audio_to_wav(audio_bytes, wav, sample_rate=sample_rate)
            dest = self._output_scope.destination(
                self.audio_export_dir, out_name,
                version="audio-" + result["sha256"],
            )
            with wav.open("rb") as source:
                publish_media(dest, source)
        return {
            "schema": "wechat.core.media.audio-derivation.v1",
            **result,
            "wav_path": str(dest),
            "resource_id": chosen["resource_id"],
            "variant": chosen["variant"],
            "original_verified": False,
        }

    def extract_file_text(
        self,
        resource_id: str,
        session: str,
        source_server_id: str,
        *,
        max_chars: int = 50000,
        page_start: int = 1,
        page_limit: int = 20,
    ) -> Dict[str, Any]:
        """Extract bounded text from a locally cached file attachment without mutating source."""
        msg, ref, resources = self._resolve_message_and_resources(session, source_server_id)
        if msg is None or ref["media_type"] != "file":
            raise FileNotFoundError(
                f"File message not found for session={session} server_id={source_server_id}"
            )
        chosen = self._pick_resource(resources, resource_id, session, source_server_id)
        disk_path = chosen.get("_path")
        if disk_path is None:
            raise FileNotFoundError(
                f"Local file path unavailable for session={session} server_id={source_server_id}"
            )
        file_p = Path(disk_path)
        if file_p.is_symlink():
            raise MediaDecodeError("Symlinked attachment file is not permitted")
        if self.wechat_base_dir is not None:
            base_resolved = self.wechat_base_dir.resolve()
            if not file_p.resolve().is_relative_to(base_resolved):
                raise MediaDecodeError("Attachment file path escapes WeChat base directory")
        doc_res = extract_document_text(
            file_p,
            max_chars=max_chars,
            page_start=page_start,
            page_limit=page_limit,
        )
        return {
            "schema": "wechat.core.media.document-text.v1",
            "resource_id": chosen["resource_id"],
            "variant": chosen["variant"],
            "original_verified": False,
            "file_name": chosen["file_name"],
            **doc_res,
        }


_INLINE_MIME_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}


def prepare_inline_image(
    image_path: Path | str,
    *,
    max_dimension: int = 1280,
    max_bytes: int = 1_048_576,
) -> Tuple[bytes, str, int, int, bool]:
    """Read and optionally resize a local decoded image for bounded MCP ImageContent return."""
    p = Path(image_path)
    raw = _read_file_safe(p, MAX_MEDIA_BYTES)
    fmt, width, height = parse_image_format_and_dimensions(raw)
    eff_dim = max(128, min(int(max_dimension), 2048))
    eff_max_bytes = max(4096, int(max_bytes))

    mime = _INLINE_MIME_BY_FORMAT.get(fmt)
    if fmt in ("WXGF", "UNKNOWN") or (mime is None and fmt != "BMP"):
        raise MediaDecodeError(f"Image format {fmt!r} cannot be returned as inline MCP ImageContent")

    needs_resize = (
        mime is None
        or (width > 0 and height > 0 and max(width, height) > eff_dim)
        or len(raw) > eff_max_bytes
    )
    if not needs_resize and mime is not None:
        return raw, mime, width, height, False

    if sys.platform != "darwin":
        if mime is not None and len(raw) <= eff_max_bytes:
            return raw, mime, width, height, False
        raise MediaDecodeError("Decoded image exceeds inline MCP limit and macOS sips resize is unavailable")

    sips_bin = "/usr/bin/sips" if Path("/usr/bin/sips").is_file() else (shutil.which("sips") or "")
    if not sips_bin:
        if mime is not None and len(raw) <= eff_max_bytes:
            return raw, mime, width, height, False
        raise MediaDecodeError("macOS sips utility not found for inline image resizing")

    with tempfile.TemporaryDirectory(prefix="wechat-sips-") as tmp_dir:
        os.chmod(tmp_dir, 0o700)
        attempts = [
            (eff_dim, "82"),
            (min(eff_dim, 800), "60"),
            (min(eff_dim, 512), "45"),
        ]
        for idx, (target_dim, quality) in enumerate(attempts):
            out_path = Path(tmp_dir) / f"inline_{idx}.jpg"
            proc = subprocess.run(
                [
                    sips_bin,
                    "-Z",
                    str(target_dim),
                    "-s",
                    "format",
                    "jpeg",
                    "-s",
                    "formatOptions",
                    quality,
                    str(p),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0 or out_path.is_symlink() or not out_path.is_file():
                continue
            resized_bytes = _read_file_safe(out_path, MAX_MEDIA_BYTES)
            if len(resized_bytes) <= eff_max_bytes:
                out_fmt, out_w, out_h = parse_image_format_and_dimensions(resized_bytes)
                out_mime = _INLINE_MIME_BY_FORMAT.get(out_fmt, "image/jpeg")
                return resized_bytes, out_mime, out_w, out_h, True

    raise MediaDecodeError("Decoded image exceeds inline MCP byte cap even after resizing")
