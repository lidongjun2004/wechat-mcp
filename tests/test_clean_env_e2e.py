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

"""Blank-HOME end-to-end smoke suite spawning the installed `wechat-mcp` CLI & stdio MCP."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

from wechat_mcp.db import media_crypto


def _resolve_wechat_mcp_bin() -> str:
    names = (
        ("wechat-mcp.exe", "wechat-mcp", "popcornnn-wechat-mcp.exe", "popcornnn-wechat-mcp")
        if sys.platform == "win32"
        else ("wechat-mcp", "popcornnn-wechat-mcp")
    )
    for name in names:
        sibling = Path(sys.executable).parent / name
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    for name in ("wechat-mcp", "popcornnn-wechat-mcp"):
        found = shutil.which(name)
        if found:
            return found
    raise AssertionError("wechat-mcp console script not found")


def _read_json_line(out_q: "queue.Queue[str]", timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        try:
            line = out_q.get(timeout=remaining)
        except queue.Empty as exc:
            raise AssertionError("Timed out waiting for JSON-RPC response from stdio MCP") from exc
        stripped = line.strip()
        if stripped.startswith("{"):
            return json.loads(stripped)
    raise AssertionError("Timed out waiting for JSON-RPC object")


def test_blank_home_cli_and_live_mcp_demo_stdio_roundtrip(tmp_path: Path):
    """Simulate a fresh user environment (`env -i HOME=<tmp>`) from doctor through stdio MCP."""
    exe = _resolve_wechat_mcp_bin()
    home = tmp_path / "blank_home"
    home.mkdir(mode=0o700)
    if sys.platform == "win32":
        appdata = tmp_path / "blank_appdata"
        appdata.mkdir()
        localappdata = tmp_path / "blank_localappdata"
        localappdata.mkdir()
        clean_env = {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "HOMEDRIVE": home.drive,
            "HOMEPATH": str(home)[len(home.drive):],
            "APPDATA": str(appdata),
            "LOCALAPPDATA": str(localappdata),
            "PATH": f"{Path(exe).parent}{os.pathsep}{os.environ.get('PATH', '')}",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "COMSPEC": os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"),
            "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
            "PYTHONUTF8": "1",
        }
    else:
        clean_env = {
            "HOME": str(home),
            "PATH": f"{Path(exe).parent}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "LC_ALL": "en_US.UTF-8",
            "LANG": "en_US.UTF-8",
        }
    repo_src = (Path(__file__).resolve().parents[1] / "src").resolve()
    caller_pythonpath = os.environ.get("PYTHONPATH", "")
    if any(Path(p).resolve() == repo_src for p in caller_pythonpath.split(os.pathsep) if p):
        clean_env["PYTHONPATH"] = str(repo_src)

    # 1. Cold-start doctor must be strictly read-only (zero files created inside $HOME)
    doc = subprocess.run([exe, "doctor", "--json"], env=clean_env, capture_output=True, text=True, encoding="utf-8", timeout=20, check=True)
    doc_payload = json.loads(doc.stdout)
    assert doc_payload["overall"] in ("warn", "info", "ok")
    assert list(home.iterdir()) == []

    # 2. Setup prints pipe-safe Claude Desktop config for --demo without creating files
    setup_res = subprocess.run(
        [exe, "setup", "--client", "claude-desktop", "--demo", "--print"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    setup_json = json.loads(setup_res.stdout)
    assert "wechat-demo" in setup_json["mcpServers"]
    assert list(home.iterdir()) == []

    # 3. Create synthetic demo sandbox and query via CLI
    demo_dir = tmp_path / "demo_sandbox"
    demo_res = subprocess.run(
        [exe, "demo", "--dir", str(demo_dir), "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
        check=True,
    )
    demo_meta = json.loads(demo_res.stdout)
    dec_dir = demo_meta["decrypted_dir"]

    dossier_res = subprocess.run(
        [exe, "dossier", "wxid_alice", "--db-dir", dec_dir, "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    assert json.loads(dossier_res.stdout)["contact"]["username"] == "wxid_alice"

    find_res = subprocess.run(
        [exe, "find", "Coffee", "--db-dir", dec_dir, "--json"],
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=True,
    )
    found = json.loads(find_res.stdout)
    assert found["chats"] or found["index"] or found["favorites"]

    # 4. Live FastMCP stdio JSON-RPC handshake + real tool calls
    proc = subprocess.Popen(
        [exe, "mcp", "--transport", "stdio", "--demo", "--demo-dir", str(demo_dir), "--core-only"],
        env=clean_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    out_q: "queue.Queue[str]" = queue.Queue()

    def _pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            out_q.put(line)

    reader_thread = threading.Thread(target=_pump, daemon=True)
    reader_thread.start()

    try:
        assert proc.stdin is not None

        def _send(msg: dict) -> None:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()

        _send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "e2e-test", "version": "1.0"},
                },
            }
        )
        init_resp = _read_json_line(out_q)
        assert init_resp["id"] == 1
        assert "serverInfo" in init_resp["result"]

        _send({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

        _send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools_resp = _read_json_line(out_q)
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert len(tool_names) == 41
        assert "wechat_core_health" in tool_names
        assert "wechat_core_resolve_session" in tool_names
        assert "wechat_core_context" in tool_names
        assert "wechat_core_unread" in tool_names
        assert "wechat_core_dossier" in tool_names
        assert "wechat_core_favorites" in tool_names
        assert "wechat_core_timeline" in tool_names
        assert "wechat_core_import_zip" in tool_names
        assert "wechat_core_imported_search" in tool_names

        def _call_tool(req_id: int, name: str, arguments: dict) -> dict:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }
            )
            resp = _read_json_line(out_q)
            assert resp["id"] == req_id
            text = resp["result"]["content"][0]["text"]
            return json.loads(text)

        health = _call_tool(3, "wechat_core_health", {})
        assert health["db_available"] is True
        assert health["demo_mode"] is True
        assert health["send_scope"] == "disabled"

        sessions = _call_tool(4, "wechat_core_sessions", {"limit": 10})
        assert len(sessions["sessions"]) >= 3

        recalls = _call_tool(5, "wechat_core_recalls", {"refresh": False})
        assert recalls["total"] >= 1

        img = _call_tool(
            6,
            "wechat_core_image_derive",
            {"resource_id": "default", "session": "wxid_alice", "source_server_id": "5001"},
        )
        assert img["format"] == "PNG"
        assert img["source_container"] == "dat_v2"
        assert Path(img["image_path"]).is_file()

        if media_crypto.pilk is not None:
            aud = _call_tool(
                7,
                "wechat_core_audio_derive",
                {"resource_id": "default", "session": "wxid_alice", "source_server_id": "5002"},
            )
            assert aud["sample_rate"] == 16000
            assert Path(aud["wav_path"]).is_file()
    finally:
        with proc:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            reader_thread.join(timeout=5)
            assert not reader_thread.is_alive()
