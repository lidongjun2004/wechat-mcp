# Copyright (C) 2026 wechat-mcp contributors
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License, version 3 or later.

"""Use the public CLI and MCP SDK, including real HTTP session lifetimes."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError

from wechat_mcp.cli import main
from wechat_mcp.companion.profile import read_json, write_json


def isolated_env(directory: Path):
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(directory),
        "USERPROFILE": str(directory),
        "TMPDIR": str(directory),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        "WECHAT_MCP_NO_UPDATE_CHECK": "1",
        "WECHAT_MCP_AUTO_SYNC": "0",
        "NO_PROXY": "*",
    }


@contextmanager
def running(tmp_path, *args):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    log = tmp_path / f"server-{port}.log"
    with log.open("wb") as output:
        proc = subprocess.Popen(
            [sys.executable, "-m", "wechat_mcp.cli", "mcp", *map(str, args), "--port", str(port)],
            env=isolated_env(tmp_path),
            cwd=tmp_path,
            stdout=output,
            stderr=output,
        )
        try:
            until = time.monotonic() + 30
            while True:
                assert proc.poll() is None and time.monotonic() < until, "MCP fixture did not start"
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        break
                except OSError:
                    time.sleep(0.05)
            yield f"http://127.0.0.1:{port}", log
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                    pytest.fail("MCP fixture did not shut down")
    diagnostics = log.read_text()
    assert "Traceback" not in diagnostics and "ERROR" not in diagnostics and "WARNING" not in diagnostics
    assert "session_id=" not in diagnostics


def authorization(profile):
    return {"Authorization": "Bearer " + (profile.root / "http-token").read_text().strip()}


@asynccontextmanager
async def session(url, profile, **client_settings):
    async with httpx.AsyncClient(headers=authorization(profile), trust_env=False, timeout=15.0) as client:
        async with streamable_http_client(url + "/mcp", http_client=client) as (read, write, sid):
            async with ClientSession(read, write, **client_settings) as sdk:
                await sdk.initialize()
                assert sid()
                yield sdk, sid()


async def call(sdk, tool, **kwargs):
    result = await sdk.call_tool("wechat_core_" + tool, kwargs)
    assert not result.isError
    return json.loads(result.content[0].text)


@pytest.mark.asyncio
async def test_cli_profile_config_is_executable_and_secret_free(tmp_path, profile, binary):
    args = ["companion", "client-config", "--profile", str(profile.root), "--companion", str(binary)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0
    assert (profile.root / "http-token").read_text().strip() not in result.output
    assert profile.account not in result.output
    entry = next(iter(json.loads(result.output)["mcpServers"].values()))
    params = StdioServerParameters(**entry, env=isolated_env(tmp_path))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as sdk:
        await sdk.initialize()
        assert (await call(sdk, "health"))["state"] == "ready"
        assert (await call(sdk, "resolve_instance", session="wxid_alice"))["generation"] == 1
        allowed = await call(sdk, "messages", session="wxid_alice")
        assert allowed["count"] > 0 and allowed["source"] == "local_snapshot"
        profile.update(enabled=False)
        assert (await call(sdk, "health"))["state"] == "disabled"
        assert (await call(sdk, "messages", session="wxid_alice"))["code"] == "disabled"


@pytest.mark.asyncio
async def test_http_profile_initializes_scopes_terminates_and_reconnects(tmp_path, profile):
    with running(tmp_path, "--transport", "streamable-http", "--connection-profile", profile.root) as (url, log):
        async with session(url, profile) as (sdk, first):
            names = {t.name for t in (await sdk.list_tools()).tools}
            assert names == {
                "wechat_core_" + name
                for name in (
                    "health",
                    "instances",
                    "resolve_instance",
                    "resolve_session",
                    "events",
                    "messages",
                    "context",
                    "media_status",
                    "search",
                )
            }
            assert not (await sdk.list_prompts()).prompts
            status = await call(sdk, "health")
            assert status["snapshot"] == "available" and status["state"] == "not_configured"
            resolved = await call(sdk, "resolve_session", query="Alice")
            assert resolved["session"] == "wxid_alice" and not resolved["ambiguous"]
            assert (await call(sdk, "messages", session="wxid_alice"))["count"] > 0
            assert (await call(sdk, "messages", session="private"))["code"] == "permission_denied"
            assert (await call(sdk, "events", group="wxid_alice"))["code"] == "not_configured"
        async with httpx.AsyncClient(trust_env=False) as client:
            headers = {**authorization(profile), "mcp-session-id": first}
            assert (await client.delete(url + "/mcp", headers=headers)).status_code == 404
        async with session(url, profile) as (sdk, second):
            assert first != second and (await call(sdk, "health"))["read_only"]
    assert first not in log.read_text() and second not in log.read_text()
    assert authorization(profile)["Authorization"].split()[1] not in log.read_text()


@pytest.mark.asyncio
async def test_sse_profile_still_uses_real_sdk_settings(tmp_path):
    if os.name != "posix":
        pytest.skip("POSIX process fixture")
    with running(tmp_path, "--transport", "sse", "--demo", "--demo-dir", tmp_path / "demo") as (url, _):
        async with sse_client(url + "/sse") as streams, ClientSession(*streams) as sdk:
            await sdk.initialize()
            assert len((await sdk.list_tools()).tools) == 51
            assert (await call(sdk, "health"))["demo_mode"]


@pytest.mark.asyncio
async def test_http_auth_origin_rotation_and_session_ownership(tmp_path, profile):
    with running(tmp_path, "--transport", "streamable-http", "--connection-profile", profile.root) as (host, log):
        url = host + "/mcp"
        original = authorization(profile)
        async with httpx.AsyncClient(trust_env=False, timeout=8) as client:
            for method in ("GET", "POST", "DELETE"):
                assert (await client.request(method, url)).status_code == 401
                for invalid in ("null", "https://invalid.example", host + ".invalid"):
                    assert (
                        await client.request(method, url, headers={**original, "Origin": invalid})
                    ).status_code == 403
                assert (
                    await client.request(method, url, headers={**original, "Host": "invalid.example"})
                ).status_code == 421
            double = [*original.items(), *original.items()]
            assert (await client.post(url, headers=double)).status_code == 401
            assert (await client.get(url + "?key=unused", headers=original)).status_code == 404
            accepted = {"Accept": "application/json, text/event-stream", "Origin": host}
            init = await client.post(
                url,
                headers={**original, **accepted},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "fixture", "version": "1"},
                    },
                },
            )
            assert init.status_code == 200
            session_id = init.headers["mcp-session-id"]
            sid_header = {"mcp-session-id": session_id, "mcp-protocol-version": "2025-11-25"}
            ready = await client.post(
                url,
                headers={**original, **accepted, **sid_header},
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            assert ready.status_code == 202
            async with client.stream(
                "GET", url, headers={**original, **sid_header, "Accept": "text/event-stream"}
            ) as stream:
                assert stream.status_code == 200
                rotated = CliRunner().invoke(main, ["companion", "rotate-token", "--profile", str(profile.root)])
                assert rotated.exit_code == 0
                assert "Bearer" not in rotated.output
                assert await asyncio.wait_for(stream.aread(), timeout=4) == b""
            assert (await client.delete(url, headers={**original, **sid_header})).status_code == 401
            current = authorization(profile)
            assert (await client.delete(url, headers={**current, **sid_header})).status_code == 404
            async with session(host, profile) as (sdk, new_id):
                assert new_id != session_id and (await call(sdk, "health"))["read_only"]
    assert session_id not in log.read_text()


@pytest.mark.asyncio
async def test_cancel_and_resume_over_streamable_http(tmp_path, profile, binary):
    with running(
        tmp_path, "--transport", "streamable-http", "--connection-profile", profile.root, "--companion", binary
    ) as (host, _):
        request_id = asyncio.get_running_loop().create_future()

        async def observe(response):
            if response.request.method != "POST":
                return
            obj = json.loads(response.request.content)
            if obj.get("params", {}).get("arguments", {}).get("wait_seconds") and not request_id.done():
                request_id.set_result(obj["id"])

        async with httpx.AsyncClient(
            trust_env=False, headers=authorization(profile), event_hooks={"response": [observe]}, timeout=15
        ) as client:
            async with streamable_http_client(host + "/mcp", http_client=client) as (read, write, _):
                async with ClientSession(read, write) as sdk:
                    await sdk.initialize()
                    current = await call(sdk, "events", group="wxid_alice")
                    assert [e["seq"] for e in current["events"]] == [1]
                    cursor = current["next_cursor"]
                    pending = asyncio.create_task(
                        call(sdk, "events", group="wxid_alice", cursor=cursor, wait_seconds=20)
                    )
                    try:
                        number = await asyncio.wait_for(request_id, 5)
                        await sdk.send_notification(
                            types.ClientNotification(
                                types.CancelledNotification(params=types.CancelledNotificationParams(requestId=number))
                            )
                        )
                        with pytest.raises(McpError, match="[Cc]ancel"):
                            await asyncio.wait_for(pending, 5)
                    finally:
                        if not pending.done():
                            pending.cancel()
                            await asyncio.gather(pending, return_exceptions=True)
                    assert (await call(sdk, "health"))["state"] == "ready"
        publish(profile)
        async with session(host, profile) as (sdk, _):
            next_page = await call(sdk, "events", group="wxid_alice", cursor=cursor)
            assert next_page["status"] == "ok"
            assert next_page["events"] == [{"seq": 2, "kind": "messages_changed"}]


def publish(profile, name="wxid_alice"):
    path = profile.root / "instances.json"
    data = read_json(path)
    instance = data["instances"][0]
    room = next(room for room in instance["conversations"] if room["id"] == name)
    room["head"] += 1
    room["events"].append({"seq": room["head"], "kind": "messages_changed"})
    write_json(path, data, replace=True)


@pytest.mark.asyncio
async def test_two_subscribers_close_independently_and_revocation_stops_hints(tmp_path, profile, binary):
    updates = asyncio.Queue()
    uri = "wechat-core://events/wxid_alice"

    async def notify(message):
        if isinstance(message, types.ServerNotification) and isinstance(
            message.root, types.ResourceUpdatedNotification
        ):
            await updates.put(str(message.root.params.uri))

    with running(
        tmp_path, "--transport", "streamable-http", "--connection-profile", profile.root, "--companion", binary
    ) as (host, _):
        async with session(host, profile, message_handler=notify) as (first, _):
            await first.subscribe_resource(uri)
            head = await first.read_resource(uri)
            assert json.loads(head.contents[0].text)["state"] == "available"
            async with session(host, profile) as (second, _):
                await second.subscribe_resource(uri)
            publish(profile)
            assert await asyncio.wait_for(updates.get(), 6) == uri
            await first.unsubscribe_resource(uri)
            publish(profile)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(updates.get(), 1.1)
            await first.subscribe_resource(uri)
            profile.update(grants=["read"])
            publish(profile)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(updates.get(), 1.1)
            denied = await call(first, "events", group="wxid_alice")
            assert denied["code"] == "permission_denied"
            assert (await call(first, "messages", session="wxid_alice"))["count"] > 0


@pytest.mark.parametrize(
    "args",
    [
        ["--transport", "streamable-http"],
        ["--transport", "streamable-http", "--host", "0.0.0.0"],
        ["--transport", "sse", "--host", "0.0.0.0"],
        ["--transport", "streamable-http", "--port", "0"],
        ["--transport", "sse", "--connection-profile", "unused"],
        ["--demo", "--connection-profile", "unused"],
        ["--db-dir", "unused", "--connection-profile", "unused"],
        ["--config", "unused", "--connection-profile", "unused"],
        ["--companion", "unused"],
        ["--http-token-file", "unused"],
    ],
)
def test_conflicting_options_stop_before_loading_a_default_account(args, monkeypatch):
    def forbid(*_args, **_kwargs):
        raise AssertionError("Implicit account access")

    monkeypatch.setattr("wechat_mcp.cli._load_cli_config_strict", forbid)
    monkeypatch.setattr("wechat_mcp.demo.create_demo_workspace", forbid)
    result = CliRunner().invoke(main, ["mcp", *args])
    assert result.exit_code == 2 and "Usage:" in result.output


@pytest.mark.asyncio
async def test_http_demo_filters_registry_even_when_tool_has_no_argument_metadata():
    from mcp.server.fastmcp import FastMCP

    from wechat_mcp.mcp.http import restrict_demo_tools

    server = FastMCP("fixture")

    @server.tool()
    def wechat_core_health() -> dict:
        return {}

    @server.tool()
    def future_capability() -> dict:
        return {}

    restrict_demo_tools(server)
    assert [item.name for item in await server.list_tools()] == ["wechat_core_health"]


@pytest.mark.asyncio
async def test_streamable_demo_only_exposes_reads(tmp_path, profile):
    with running(
        tmp_path,
        "--transport",
        "streamable-http",
        "--demo",
        "--demo-dir",
        tmp_path / "demo",
        "--http-token-file",
        profile.root / "http-token",
    ) as (url, _):
        async with session(url, profile) as (sdk, _):
            names = {t.name for t in (await sdk.list_tools()).tools}
            assert "wechat_core_messages" in names and "wechat_chats" in names
            assert names.isdisjoint(
                {
                    "wechat_core_send_text",
                    "wechat_core_queue_control",
                    "wechat_core_import_zip",
                    "wechat_core_media_export",
                    "wechat_sync",
                    "wechat_core_reconcile",
                    "wechat_core_search_all",
                }
            )
            assert (await call(sdk, "health"))["demo_mode"]


@pytest.mark.parametrize("kind", ["public", "empty", "invalid", "alias", "absent", "too_big"])
def test_bad_credential_file_rejected_without_mutation(profile, kind, tmp_path):
    file = profile.root / "http-token"
    if kind == "public":
        file.chmod(0o644)
    elif kind == "empty":
        file.write_bytes(b"")
    elif kind == "invalid":
        file.write_bytes(b"$" * 48)
    elif kind == "alias":
        file.symlink_to(file.rename(tmp_path / "elsewhere"))
    elif kind == "absent":
        file.unlink()
    elif kind == "too_big":
        file.write_bytes(b"T" * 513)
    target = tmp_path / "must-not-create"
    result = CliRunner().invoke(
        main,
        ["mcp", "--transport", "streamable-http", "--demo", "--demo-dir", str(target), "--http-token-file", str(file)],
    )
    assert result.exit_code != 0 and not target.exists()
    if kind == "public":
        assert file.stat().st_mode & 0o077


@pytest.mark.asyncio
async def test_two_running_accounts_with_identical_conversation_ids_and_distinct_data(tmp_path, profile, binary):
    import sqlite3
    from contextlib import closing

    from wechat_mcp.companion.profile import Profile
    from wechat_mcp.db.shards import md5_table

    root = tmp_path / "other"
    created = CliRunner().invoke(main, ["companion", "init-demo", "--profile", str(root), "--name", "bravo"])
    assert created.exit_code == 0
    second = Profile(root)
    first_tag, second_tag = "fixture-alpha-only", "fixture-bravo-only"
    for owner, marker in ((profile, first_tag), (second, second_tag)):
        folder = owner.snapshot() / "decrypted" / "message"
        with closing(sqlite3.connect(folder / "message_0.db")) as db, db:
            count = db.execute(
                f'UPDATE "{md5_table("wxid_alice")}" SET message_content=? WHERE local_type=1', (marker,)
            )
            assert count.rowcount > 0

    def server(owner):
        return running(
            tmp_path, "--transport", "streamable-http", "--connection-profile", owner.root, "--companion", binary
        )

    with server(profile) as (alpha_url, alpha_log), server(second) as (bravo_url, bravo_log):
        async with session(alpha_url, profile) as (alpha, _), session(bravo_url, second) as (bravo, _):
            first, other = await asyncio.gather(
                call(alpha, "messages", session="wxid_alice"), call(bravo, "messages", session="wxid_alice")
            )
            assert first_tag in json.dumps(first) and second_tag not in json.dumps(first)
            assert second_tag in json.dumps(other) and first_tag not in json.dumps(other)
            async with httpx.AsyncClient(trust_env=False) as client:
                result = await client.get(bravo_url + "/mcp", headers=authorization(profile))
                assert result.status_code == 401
            saved = (await call(alpha, "events", group="wxid_alice"))["next_cursor"]
            assert (await call(bravo, "events", group="wxid_alice", cursor=saved))["gap"] == "scope_changed"
            revoked = CliRunner().invoke(main, ["companion", "policy", "--profile", str(profile.root), "--disabled"])
            assert revoked.exit_code == 0
            assert (await call(alpha, "search", session="wxid_alice", query=first_tag))["code"] == "disabled"
            assert (await call(alpha, "instances"))["instances"] == []
            assert second_tag in json.dumps(await call(bravo, "search", session="wxid_alice", query=second_tag))
    for log in (alpha_log, bravo_log):
        assert first_tag not in log.read_text() and second_tag not in log.read_text()


@pytest.mark.asyncio
async def test_streamable_limits_and_capacity_recovery(tmp_path, profile):
    with running(tmp_path, "--transport", "streamable-http", "--connection-profile", profile.root) as (address, _):
        url = address + "/mcp"
        headers = {**authorization(profile), "Accept": "application/json, text/event-stream"}
        async with httpx.AsyncClient(trust_env=False, headers=headers, timeout=15) as client:

            async def start(number):
                return await client.post(
                    url,
                    json={
                        "jsonrpc": "2.0",
                        "id": number,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "fixture", "version": "1"},
                        },
                    },
                )

            async def end(sid):
                response = await client.delete(
                    url, headers={"mcp-session-id": sid, "mcp-protocol-version": "2025-11-25"}
                )
                assert response.status_code == 200

            too_big = await client.post(
                url, content=b" " * (1024 * 1024 + 1), headers={"Content-Type": "application/json"}
            )
            assert too_big.status_code == 413
            sessions = await asyncio.gather(*(start(i) for i in range(32)))
            assert all(record.status_code == 200 for record in sessions)
            ids = [record.headers["mcp-session-id"] for record in sessions]
            assert len(set(ids)) == 32
            assert (await start(33)).status_code == 503
            await end(ids.pop())
            replacement = await start(34)
            assert replacement.status_code == 200
            ids.append(replacement.headers["mcp-session-id"])
            # An expired token cannot issue DELETE. Its sessions must not consume
            # every slot for the five-minute idle timeout after rotation.
            rotated = CliRunner().invoke(main, ["companion", "rotate-token", "--profile", str(profile.root)])
            assert rotated.exit_code == 0
            client.headers.update(authorization(profile))
            fresh = await start(35)
            assert fresh.status_code == 200
            fresh_id = fresh.headers["mcp-session-id"]
            assert fresh_id not in ids
            await end(fresh_id)
            assert (await client.delete(url, headers={"mcp-session-id": ids[0]})).status_code == 404
            reopened = await asyncio.gather(*(start(i) for i in range(32)))
            assert all(record.status_code == 200 for record in reopened)
            await asyncio.gather(*(end(record.headers["mcp-session-id"]) for record in reopened))
