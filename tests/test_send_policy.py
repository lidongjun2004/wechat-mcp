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

"""Comprehensive tests for outbound send safety guardrails, quotas, breaker, and approvals."""
from __future__ import annotations

import asyncio
import contextlib
import json
import random
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path

from click.testing import CliRunner
import pytest

from wechat_mcp import send as send_mod
from wechat_mcp.cli import main
from wechat_mcp.config import Config, load_config
from wechat_mcp.db.reader import HistoryReader
from wechat_mcp.doctor import run_doctor
from wechat_mcp.mcp.server import TOOL_REQUIRED, create_mcp_server
from wechat_mcp.reply import (
    DeliveryState,
    IncomingMessage,
    OutboundLedger,
    OutboundRequest,
    ReplyEngine,
    ReplyRule,
    RuleSet,
    SendResult,
)
from wechat_mcp.send_policy import (
    SendSafetyPolicy,
    compute_reply_jitter,
    is_group_target,
    is_in_quiet_hours,
    is_xml_payload,
    normalize_body_hash,
)


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _ok_urlopen(calls: list):
    def _fake(request, timeout):
        calls.append(request)
        return _FakeResponse(b'{"status":"ok","retcode":0}')

    return _fake


def test_policy_helpers_and_unrestricted_and_config_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert is_group_target("123456@chatroom") is True
    assert is_group_target("abc@im.chatroom") is True
    assert is_group_target("wxid_alice") is False
    assert is_group_target("filehelper") is False

    assert is_xml_payload("<msg><appmsg><title>hi</title></appmsg></msg>") is True
    assert is_xml_payload('<?xml version="1.0"?><xml><a/></xml>') is True
    assert is_xml_payload('<sysmsg type="revokemsg"><revokemsg/></sysmsg>') is True
    assert is_xml_payload("3 < 5 and 7 > 2") is False
    assert is_xml_payload("<3 you") is False

    assert normalize_body_hash("  Hello   World \n") == normalize_body_hash("hello world")

    unr = SendSafetyPolicy.unrestricted()
    assert unr.require_allowlist is False
    assert unr.allow_groups is True
    assert unr.block_xml_payloads is False
    assert unr.max_per_minute == 0
    assert unr.circuit_breaker_threshold == 0
    assert compute_reply_jitter(unr, "hello") == 0.0

    pol = SendSafetyPolicy(reply_jitter_min_seconds=2.0, reply_jitter_max_seconds=6.0)
    rng = random.Random(42)
    for txt in ("hi", "x" * 600):
        j = compute_reply_jitter(pol, txt, rng=rng)
        assert 2.0 <= j <= 6.0

    # Config env/JSON roundtrip & safe to_dict
    db_dir = tmp_path / "wxid_cfg" / "db_storage"
    db_dir.mkdir(parents=True)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_dir": str(db_dir),
                "send_require_allowlist": False,
                "send_allow_groups": True,
                "send_max_per_minute": 5,
                "send_quiet_hours": "23:30-07:30",
                "send_approval_mode": "non_allowlist",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("WECHAT_SEND_MAX_PER_HOUR", "40")
    monkeypatch.setenv("WECHAT_REPLY_JITTER_MIN_SECONDS", "1.5")
    monkeypatch.setenv("WECHAT_REPLY_JITTER_MAX_SECONDS", "4.5")
    cfg = load_config(config_file=cfg_file)
    assert cfg.send_require_allowlist is False
    assert cfg.send_allow_groups is True
    assert cfg.send_max_per_minute == 5
    assert cfg.send_max_per_hour == 40
    assert cfg.send_quiet_hours == "23:30-07:30"
    assert cfg.send_approval_mode == "non_allowlist"
    assert cfg.send_reply_jitter_min_seconds == 1.5
    assert cfg.send_reply_jitter_max_seconds == 4.5
    d = cfg.to_dict()
    assert d["send_max_per_hour"] == 40
    assert d["send_quiet_hours"] == "23:30-07:30"
    assert d["send_approval_mode"] == "non_allowlist"


def test_default_require_allowlist_and_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(tmp_path / "outbound.sqlite"))
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    monkeypatch.setenv("WECHAT_SEND_MIN_TARGET_INTERVAL", "0")
    monkeypatch.setenv("WECHAT_SEND_MIN_GLOBAL_INTERVAL", "0")
    monkeypatch.setenv("WECHAT_SEND_MAX_PER_MINUTE", "20")
    monkeypatch.delenv("WECHAT_SEND_ALLOWED_TARGETS", raising=False)
    monkeypatch.delenv("WECHAT_SEND_REQUIRE_ALLOWLIST", raising=False)
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))

    # Default require_allowlist=True rejects unlisted targets
    with pytest.raises(send_mod.SendTargetBlockedError):
        send_mod.send_text("wxid_unlisted", "hello", "k_unlisted")
    assert len(calls) == 0

    # filehelper is always allowed by default unless in blocked_targets
    res_self = send_mod.send_text("filehelper", "self ok", "k_self")
    assert res_self["status"] == "ok"
    assert len(calls) == 1

    # Even with explicit WECHAT_SEND_ALLOWED_TARGETS omitting filehelper, filehelper still works
    monkeypatch.setenv("WECHAT_SEND_ALLOWED_TARGETS", "wxid_alice")
    res_self2 = send_mod.send_text("filehelper", "self still ok", "k_self2")
    assert res_self2["status"] == "ok"
    res_alice = send_mod.send_text("wxid_alice", "hi alice", "k_alice")
    assert res_alice["status"] == "ok"
    with pytest.raises(send_mod.SendTargetBlockedError):
        send_mod.send_text("wxid_bob", "nope", "k_bob")

    # Blocking filehelper explicitly overrides its exemption
    monkeypatch.setenv("WECHAT_SEND_BLOCKED_TARGETS", "filehelper")
    with pytest.raises(send_mod.SendTargetBlockedError):
        send_mod.send_text("filehelper", "blocked self", "k_self_blk")

    # Explicit opt-out via WECHAT_SEND_REQUIRE_ALLOWLIST=0 allows unlisted targets
    monkeypatch.delenv("WECHAT_SEND_BLOCKED_TARGETS", raising=False)
    monkeypatch.setenv("WECHAT_SEND_REQUIRE_ALLOWLIST", "0")
    res_opt = send_mod.send_text("wxid_unlisted", "now allowed", "k_opt_out")
    assert res_opt["status"] == "ok"


def test_group_target_xml_and_length_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(tmp_path / "outbound.sqlite"))
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    monkeypatch.setenv("WECHAT_SEND_ALLOWED_TARGETS", "12345@chatroom,wxid_alice")
    monkeypatch.setenv("WECHAT_SEND_MIN_GLOBAL_INTERVAL", "0")
    monkeypatch.setenv("WECHAT_SEND_MIN_TARGET_INTERVAL", "0")
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))

    # Group blocked by default even if listed in allowed_targets
    with pytest.raises(send_mod.SendTargetBlockedError):
        send_mod.send_text("12345@chatroom", "hello group", "k_grp_1")
    with pytest.raises(send_mod.SendTargetBlockedError):
        send_mod.send_text("999@im.chatroom", "hello wecom", "k_grp_2")

    # XML blocked
    with pytest.raises(send_mod.SendContentBlockedError):
        send_mod.send_text("wxid_alice", "<msg><appmsg><title>ad</title></appmsg></msg>", "k_xml_1")
    with pytest.raises(send_mod.SendContentBlockedError):
        send_mod.send_text("wxid_alice", '<?xml version="1.0"?><xml/>', "k_xml_2")

    # Over max_body_length (500) blocked
    with pytest.raises(send_mod.SendContentBlockedError):
        send_mod.send_text("wxid_alice", "a" * 501, "k_long")
    assert len(calls) == 0

    # Exactly 500 chars and plain math inequalities allowed
    assert send_mod.send_text("wxid_alice", "b" * 500, "k_500")["status"] == "ok"
    assert send_mod.send_text("wxid_alice", "x < 5 and y > 2", "k_math")["status"] == "ok"

    # Opt-in groups works when allow_groups=True
    monkeypatch.setenv("WECHAT_SEND_ALLOW_GROUPS", "1")
    assert send_mod.send_text("12345@chatroom", "group enabled", "k_grp_ok")["status"] == "ok"


def test_concurrent_send_threads_respect_rate_and_global_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ledger_path = tmp_path / "outbound.sqlite"
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(ledger_path))
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    targets = [f"wxid_t{i}" for i in range(8)]
    monkeypatch.setenv("WECHAT_SEND_ALLOWED_TARGETS", ",".join(targets))

    calls: list = []
    lock = threading.Lock()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout: (time.sleep(0.02), lock.acquire(), calls.append(req), lock.release(), _FakeResponse(b'{"status":"ok"}'))[-1],
    )

    # 1. Race 8 threads with max_per_minute=3, min_global_interval=0 -> at most 3 sent
    pol_burst = SendSafetyPolicy(
        allowed_targets=tuple(targets),
        max_per_minute=3,
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
    )
    barrier = threading.Barrier(8)
    outcomes: list[str] = []

    def burst_worker(idx: int) -> None:
        barrier.wait()
        try:
            res = send_mod.send_text(
                targets[idx], f"msg {idx}", f"k_burst_{idx}", policy=pol_burst
            )
            with lock:
                outcomes.append(res["status"])
        except send_mod.SendRateLimitedError:
            with lock:
                outcomes.append("rate_limited")

    threads = [threading.Thread(target=burst_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert outcomes.count("ok") == 3
    assert outcomes.count("rate_limited") == 5
    assert len(calls) == 3

    # 2. Race 5 threads against fresh ledger with min_global_interval_seconds=3.0 -> at most 1 sent
    ledger2 = OutboundLedger(tmp_path / "outbound2.sqlite")
    pol_global = SendSafetyPolicy(
        allowed_targets=tuple(targets),
        min_global_interval_seconds=3.0,
        min_target_interval_seconds=0.0,
        max_per_minute=10,
    )
    calls2: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls2))
    barrier2 = threading.Barrier(5)
    outcomes2: list[str] = []

    def global_worker(idx: int) -> None:
        barrier2.wait()
        try:
            res = send_mod.send_text(
                targets[idx],
                f"gmsg {idx}",
                f"k_glob_{idx}",
                ledger=ledger2,
                policy=pol_global,
            )
            with lock:
                outcomes2.append(res["status"])
        except send_mod.SendRateLimitedError:
            with lock:
                outcomes2.append("rate_limited")

    threads2 = [threading.Thread(target=global_worker, args=(i,)) for i in range(5)]
    for t in threads2:
        t.start()
    for t in threads2:
        t.join()

    assert outcomes2.count("ok") == 1
    assert outcomes2.count("rate_limited") == 4
    assert len(calls2) == 1


def test_sliding_window_quotas_and_broadcast_dedupe(tmp_path: Path):
    ledger = OutboundLedger(tmp_path / "outbound.sqlite")
    pol = SendSafetyPolicy(
        allowed_targets=("wxid_1", "wxid_2", "wxid_3", "wxid_4"),
        min_target_interval_seconds=0.0,
        min_global_interval_seconds=0.0,
        max_per_minute=10,
        max_per_hour=2,
        max_per_day=3,
        dedupe_window_seconds=300.0,
        max_identical_targets_in_window=2,
    )

    base = 1_700_000_000.0
    day1_10am = time.struct_time((2026, 12, 7, 10, 0, 0, 0, 341, 0))
    day1_12pm = time.struct_time((2026, 12, 7, 12, 0, 0, 0, 341, 0))
    day2_01am = time.struct_time((2026, 12, 8, 1, 0, 0, 1, 342, 0))

    # Hourly quota: 2 in same hour allowed, 3rd rejected
    st1, _ = ledger.claim_for_send_guarded(
        OutboundRequest("h1", "wxid_1", "alpha"), pol, now=base, local_tm=day1_10am
    )
    assert st1 == "claimed"
    ledger.mark_sent("h1", now=base)

    st2, _ = ledger.claim_for_send_guarded(
        OutboundRequest("h2", "wxid_2", "beta"), pol, now=base + 100, local_tm=day1_10am
    )
    assert st2 == "claimed"
    ledger.mark_sent("h2", now=base + 100)

    st3, info3 = ledger.claim_for_send_guarded(
        OutboundRequest("h3", "wxid_3", "gamma"), pol, now=base + 200, local_tm=day1_10am
    )
    assert st3 == "quota_exceeded"
    assert info3["code"] == "max_per_hour"

    # Two hours later on same day: hourly quota refreshed -> 3rd daily message succeeds, 4th hits max_per_day
    st4, _ = ledger.claim_for_send_guarded(
        OutboundRequest("d3", "wxid_3", "gamma"),
        pol,
        now=base + 7200,
        local_tm=day1_12pm,
    )
    assert st4 == "claimed"
    ledger.mark_sent("d3", now=base + 7200)

    st5, info5 = ledger.claim_for_send_guarded(
        OutboundRequest("d4", "wxid_4", "delta"),
        pol,
        now=base + 7250,
        local_tm=day1_12pm,
    )
    assert st5 == "quota_exceeded"
    assert info5["code"] == "max_per_day"

    # Next day after midnight resets daily quota
    st6, _ = ledger.claim_for_send_guarded(
        OutboundRequest("d_next", "wxid_4", "delta"),
        pol,
        now=base + 54000,
        local_tm=day2_01am,
    )
    assert st6 == "claimed"
    ledger.mark_sent("d_next", now=base + 54000)

    # Same-target normalized duplicate and >=3-target broadcast dedupe
    ledger_dup = OutboundLedger(tmp_path / "dup.sqlite")
    pol_dup = SendSafetyPolicy(
        allowed_targets=("wxid_1", "wxid_2", "wxid_3"),
        min_target_interval_seconds=0.0,
        min_global_interval_seconds=0.0,
        max_per_minute=20,
        max_per_hour=50,
        max_per_day=100,
        dedupe_window_seconds=300.0,
        max_identical_targets_in_window=2,
    )
    t0 = base
    assert ledger_dup.claim_for_send_guarded(
        OutboundRequest("b1", "wxid_1", "Broadcast Notice"), pol_dup, now=t0
    )[0] == "claimed"
    ledger_dup.mark_sent("b1", now=t0)

    # Same target with different whitespace/case within dedupe window -> blocked
    dup_st, dup_info = ledger_dup.claim_for_send_guarded(
        OutboundRequest("b1_again", "wxid_1", "  broadcast   notice "), pol_dup, now=t0 + 5
    )
    assert dup_st == "content_blocked"
    assert dup_info["code"] == "duplicate_body"

    # 2nd distinct target allowed; 3rd distinct target blocked (broadcast across >=3 targets)
    assert ledger_dup.claim_for_send_guarded(
        OutboundRequest("b2", "wxid_2", "broadcast notice"), pol_dup, now=t0 + 10
    )[0] == "claimed"
    ledger_dup.mark_sent("b2", now=t0 + 10)

    b3_st, b3_info = ledger_dup.claim_for_send_guarded(
        OutboundRequest("b3", "wxid_3", "BROADCAST NOTICE"), pol_dup, now=t0 + 20
    )
    assert b3_st == "content_blocked"
    assert b3_info["code"] == "broadcast_dedupe"

    # After dedupe window expires, 3rd target is allowed
    assert ledger_dup.claim_for_send_guarded(
        OutboundRequest("b3_later", "wxid_3", "broadcast notice"), pol_dup, now=t0 + 350
    )[0] == "claimed"


def test_overnight_quiet_hours_and_filehelper_exemption(tmp_path: Path):
    def _tm(h: int, m: int) -> time.struct_time:
        return time.struct_time((2026, 12, 7, h, m, 0, 0, 341, 0))

    assert is_in_quiet_hours("23:30-07:30", _tm(23, 30)) is True
    assert is_in_quiet_hours("23:30-07:30", _tm(2, 15)) is True
    assert is_in_quiet_hours("23:30-07:30", _tm(7, 29)) is True
    assert is_in_quiet_hours("23:30-07:30", _tm(7, 30)) is False
    assert is_in_quiet_hours("23:30-07:30", _tm(14, 0)) is False
    assert is_in_quiet_hours("09:00-17:00", _tm(12, 0)) is True
    assert is_in_quiet_hours("09:00-17:00", _tm(18, 0)) is False

    ledger = OutboundLedger(tmp_path / "qh.sqlite")
    pol = SendSafetyPolicy(
        allowed_targets=("wxid_alice",),
        quiet_hours="23:30-07:30",
        quiet_hours_exempt_self=True,
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
    )
    st_other, _ = ledger.claim_for_send_guarded(
        OutboundRequest("q1", "wxid_alice", "late"), pol, now=1000.0, local_tm=_tm(2, 15)
    )
    assert st_other == "quiet_hours"

    st_self, _ = ledger.claim_for_send_guarded(
        OutboundRequest("q2", "filehelper", "note"), pol, now=1000.0, local_tm=_tm(2, 15)
    )
    assert st_self == "claimed"

    # Without exemption, filehelper is also blocked during quiet hours
    pol_strict = SendSafetyPolicy(
        quiet_hours="23:30-07:30",
        quiet_hours_exempt_self=False,
    )
    st_self_strict, _ = ledger.claim_for_send_guarded(
        OutboundRequest("q3", "filehelper", "note"), pol_strict, now=1000.0, local_tm=_tm(2, 15)
    )
    assert st_self_strict == "quiet_hours"


def test_circuit_breaker_trips_and_mcp_queue_control_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_storage = tmp_path / "db_storage"
    (db_storage / "message").mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(db_storage / "message" / "message_0.db")) as db, db:
        db.execute("CREATE TABLE TimeStamp(timestamp INT);")
        db.execute("INSERT INTO TimeStamp VALUES(1700000000);")
        db.commit()

    ledger_path = tmp_path / "runtime" / "outbound.sqlite"
    cfg = Config(
        db_dir=db_storage,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=db_storage,
        decoded_image_dir=tmp_path / "decoded_imgs",
        runtime_dir=tmp_path / "runtime",
        wxid="wxid_self",
        send_api_url="http://127.0.0.1:19999/send_private_msg",
        send_min_global_interval_seconds=0.0,
        send_min_target_interval_seconds=0.0,
        send_max_per_minute=20,
        send_circuit_breaker_threshold=2,
    )
    server = create_mcp_server(config=cfg, reader=HistoryReader(db_storage))

    # Cold health check must NOT create outbound.sqlite and exposes send_policy + queue defaults
    health0 = server.call_tool_sync("wechat_core_health")
    assert health0["send_policy"]["circuit_breaker_threshold"] == 2
    assert health0["queue"]["consecutive_failures"] == 0
    assert health0["queue"]["awaiting_approval"] == 0
    assert not ledger_path.exists()
    tools = asyncio.run(server.list_tools())
    assert len(tools) == 51
    assert len(TOOL_REQUIRED) == 51

    # 1st failure -> consecutive_failures=1, not paused
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout: _FakeResponse(b'{"status":"failed","retcode":1}'),
    )
    res1 = server.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "msg1", "idempotency_key": "cb1"},
    )
    assert res1["status"] == "failed"
    h1 = server.call_tool_sync("wechat_core_health")
    assert h1["queue"]["paused"] is False
    assert h1["queue"]["consecutive_failures"] == 1

    # 2nd consecutive failure -> trips circuit breaker & auto-pauses
    res2 = server.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "msg2", "idempotency_key": "cb2"},
    )
    assert res2["status"] == "failed"
    h2 = server.call_tool_sync("wechat_core_health")
    assert h2["queue"]["paused"] is True
    assert h2["queue"]["consecutive_failures"] == 2
    assert str(h2["queue"]["paused_reason"]).startswith("circuit_breaker:")

    # 3rd attempt refuses immediately while paused
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))
    res3 = server.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "msg3", "idempotency_key": "cb3"},
    )
    assert res3["error_type"] == "QueuePausedError"
    assert len(calls) == 0

    # Resume via wechat_core_queue_control -> clears paused_reason and consecutive_failures
    resumed = server.call_tool_sync("wechat_core_queue_control", {"paused": False})
    assert resumed["paused"] is False
    assert resumed["paused_reason"] is None
    assert resumed["consecutive_failures"] == 0

    res4 = server.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "msg4", "idempotency_key": "cb4"},
    )
    assert res4["status"] == "ok"
    assert len(calls) == 1


def test_approval_queue_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ledger_path = tmp_path / "outbound.sqlite"
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(ledger_path))
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    monkeypatch.setenv("WECHAT_SEND_APPROVAL_MODE", "non_allowlist")
    monkeypatch.setenv("WECHAT_SEND_MIN_GLOBAL_INTERVAL", "0")
    monkeypatch.setenv("WECHAT_SEND_MIN_TARGET_INTERVAL", "0")

    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))

    # filehelper is allowlisted -> sends directly in non_allowlist mode
    self_res = send_mod.send_text("filehelper", "hello self", "k_ap_self")
    assert self_res["status"] == "ok"
    assert len(calls) == 1

    # Non-allowlist target enters awaiting_approval without sending
    pending_res = send_mod.send_text("wxid_stranger", "hi there", "k_ap_1")
    assert pending_res["status"] == "awaiting_approval"
    assert pending_res["deduplicated"] is False
    assert len(calls) == 1

    # Repeating same key returns deduplicated=True
    pending_dup = send_mod.send_text("wxid_stranger", "hi there", "k_ap_1")
    assert pending_dup["status"] == "awaiting_approval"
    assert pending_dup["deduplicated"] is True

    ledger = OutboundLedger(ledger_path)
    approvals = ledger.list_approvals()
    assert len(approvals) == 1 and approvals[0]["idempotency_key"] == "k_ap_1"
    assert ledger.counts()["awaiting_approval"] == 1

    # Failed approve_and_send (e.g. paused queue) leaves row awaiting_approval
    ledger.set_paused(True, reason="hold")
    with pytest.raises(send_mod.QueuePausedError):
        send_mod.approve_and_send("k_ap_1", ledger=ledger)
    assert ledger.get("k_ap_1")["state"] == DeliveryState.AWAITING_APPROVAL.value

    # Resume and approve_and_send delivers it
    ledger.set_paused(False)
    approved_res = send_mod.approve_and_send("k_ap_1", ledger=ledger)
    assert approved_res["status"] == "ok"
    assert len(calls) == 2
    assert ledger.list_approvals() == []

    # approval_mode="all" queues even filehelper, and reject marks rejected
    pol_all = SendSafetyPolicy(approval_mode="all", min_global_interval_seconds=0.0)
    all_res = send_mod.send_text("filehelper", "need ack", "k_ap_all", ledger=ledger, policy=pol_all)
    assert all_res["status"] == "awaiting_approval"
    rej = ledger.reject("k_ap_all", reason="user declined")
    assert rej["status"] == "rejected" and rej["updated"] is True
    with pytest.raises(send_mod.SendApprovalRequiredError):
        send_mod.approve_and_send("k_ap_all", ledger=ledger, policy=pol_all)
    with pytest.raises(send_mod.SendApprovalRequiredError):
        send_mod.send_text("filehelper", "need ack", "k_ap_all", ledger=ledger, policy=pol_all)


def test_reply_engine_with_policy_jitter_and_clean_deferral(tmp_path: Path):
    ledger = OutboundLedger(tmp_path / "reply.sqlite")
    rs = RuleSet([ReplyRule("any", "reply:{msg_id}", match="any")])
    pol = SendSafetyPolicy(
        allowed_targets=("wxid_a", "wxid_b", "wxid_c"),
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
        max_per_minute=2,
        reply_jitter_min_seconds=2.0,
        reply_jitter_max_seconds=4.0,
        circuit_breaker_threshold=2,
    )
    sent: list[OutboundRequest] = []
    sleeps: list[float] = []

    class _RecTransport:
        def send(self, req: OutboundRequest) -> SendResult:
            sent.append(req)
            return SendResult(DeliveryState.SENT, "ok")

    eng = ReplyEngine(
        ledger,
        rs,
        self_wxid="me",
        transport=_RecTransport(),
        policy=pol,
        sleep_fn=sleeps.append,
    )
    eng.ingest(
        [
            IncomingMessage(session="wxid_a", msg_id=1, sender_wxid="wxid_a", text="hi"),
            IncomingMessage(session="wxid_b", msg_id=2, sender_wxid="wxid_b", text="hi"),
            IncomingMessage(session="wxid_c", msg_id=3, sender_wxid="wxid_c", text="hi"),
        ]
    )
    out = eng.flush()
    assert out["sent"] == 2
    assert out["failed"] == 0
    assert out["deferred"] == 1
    assert len(sleeps) >= 1
    assert all(2.0 <= s <= 4.0 for s in sleeps)
    # 3rd message stays pending rather than failing
    assert ledger.get("reply:wxid_c:3")["state"] == "pending"

    # Approval + policy-blocked isolation in ReplyEngine (policy blocks do not trip circuit breaker)
    ledger_ap = OutboundLedger(tmp_path / "reply_ap.sqlite")
    pol_ap = SendSafetyPolicy(
        allowed_targets=("wxid_a",),
        approval_mode="non_allowlist",
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
        reply_jitter_min_seconds=0.0,
        reply_jitter_max_seconds=0.0,
        circuit_breaker_threshold=2,
    )
    rs_grp = RuleSet([ReplyRule("any", "reply:{msg_id}", match="any", allow_group=True)])
    eng_ap = ReplyEngine(
        ledger_ap,
        rs_grp,
        self_wxid="me",
        transport=_RecTransport(),
        policy=pol_ap,
        sleep_fn=lambda _: None,
    )
    eng_ap.ingest(
        [
            IncomingMessage(session="123@chatroom", msg_id=20, sender_wxid="wxid_x", text="hi", is_group=True),
            IncomingMessage(session="wxid_b", msg_id=21, sender_wxid="wxid_b", text="hi"),
        ]
    )
    out_ap = eng_ap.flush()
    assert out_ap["blocked"] == 1
    assert out_ap["awaiting_approval"] == 1
    assert ledger_ap.queue_state()["consecutive_failures"] == 0
    assert ledger_ap.get("reply:wxid_b:21")["state"] == "awaiting_approval"
    ledger_ap.approve("reply:wxid_b:21")
    out_ap2 = eng_ap.flush()
    assert out_ap2["sent"] == 1
    assert ledger_ap.get("reply:wxid_b:21")["state"] == "sent"

    # Circuit breaker in ReplyEngine trips on 2 failures and leaves 3rd row pending
    ledger_cb = OutboundLedger(tmp_path / "reply_cb.sqlite")
    pol_cb = SendSafetyPolicy(
        allowed_targets=("wxid_a", "wxid_b", "wxid_c"),
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
        max_per_minute=10,
        reply_jitter_min_seconds=0.0,
        reply_jitter_max_seconds=0.0,
        circuit_breaker_threshold=2,
    )

    class _FailTransport:
        def send(self, req: OutboundRequest) -> SendResult:
            return SendResult(DeliveryState.FAILED, "down")

    eng_cb = ReplyEngine(
        ledger_cb,
        rs,
        self_wxid="me",
        transport=_FailTransport(),
        policy=pol_cb,
        sleep_fn=lambda _: None,
    )
    eng_cb.ingest(
        [
            IncomingMessage(session="wxid_a", msg_id=10, sender_wxid="wxid_a", text="hi"),
            IncomingMessage(session="wxid_b", msg_id=11, sender_wxid="wxid_b", text="hi"),
            IncomingMessage(session="wxid_c", msg_id=12, sender_wxid="wxid_c", text="hi"),
        ]
    )
    out_cb = eng_cb.flush()
    assert out_cb["failed"] == 2
    assert out_cb["paused"] == 1
    assert out_cb["deferred"] == 1
    assert ledger_cb.is_paused() is True
    assert ledger_cb.get("reply:wxid_c:12")["state"] == "pending"


def test_cli_send_queue_and_doctor_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.delenv("WECHAT_CONFIG_FILE", raising=False)
    ledger_path = tmp_path / "runtime" / "outbound.sqlite"
    runner = CliRunner()

    # Status on cold ledger must NOT create outbound.sqlite
    res_cold = runner.invoke(
        main, ["send-queue", "status", "--ledger", str(ledger_path)]
    )
    assert res_cold.exit_code == 0
    cold_data = json.loads(res_cold.output)
    assert cold_data["exists"] is False
    assert cold_data["policy"]["require_allowlist"] is True
    assert not ledger_path.exists()

    # Pause & resume via CLI
    res_pause = runner.invoke(
        main,
        ["send-queue", "pause", "--reason", "manual hold", "--ledger", str(ledger_path)],
    )
    assert res_pause.exit_code == 0
    assert json.loads(res_pause.output)["paused"] is True
    assert json.loads(res_pause.output)["paused_reason"] == "manual hold"

    res_resume = runner.invoke(
        main, ["send-queue", "resume", "--ledger", str(ledger_path)]
    )
    assert res_resume.exit_code == 0
    assert json.loads(res_resume.output)["paused"] is False

    # Approval workflow via CLI (send -> list -> reject & approve)
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(ledger_path))
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    monkeypatch.setenv("WECHAT_SEND_APPROVAL_MODE", "non_allowlist")
    monkeypatch.setenv("WECHAT_SEND_MIN_GLOBAL_INTERVAL", "0")
    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))

    res_send1 = runner.invoke(
        main,
        ["send", "-t", "wxid_bob", "-b", "hello bob", "-k", "cli_ap_1", "--ledger", str(ledger_path)],
    )
    assert res_send1.exit_code == 0
    assert json.loads(res_send1.output)["status"] == "awaiting_approval"

    res_send2 = runner.invoke(
        main,
        ["send", "-t", "wxid_carol", "-b", "hello carol", "-k", "cli_ap_2", "--ledger", str(ledger_path)],
    )
    assert res_send2.exit_code == 0

    res_list = runner.invoke(
        main, ["send-queue", "list", "--ledger", str(ledger_path)]
    )
    assert res_list.exit_code == 0
    listed = json.loads(res_list.output)
    assert listed["total"] == 2

    res_approve = runner.invoke(
        main, ["send-queue", "approve", "cli_ap_1", "--ledger", str(ledger_path)]
    )
    assert res_approve.exit_code == 0
    assert json.loads(res_approve.output)["status"] == "ok"
    assert len(calls) == 1

    res_reject = runner.invoke(
        main,
        ["send-queue", "reject", "cli_ap_2", "--reason", "not needed", "--ledger", str(ledger_path)],
    )
    assert res_reject.exit_code == 0
    assert json.loads(res_reject.output)["status"] == "rejected"

    # Typed exception on `wechat-mcp send` raises ClickException
    res_xml = runner.invoke(
        main,
        ["send", "-t", "filehelper", "-b", "<msg><appmsg/></msg>", "-k", "cli_xml", "--ledger", str(ledger_path)],
    )
    assert res_xml.exit_code != 0

    # Doctor warnings: (1) unrestricted allowlist with send_api_url, (2) paused circuit breaker
    monkeypatch.setattr("wechat_mcp.doctor.discover_accounts", lambda: [])

    # Cold doctor check with require_allowlist=0 and empty allowed_targets emits warn & creates no ledger
    cold_doc_ledger = tmp_path / "doc_cold" / "outbound.sqlite"
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(cold_doc_ledger))
    monkeypatch.setenv("WECHAT_SEND_REQUIRE_ALLOWLIST", "0")
    monkeypatch.delenv("WECHAT_SEND_ALLOWED_TARGETS", raising=False)
    rep_unlisted = run_doctor(wechat_app_path=tmp_path / "NoApp.app")
    chk_unlisted = {c["id"]: c for c in rep_unlisted["checks"]}["outbound_send"]
    assert chk_unlisted["status"] == "warn"
    assert chk_unlisted["details"]["require_allowlist"] is False
    assert chk_unlisted["details"]["ledger_exists"] is False
    assert not cold_doc_ledger.exists()

    # Existing paused ledger with circuit breaker emits warn and redacts sensitive path/wxid in paused_reason
    monkeypatch.setenv("WECHAT_SEND_REQUIRE_ALLOWLIST", "1")
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(ledger_path))
    led_doc = OutboundLedger(ledger_path)
    led_doc.enqueue(OutboundRequest("cb_doc", "filehelper", "hi"))
    fake_wxid = "wxid_alice999888777"
    fake_home = "/Users/test_user"
    led_doc.mark_failed(
        "cb_doc",
        f"failed for {fake_wxid} at {fake_home}/secret",
        circuit_breaker_threshold=1,
    )
    rep_paused = run_doctor(wechat_app_path=tmp_path / "NoApp.app")
    chk_paused = {c["id"]: c for c in rep_paused["checks"]}["outbound_send"]
    assert chk_paused["status"] == "warn"
    assert chk_paused["details"]["paused"] is True
    assert chk_paused["details"]["consecutive_failures"] >= 1
    serialized_chk = json.dumps(chk_paused)
    assert fake_wxid not in serialized_chk
    assert fake_home not in serialized_chk


def test_legacy_sqlite_migration_and_cli_approve_no_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pre-guardrails SQLite schemas migrate cleanly and CLI approve --no-send queues as pending."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.delenv("WECHAT_CONFIG_FILE", raising=False)
    legacy_path = tmp_path / "legacy.sqlite"
    with contextlib.closing(sqlite3.connect(legacy_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE outbound_ledger (
                idempotency_key TEXT PRIMARY KEY,
                target TEXT NOT NULL,
                body TEXT NOT NULL,
                source_msg_id INTEGER,
                reply_to TEXT,
                state TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                metadata TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE queue_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                paused INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute("INSERT INTO queue_state(id, paused) VALUES (1, 0);")
        conn.execute(
            """
            INSERT INTO outbound_ledger
            VALUES ('legacy_ap', 'wxid_bob', 'hello', NULL, NULL, 'awaiting_approval', 0, NULL, NULL, 100.0, 100.0);
            """
        )
        conn.commit()

    ledger = OutboundLedger(legacy_path)
    qstate = ledger.queue_state()
    assert qstate["paused"] is False
    assert qstate["consecutive_failures"] == 0
    assert ledger.counts()["awaiting_approval"] == 1

    monkeypatch.delenv("WECHAT_SEND_API", raising=False)
    monkeypatch.delenv("ONEBOT_SEND_API", raising=False)
    res = CliRunner().invoke(
        main,
        ["send-queue", "approve", "legacy_ap", "--no-send", "--ledger", str(legacy_path)],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["status"] == "pending"
    assert data["updated"] is True
    assert ledger.get("legacy_ap")["state"] == "pending"


def test_p1_1_config_fallback_preserves_guardrails_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-1: missing WeChat accounts preserves config.json guardrails; bad/missing config fails closed."""
    from wechat_mcp.config import WeChatConfigError

    monkeypatch.setattr("wechat_mcp.config.discover_accounts", lambda: [])
    monkeypatch.setattr("wechat_mcp.doctor.discover_accounts", lambda: [])
    monkeypatch.delenv("WECHAT_SEND_API", raising=False)
    monkeypatch.delenv("WECHAT_SEND_BLOCKED_TARGETS", raising=False)
    monkeypatch.delenv("WECHAT_SEND_APPROVAL_MODE", raising=False)

    home = tmp_path / "home"
    dec_dir = tmp_path / "decrypted"
    dec_dir.mkdir(parents=True)
    runtime_dir = tmp_path / "runtime"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)

    cfg_path = tmp_path / "guardrail_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "decrypted_dir": str(dec_dir),
                "runtime_dir": str(runtime_dir),
                "wxid": "wxid_self",
                "send_api_url": "http://127.0.0.1:19999/send_private_msg",
                "send_blocked_targets": ["filehelper"],
                "send_approval_mode": "non_allowlist",
                "send_max_per_minute": 7,
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    # `send-queue status` preserves config.json policy without creating ledger
    res_sq = runner.invoke(
        main,
        ["send-queue", "status", "--config", str(cfg_path)],
    )
    assert res_sq.exit_code == 0
    sq_data = json.loads(res_sq.output)
    assert sq_data["exists"] is False
    assert sq_data["policy"]["approval_mode"] == "non_allowlist"
    assert sq_data["policy"]["max_per_minute"] == 7
    assert not (runtime_dir / "outbound.sqlite").exists()

    # Even without local WeChat accounts, `send` still enforces send_blocked_targets from config.json
    res_send = runner.invoke(
        main,
        ["send", "-t", "filehelper", "-b", "blocked", "-k", "k_fb1", "--config", str(cfg_path)],
    )
    assert res_send.exit_code != 0
    assert "blocked_targets" in res_send.output

    # `doctor` preserves config.json send_* guardrails when no accounts are discovered
    rep_doc = run_doctor(config_file=str(cfg_path), wechat_app_path=tmp_path / "NoApp.app")
    chk_out = {c["id"]: c for c in rep_doc["checks"]}["outbound_send"]
    assert chk_out["details"]["configured"] is True
    assert chk_out["details"]["approval_mode"] == "non_allowlist"
    assert chk_out["details"]["quotas"]["max_per_minute"] == 7

    # `mcp` passes fallback config (preserving guardrails) when WeChat source is absent
    with pytest.MonkeyPatch.context() as mp:
        captured: dict = {}

        class _DummyServer:
            def run(self, **_kw):
                return None

        def _fake_create(cfg_arg=None, **kwargs):
            captured["cfg"] = cfg_arg
            captured["kwargs"] = kwargs
            return _DummyServer()

        mp.setattr("wechat_mcp.mcp.create_mcp_server", _fake_create)
        res_mcp = runner.invoke(main, ["mcp", "--config", str(cfg_path)])
        assert res_mcp.exit_code == 0
        assert captured["cfg"] is not None
        assert captured["cfg"].send_blocked_targets == ["filehelper"]
        assert captured["cfg"].send_approval_mode == "non_allowlist"

    # Missing explicit --config, invalid JSON, and invalid send_* values fail closed
    missing_cfg = tmp_path / "missing.json"
    for cmd in (
        ["send", "-t", "filehelper", "-b", "hi", "--config", str(missing_cfg)],
        ["send-queue", "status", "--config", str(missing_cfg)],
        ["mcp", "--config", str(missing_cfg)],
    ):
        r = runner.invoke(main, cmd)
        assert r.exit_code != 0

    bad_json_cfg = tmp_path / "bad.json"
    bad_json_cfg.write_text("{broken json", encoding="utf-8")
    for cmd in (
        ["send", "-t", "filehelper", "-b", "hi", "--config", str(bad_json_cfg)],
        ["send-queue", "status", "--config", str(bad_json_cfg)],
        ["mcp", "--config", str(bad_json_cfg)],
    ):
        r = runner.invoke(main, cmd)
        assert r.exit_code != 0

    bad_policy_cfg = tmp_path / "bad_policy.json"
    bad_policy_cfg.write_text(json.dumps({"send_approval_mode": "bogus"}), encoding="utf-8")
    assert runner.invoke(main, ["send-queue", "status", "--config", str(bad_policy_cfg)]).exit_code != 0
    assert runner.invoke(main, ["mcp", "--config", str(bad_policy_cfg)]).exit_code != 0
    assert runner.invoke(main, ["reply", "--once", "--config", str(bad_policy_cfg)]).exit_code != 0

    # Direct create_mcp_server() startup fails closed on invalid default config.json
    default_cfg_dir = home / ".config" / "wechat-mcp"
    default_cfg_dir.mkdir(parents=True)
    (default_cfg_dir / "config.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(WeChatConfigError):
        create_mcp_server()


def test_p1_2_mcp_send_text_cold_start_zero_write_when_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-2: unconfigured wechat_core_send_text never creates outbound.sqlite or writes into recall_dir."""
    monkeypatch.delenv("WECHAT_SEND_API", raising=False)
    monkeypatch.delenv("ONEBOT_SEND_API", raising=False)
    monkeypatch.delenv("WECHAT_SEND_LEDGER", raising=False)

    dec_dir = tmp_path / "decrypted"
    dec_dir.mkdir()
    runtime_dir = tmp_path / "runtime"
    cfg = Config(
        db_dir=dec_dir,
        wechat_base_dir=tmp_path,
        keys_file=tmp_path / "keys.json",
        decrypted_dir=dec_dir,
        decoded_image_dir=tmp_path / "decoded_imgs",
        runtime_dir=runtime_dir,
        wxid="wxid_self",
    )
    server = create_mcp_server(config=cfg, reader=HistoryReader(dec_dir))
    res = server.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "hi", "idempotency_key": "k_cold"},
    )
    assert res["error_type"] == "SendAdapterNotConfiguredError"
    assert not (runtime_dir / "outbound.sqlite").exists()
    assert not (dec_dir / "outbound.sqlite").exists()

    # Also verify config=None with reader=HistoryReader(dec_dir) never places outbound.sqlite in dec_dir
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    server_no_cfg = create_mcp_server(reader=HistoryReader(dec_dir))
    res2 = server_no_cfg.call_tool_sync(
        "wechat_core_send_text",
        {"target": "filehelper", "body": "hi", "idempotency_key": "k_cold2"},
    )
    assert res2["error_type"] == "SendAdapterNotConfiguredError"
    assert not (dec_dir / "outbound.sqlite").exists()
    assert not (tmp_path / "home" / ".local/share/wechat-mcp/runtime/outbound.sqlite").exists()


def test_p1_3_concurrent_legacy_sqlite_migration(tmp_path: Path):
    """P1-3: concurrent OutboundLedger initializations on a legacy DB serialize cleanly via BEGIN IMMEDIATE."""
    legacy_path = tmp_path / "concurrent_legacy.sqlite"
    with contextlib.closing(sqlite3.connect(legacy_path)) as conn:
        conn.execute(
            """
            CREATE TABLE outbound_ledger (
                idempotency_key TEXT PRIMARY KEY,
                target TEXT NOT NULL,
                body TEXT NOT NULL,
                source_msg_id INTEGER,
                reply_to TEXT,
                state TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                metadata TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE queue_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                paused INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute("INSERT INTO queue_state(id, paused) VALUES (1, 0);")
        conn.commit()

    barrier = threading.Barrier(6)
    errors: list[Exception] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            led = OutboundLedger(legacy_path)
            assert led.queue_state()["consecutive_failures"] == 0
        except Exception as exc:  # pragma: no cover
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []


def test_p1_4_invalid_env_and_corrupt_ledger_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-4: invalid WECHAT_SEND_* env fails cleanly in doctor/CLI, and corrupt ledger reports warn."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setattr("wechat_mcp.doctor.discover_accounts", lambda: [])

    # 1. Invalid WECHAT_SEND_* env var
    monkeypatch.setenv("WECHAT_SEND_MAX_PER_MINUTE", "not_an_int")
    rep = run_doctor(wechat_app_path=tmp_path / "NoApp.app")
    chk = {c["id"]: c for c in rep["checks"]}["outbound_send"]
    assert chk["status"] == "fail"
    assert "Invalid" in chk["summary"]

    runner = CliRunner()
    res_status = runner.invoke(main, ["send-queue", "status"])
    assert res_status.exit_code != 0
    assert "Error:" in res_status.output

    # 2. Corrupt outbound.sqlite file reports warn with ledger_exists=True (never False)
    monkeypatch.setenv("WECHAT_SEND_MAX_PER_MINUTE", "3")
    corrupt_ledger = tmp_path / "corrupt #1.sqlite"
    corrupt_ledger.write_bytes(b"definitely not a sqlite database")
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(corrupt_ledger))
    rep_corrupt = run_doctor(wechat_app_path=tmp_path / "NoApp.app")
    chk_corrupt = {c["id"]: c for c in rep_corrupt["checks"]}["outbound_send"]
    assert chk_corrupt["status"] == "warn"
    assert chk_corrupt["details"]["ledger_exists"] is True
    assert chk_corrupt["details"]["ledger_unreadable"] is True


def test_p1_5_and_p2_1_reply_engine_no_head_of_line_blocking_and_jitter_flag(tmp_path: Path):
    """P1-5 & P2-1: target-scoped deferrals do not block eligible peers, and jitter only fires after actual sends."""
    rs = RuleSet([ReplyRule("any", "ok:{msg_id}", match="any")])

    class _RecTransport:
        def __init__(self) -> None:
            self.sent: list[OutboundRequest] = []

        def send(self, req: OutboundRequest) -> SendResult:
            self.sent.append(req)
            return SendResult(DeliveryState.SENT, "ok")

    # 1. min_target_interval on wxid_alice must NOT starve wxid_bob
    ledger1 = OutboundLedger(tmp_path / "hol_target.sqlite")
    pol1 = SendSafetyPolicy(
        allowed_targets=("wxid_alice", "wxid_bob"),
        min_target_interval_seconds=60.0,
        min_global_interval_seconds=0.0,
        max_per_minute=10,
        reply_jitter_min_seconds=0.0,
        reply_jitter_max_seconds=0.0,
    )
    ledger1.claim_for_send_guarded(OutboundRequest("seed", "wxid_alice", "prior"), pol1)
    ledger1.mark_sent("seed")

    tr1 = _RecTransport()
    eng1 = ReplyEngine(ledger1, rs, self_wxid="me", transport=tr1, policy=pol1, sleep_fn=lambda _: None)
    eng1.ingest(
        [
            IncomingMessage(session="wxid_alice", msg_id=1, sender_wxid="wxid_alice", text="hi"),
            IncomingMessage(session="wxid_bob", msg_id=2, sender_wxid="wxid_bob", text="hi"),
        ]
    )
    out1 = eng1.flush()
    assert out1["deferred"] == 1
    assert out1["sent"] == 1
    assert [r.target for r in tr1.sent] == ["wxid_bob"]
    assert ledger1.get("reply:wxid_alice:1")["state"] == "pending"

    # 2. quiet_hours with quiet_hours_exempt_self=True defers wxid_alice but still delivers filehelper
    now_tm = time.localtime()
    cur_min = now_tm.tm_hour * 60 + now_tm.tm_min
    start_m = (cur_min - 30) % 1440
    end_m = (cur_min + 30) % 1440
    qh = f"{start_m // 60:02d}:{start_m % 60:02d}-{end_m // 60:02d}:{end_m % 60:02d}"

    ledger2 = OutboundLedger(tmp_path / "hol_qh.sqlite")
    pol2 = SendSafetyPolicy(
        allowed_targets=("wxid_alice",),
        quiet_hours=qh,
        quiet_hours_exempt_self=True,
        min_target_interval_seconds=0.0,
        min_global_interval_seconds=0.0,
        reply_jitter_min_seconds=0.0,
        reply_jitter_max_seconds=0.0,
    )
    tr2 = _RecTransport()
    eng2 = ReplyEngine(ledger2, rs, self_wxid="me", transport=tr2, policy=pol2, sleep_fn=lambda _: None)
    eng2.ingest(
        [
            IncomingMessage(session="wxid_alice", msg_id=10, sender_wxid="wxid_alice", text="hi"),
            IncomingMessage(session="filehelper", msg_id=11, sender_wxid="wxid_alice", text="hi"),
        ]
    )
    out2 = eng2.flush()
    assert out2["deferred"] == 1
    assert out2["sent"] == 1
    assert [r.target for r in tr2.sent] == ["filehelper"]
    assert ledger2.get("reply:wxid_alice:10")["state"] == "pending"

    # 3. P2-1: jitter resets once consumed so skipped/deferred middle items do not cause double sleep
    ledger3 = OutboundLedger(tmp_path / "jitter_once.sqlite")
    pol3 = SendSafetyPolicy(
        allowed_targets=("wxid_alice", "wxid_bob"),
        approval_mode="non_allowlist",
        min_target_interval_seconds=0.0,
        min_global_interval_seconds=0.0,
        max_per_minute=10,
        reply_jitter_min_seconds=2.0,
        reply_jitter_max_seconds=2.0,
    )
    sleeps3: list[float] = []
    tr3 = _RecTransport()
    eng3 = ReplyEngine(ledger3, rs, self_wxid="me", transport=tr3, policy=pol3, sleep_fn=sleeps3.append)
    eng3.ingest(
        [
            IncomingMessage(session="wxid_alice", msg_id=20, sender_wxid="wxid_alice", text="hi"),
            IncomingMessage(session="wxid_carol", msg_id=21, sender_wxid="wxid_carol", text="hi"),
            IncomingMessage(session="wxid_bob", msg_id=22, sender_wxid="wxid_bob", text="hi"),
        ]
    )
    out3 = eng3.flush()
    assert out3["sent"] == 2
    assert out3["awaiting_approval"] == 1
    assert sleeps3 == [2.0]


def test_p2_2_p2_3_p2_6_approval_retry_finite_validation_and_self_closing_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P2-2: pre-approved failed row retries cleanly; P2-3: NaN/Inf/negatives rejected; P2-6: self-closing XML & target strip."""
    # P2-3: reject NaN, Inf, -Inf, and negatives
    for bad_val in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            SendSafetyPolicy(min_global_interval_seconds=bad_val)
    with pytest.raises(ValueError):
        SendSafetyPolicy(max_per_minute=-2)
    with pytest.raises(ValueError):
        SendSafetyPolicy(max_per_hour=float("nan"))

    # P2-6: embedded self-closing WeChat XML and whitespace target normalization
    assert is_xml_payload("hello <appmsg type='1'/>") is True
    assert is_xml_payload("prefix <sysmsg/>") is True
    assert is_xml_payload("plain <3 text") is False

    ledger = OutboundLedger(tmp_path / "p2.sqlite")
    pol = SendSafetyPolicy(
        allowed_targets=("wxid_stranger",),
        min_global_interval_seconds=0.0,
        min_target_interval_seconds=0.0,
    )
    with pytest.raises(ValueError, match="target is required"):
        ledger.claim_for_send_guarded(OutboundRequest("k_ws", "   ", "hi"), pol)
    st_ws, _ = ledger.claim_for_send_guarded(
        OutboundRequest("k_strip", "  filehelper  ", "hi"), pol
    )
    assert st_ws == "claimed"
    assert ledger.get("k_strip")["target"] == "filehelper"

    # P2-2: failed approve_and_send preserves metadata["approved"] so retry succeeds
    ledger_ap = OutboundLedger(tmp_path / "p2_ap.sqlite")
    monkeypatch.setenv("WECHAT_SEND_API", "http://127.0.0.1:19999/send_private_msg")
    monkeypatch.setenv("WECHAT_SEND_APPROVAL_MODE", "non_allowlist")
    monkeypatch.setenv("WECHAT_SEND_MIN_GLOBAL_INTERVAL", "0")
    monkeypatch.setenv("WECHAT_SEND_MIN_TARGET_INTERVAL", "0")

    queued = send_mod.send_text("wxid_stranger", "retry me", "k_ap_retry", ledger=ledger_ap)
    assert queued["status"] == "awaiting_approval"

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout: _FakeResponse(b'{"status":"failed","retcode":500}'),
    )
    failed_once = send_mod.approve_and_send("k_ap_retry", ledger=ledger_ap)
    assert failed_once["status"] == "failed"
    meta = json.loads(ledger_ap.get("k_ap_retry")["metadata"])
    assert meta["approved"] is True

    calls: list = []
    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen(calls))
    retried = send_mod.approve_and_send("k_ap_retry", ledger=ledger_ap)
    assert retried["status"] == "ok"
    assert len(calls) == 1

    # P2-2 (re-review): embedded XML following an earlier unclosed <msg> token is still detected
    assert is_xml_payload("saw <msg> earlier then <appmsg><title>x</title></appmsg>") is True
    assert is_xml_payload("saw <msg> earlier then <appmsg/>") is True


def test_doctor_json_send_field_vs_env_timeout_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Invalid config.json send_* fails config_file check even with valid db_dir; invalid WECHAT_SEND_TIMEOUT fails outbound_send."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setattr("wechat_mcp.doctor.discover_accounts", lambda: [])

    db_dir = tmp_path / "wxid_doc" / "db_storage"
    db_dir.mkdir(parents=True)
    bad_send_cfg = tmp_path / "bad_send_cfg.json"
    bad_send_cfg.write_text(
        json.dumps(
            {
                "db_dir": str(db_dir),
                "send_api_url": "http://127.0.0.1:19999/send_private_msg",
                "send_max_per_minute": -5,
            }
        ),
        encoding="utf-8",
    )
    rep_bad_cfg = run_doctor(config_file=str(bad_send_cfg), wechat_app_path=tmp_path / "NoApp.app")
    by_id_bad = {c["id"]: c for c in rep_bad_cfg["checks"]}
    assert rep_bad_cfg["overall"] == "fail"
    assert by_id_bad["config_file"]["status"] == "fail"
    assert "send_max_per_minute" in by_id_bad["config_file"]["summary"]

    # Invalid WECHAT_SEND_TIMEOUT ("nan" / "-1") with valid config fails outbound_send check cleanly
    valid_cfg = tmp_path / "valid_cfg.json"
    valid_cfg.write_text(json.dumps({"db_dir": str(db_dir)}), encoding="utf-8")
    for bad_timeout in ("nan", "-1"):
        monkeypatch.setenv("WECHAT_SEND_TIMEOUT", bad_timeout)
        rep_timeout = run_doctor(config_file=str(valid_cfg), wechat_app_path=tmp_path / "NoApp.app")
        by_id_to = {c["id"]: c for c in rep_timeout["checks"]}
        assert rep_timeout["overall"] == "fail"
        assert by_id_to["outbound_send"]["status"] == "fail"
        assert "WECHAT_SEND_TIMEOUT" in by_id_to["outbound_send"]["summary"]
        assert "config_file" not in by_id_to


def test_send_queue_status_json_without_ledger_includes_staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI `send-queue status --json` includes staged=0 even before any ledger file exists."""
    from click.testing import CliRunner

    from wechat_mcp.cli import main

    missing_ledger = tmp_path / "does_not_exist.sqlite"
    monkeypatch.setenv("WECHAT_SEND_LEDGER", str(missing_ledger))
    monkeypatch.setattr(
        "wechat_mcp.cli._load_cli_config_strict",
        lambda *_a, **_kw: (None, None),
    )
    res = CliRunner().invoke(main, ["send-queue", "status", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["exists"] is False
    assert data["counts"]["staged"] == 0
    assert data["counts"] == OutboundLedger(tmp_path / "fresh.sqlite").counts()
