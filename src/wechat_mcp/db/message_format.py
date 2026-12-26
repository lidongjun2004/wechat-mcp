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

"""Agent-first message formatting, XML summarization, and match snippet extraction."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import xml.etree.ElementTree as ET

from wechat_mcp.db.favorites import _strip_sensitive_url

_MAX_XML_CHARS = 65536
_UNSAFE_XML_DECL_RE = re.compile(r"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_GROUP_PREFIX_STRICT_RE = re.compile(r"^([A-Za-z0-9_@.-]+):\r?\n(.*)$", re.DOTALL)
_WXID_LINE_PREFIX_RE = re.compile(r"^wxid_[A-Za-z0-9_-]+:\r?\n(.*)$", re.DOTALL)
_CUSTOM_LINK_TAG_RE = re.compile(r"<_wc_custom_link_[^>]*>(.*?)</_wc_custom_link_>", re.DOTALL)
_XML_TAG_RE = re.compile(r"<[^>]+>")
_SENSITIVE_ATTR_RE = re.compile(
    r"\b(?:aeskey|cdnmidimgurl|cdnthumburl|cdnbigimgurl|cdnfileurl|authkey|tpauthkey)\b",
    re.IGNORECASE,
)
_WEIXIN_ARTICLE_KEEP_PARAMS = ("__biz", "mid", "idx", "sn")


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool) or val == "":
        return default
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return default


def _optional_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _human_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return ""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return text[:max_chars] + f"... [truncated {omitted} chars]"


def _safe_parse_xml(raw: str) -> Optional[ET.Element]:
    """Safely parse bounded XML content, rejecting XXE/DTD declarations."""
    if not raw or len(raw) > _MAX_XML_CHARS:
        return None
    if _UNSAFE_XML_DECL_RE.search(raw):
        return None
    idx = raw.find("<")
    if idx < 0:
        return None
    snippet = raw[idx:].strip()
    if not snippet.startswith("<"):
        return None
    try:
        return ET.fromstring(snippet)
    except (ET.ParseError, ValueError, RecursionError):
        return None


def strip_group_sender_prefix(content: str, sender_wxid: Optional[str] = None) -> str:
    """Strip leading group chatroom '<wxid>:\\n' prefix when present."""
    if not isinstance(content, str) or not content:
        return "" if content is None else str(content)
    if sender_wxid:
        for sep in (f"{sender_wxid}:\n", f"{sender_wxid}:\r\n"):
            if content.startswith(sep):
                return content[len(sep) :]
    m_wxid = _WXID_LINE_PREFIX_RE.match(content)
    if m_wxid:
        return m_wxid.group(1)
    m = _GROUP_PREFIX_STRICT_RE.match(content)
    if m and m.group(2).lstrip().startswith("<"):
        return m.group(2)
    return content


def _findtext_any(el: ET.Element, *paths: str) -> str:
    for path in paths:
        val = el.findtext(path)
        if val and val.strip():
            return val.strip()
    return ""


def _safe_http_url(raw_url: str) -> str:
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        return ""
    try:
        parts = urlsplit(cleaned)
        host = (parts.hostname or "").lower()
        if not host:
            return ""
        try:
            port = parts.port
        except ValueError:
            return ""
        host_fmt = f"[{host}]" if ":" in host else host
        authority = f"{host_fmt}:{port}" if port is not None else host_fmt
        if host == "mp.weixin.qq.com":
            kept = [
                (k, v)
                for k, v in parse_qsl(parts.query, keep_blank_values=False)
                if k in _WEIXIN_ARTICLE_KEEP_PARAMS
            ]
            return urlunsplit((parts.scheme.lower(), authority, parts.path, urlencode(kept), ""))
        sanitized = urlunsplit((parts.scheme.lower(), authority, parts.path, parts.query, ""))
        return _strip_sensitive_url(sanitized)
    except Exception:
        return ""


def _clean_sysmsg(body: str, root: Optional[ET.Element]) -> str:
    if root is not None:
        repl = _findtext_any(root, ".//replacemsg", "replacemsg")
        if repl:
            cleaned = _CUSTOM_LINK_TAG_RE.sub(r"\1", repl)
            cleaned = _XML_TAG_RE.sub("", cleaned).strip()
            if cleaned and not ("<" in body and _SENSITIVE_ATTR_RE.search(cleaned)):
                return cleaned
    cleaned = _CUSTOM_LINK_TAG_RE.sub(r"\1", body)
    cleaned = _XML_TAG_RE.sub("", cleaned).strip()
    if not cleaned or ("<" in body and _SENSITIVE_ATTR_RE.search(cleaned)):
        return "[系统消息]"
    return cleaned


def _format_mmreader_template(
    appmsg: ET.Element,
    mmreader: ET.Element,
    title: str,
    des: str,
    *,
    max_chars: int,
) -> Optional[Dict[str, Any]]:
    """Parse WeChat Pay / service account mmreader template_header & template_detail cards."""
    td = mmreader.find("template_detail")
    th = mmreader.find("template_header")
    if td is None and th is None:
        return None

    header: Dict[str, Any] = {}
    if th is not None:
        h_title = _findtext_any(th, "title")
        h_display = _findtext_any(th, "display_name")
        h_first = _findtext_any(th, "first_data")
        h_desc = _findtext_any(th, "display_name_desc")
        h_pub = _optional_int(th.findtext("pub_time"))
        if h_title:
            header["title"] = h_title
        if h_display:
            header["display_name"] = h_display
        if h_first:
            header["first_data"] = h_first
        if h_desc:
            header["display_name_desc"] = h_desc
        if h_pub:
            header["pub_time"] = h_pub

    topline_dict: Optional[Dict[str, str]] = None
    lines_list: list[Dict[str, str]] = []
    fields: Dict[str, str] = {}
    actions: list[Dict[str, str]] = []
    text_content = ""

    if td is not None:
        text_content = _findtext_any(td, "text_content")
        topline = td.find("line_content/topline")
        if topline is not None:
            tk = _findtext_any(topline, "key/word", "key")
            tv = _findtext_any(topline, "value/word", "value")
            if tk or tv:
                topline_dict = {"key": tk, "value": tv}
                if tk and tv:
                    fields[tk] = tv

        for line in td.findall("line_content/lines/line"):
            lk = _findtext_any(line, "key/word", "key")
            lv = _findtext_any(line, "value/word", "value")
            if not lk and not lv:
                continue
            lines_list.append({"key": lk, "value": lv})
            if lk and lv and lk not in fields:
                fields[lk] = lv

        for op in td.findall("opitems/opitem"):
            word = _findtext_any(op, "word")
            hint = _findtext_any(op, "hint_word")
            op_url = _safe_http_url(_findtext_any(op, "url"))
            weapp_user = _findtext_any(op, "weapp_username")
            weapp_path = _findtext_any(op, "weapp_path")
            if not (word or hint or op_url or weapp_user):
                continue
            act: Dict[str, str] = {}
            if word:
                act["word"] = word
            if hint:
                act["hint"] = hint
            if op_url:
                act["url"] = op_url
            if weapp_user:
                act["weapp_username"] = weapp_user
            if weapp_path:
                act["weapp_path"] = weapp_path.split("?", 1)[0]
            actions.append(act)

    card_title = header.get("title") or title or _findtext_any(mmreader, "category/item/title") or des
    if not (card_title or header or topline_dict or lines_list or actions or text_content):
        return None

    template_fields: Dict[str, Any] = {}
    if header:
        template_fields["header"] = header
    if topline_dict:
        template_fields["topline"] = topline_dict
    if lines_list:
        template_fields["lines"] = lines_list
    if fields:
        template_fields["fields"] = fields
    if actions:
        template_fields["actions"] = actions
    if text_content and not lines_list and not topline_dict:
        template_fields["text_content"] = text_content

    parts: list[str] = []
    label = f"[模板消息] {card_title}" if card_title else "[模板消息]"
    if header.get("display_name") and header["display_name"] not in label:
        label = f"[模板消息:{header['display_name']}] {card_title}" if card_title else f"[模板消息:{header['display_name']}]"
    parts.append(label)

    if header.get("first_data"):
        parts.append(" ".join(header["first_data"].split()))

    if topline_dict:
        tk, tv = topline_dict.get("key", ""), topline_dict.get("value", "")
        if tk and tv:
            parts.append(f"{tk}: {tv}")
        elif tv or tk:
            parts.append(tv or tk)

    for ln in lines_list:
        lk, lv = ln.get("key", ""), ln.get("value", "")
        if lk and lv:
            parts.append(f"{lk}: {lv}")
        elif lv or lk:
            parts.append(lv or lk)

    if not topline_dict and not lines_list:
        fallback_body = text_content or (des if des and des != card_title else "")
        if fallback_body:
            parts.append(" ".join(fallback_body.split()))

    if actions:
        act_words = [
            f"{a['word']}({a['hint']})" if a.get("word") and a.get("hint") else (a.get("word") or a.get("hint") or "")
            for a in actions
        ]
        act_words = [w for w in act_words if w]
        if act_words:
            parts.append("操作: " + ", ".join(act_words))

    summary_text = " | ".join(parts)
    # Keep full template fields intact unless exceeding a generous ceiling
    effective_max = max(max_chars, 2400) if max_chars > 0 else 0
    out: Dict[str, Any] = {
        "text": _truncate_text(summary_text, effective_max) if effective_max > 0 else summary_text,
        "kind": "template_card",
        "is_compact_summary": True,
        "template_fields": template_fields,
    }
    if card_title:
        out["title"] = card_title
    card_url = _safe_http_url(_findtext_any(appmsg, "url", "lowurl"))
    if card_url:
        out["url"] = card_url
    return out


def _extract_mmreader_articles(mmreader: ET.Element) -> list[Dict[str, Any]]:
    """Extract all articles from mmreader/category/item with sanitized URLs."""
    articles: list[Dict[str, Any]] = []
    for item in mmreader.findall("category/item"):
        art_title = _findtext_any(item, "title", "text_title")
        art_url = _safe_http_url(_findtext_any(item, "url", "shorturl", "longurl"))
        art_digest = _findtext_any(item, "digest", "summary")
        art_author = _findtext_any(item, "author")
        art_pub = _optional_int(item.findtext("pub_time"))
        if not (art_title or art_url):
            continue
        entry: Dict[str, Any] = {}
        if art_title:
            entry["title"] = art_title
        if art_url:
            entry["url"] = art_url
        if art_digest:
            entry["digest"] = art_digest
        if art_author:
            entry["author"] = art_author
        if art_pub:
            entry["pub_time"] = art_pub
        articles.append(entry)
    return articles


_TRANSFER_SUBTYPE_LABELS: Dict[int, str] = {
    1: "待收款",
    2: "转账中",
    3: "已收款",
    4: "已退还",
    5: "待对方收款",
    7: "已过期退还",
    8: "已收款",
}


def _sanitize_weapp_pagepath(raw_path: str) -> str:
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return ""
    return cleaned.split("?", 1)[0]


def _summarize_forwarded_items(items: list[Dict[str, Any]], *, max_preview: int = 5) -> str:
    snippets: list[str] = []
    for it in items[:max_preview]:
        sender = str(it.get("sender") or "").strip()
        body = str(it.get("text") or it.get("title") or "").strip()
        if not body:
            tname = str(it.get("type_name") or "").strip()
            body = f"[{tname}]" if tname else ""
        body = " ".join(body.split())
        if len(body) > 60:
            body = body[:60] + "…"
        if sender and body:
            snippets.append(f"{sender}: {body}")
        elif body:
            snippets.append(body)
    if not snippets:
        return ""
    more = f" 等共{len(items)}条" if len(items) > max_preview else f" (共{len(items)}条)"
    return " / ".join(snippets) + more


def _extract_announcement_text(appmsg: ET.Element) -> str:
    plain = _findtext_any(appmsg, "textannouncement")
    if plain:
        return plain
    raw_ann = _findtext_any(appmsg, "announcement")
    if not raw_ann:
        return ""
    if "<" in raw_ann:
        ann_root = _safe_parse_xml(raw_ann)
        if ann_root is not None:
            texts = [t.strip() for t in ann_root.itertext() if t and t.strip()]
            joined = " ".join(texts).strip()
            if joined and not _SENSITIVE_ATTR_RE.search(joined):
                return joined
        cleaned = _XML_TAG_RE.sub(" ", raw_ann)
        cleaned = " ".join(cleaned.split()).strip()
        if cleaned and not _SENSITIVE_ATTR_RE.search(cleaned):
            return cleaned
        return ""
    return raw_ann


def _clean_pat_template(template: str, suffix: str) -> str:
    cleaned = (template or "").strip()
    if cleaned:
        # Remove raw ${wxid_...} placeholders without leaking internal wxids
        cleaned = re.sub(r"\$\{[^}]+\}", "", cleaned)
        cleaned = " ".join(cleaned.split()).strip()
    if cleaned:
        return cleaned
    if suffix:
        return f"拍了拍 {suffix}"
    return ""


def _format_appmsg(
    body: str,
    root: Optional[ET.Element],
    sub_type: int,
    *,
    max_chars: int,
    depth: int,
) -> Dict[str, Any]:
    if root is None:
        if len(body) > _MAX_XML_CHARS or _UNSAFE_XML_DECL_RE.search(body):
            return {"text": "[应用消息]", "kind": "appmsg", "is_compact_summary": True}
        title_m = re.search(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", body, re.DOTALL)
        des_m = re.search(r"<des>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</des>", body, re.DOTALL)
        fallback_title = (title_m.group(1).strip() if title_m else "") or (
            des_m.group(1).strip() if des_m else ""
        )
        if not fallback_title or "<" in fallback_title or _SENSITIVE_ATTR_RE.search(fallback_title):
            text = "[应用消息]"
        else:
            text = f"[应用消息] {_truncate_text(fallback_title, max_chars)}"
        return {"text": text, "kind": "appmsg", "is_compact_summary": True}

    appmsg = root.find("appmsg") if root.tag != "appmsg" else root
    if appmsg is None:
        appmsg = root.find(".//appmsg")
    if appmsg is None:
        title = _findtext_any(root, ".//title", ".//des")
        text = f"[应用消息] {_truncate_text(title, max_chars)}" if title else "[应用消息]"
        return {"text": text, "kind": "appmsg", "is_compact_summary": True}

    app_type = _safe_int(appmsg.findtext("type"), sub_type or 0)
    title = _findtext_any(appmsg, "title")
    des = _findtext_any(appmsg, "des")
    refermsg = appmsg.find("refermsg")

    # 0. Service account / WeChat Pay mmreader template cards & multi-article pushes
    mmreader = appmsg.find("mmreader")
    if mmreader is not None:
        tpl = _format_mmreader_template(appmsg, mmreader, title, des, max_chars=max_chars)
        if tpl is not None:
            return tpl
        articles = _extract_mmreader_articles(mmreader)
        if len(articles) >= 2:
            entries_text = []
            for idx, art in enumerate(articles, start=1):
                t = art.get("title") or art.get("url") or "文章"
                u = art.get("url")
                entries_text.append(f"{idx}. {t} ({u})" if u else f"{idx}. {t}")
            full_text = f"[图文 x{len(articles)}] " + " | ".join(entries_text)
            effective_max = max(max_chars, 2400) if max_chars > 0 else 0
            out: Dict[str, Any] = {
                "text": _truncate_text(full_text, effective_max) if effective_max > 0 else full_text,
                "kind": "article_list",
                "is_compact_summary": True,
                "articles": articles,
            }
            first_title = articles[0].get("title") or title
            first_url = articles[0].get("url")
            if first_title:
                out["title"] = first_title
            if first_url:
                out["url"] = first_url
            return out
        if len(articles) == 1 and app_type in (4, 5):
            art = articles[0]
            art_title = art.get("title") or title or des or art.get("url") or "链接"
            art_url = art.get("url") or _safe_http_url(_findtext_any(appmsg, "url", "lowurl"))
            art_des = art.get("digest") or des
            parts = [f"[链接] {art_title}"]
            if art_des and art_des != art_title:
                parts.append(f" — {_truncate_text(' '.join(art_des.split()), 120)}")
            if art_url:
                parts.append(f" ({art_url})")
            out = {
                "text": _truncate_text("".join(parts), max_chars),
                "kind": "link",
                "is_compact_summary": True,
                "articles": articles,
            }
            if art_title:
                out["title"] = art_title
            if art_url:
                out["url"] = art_url
            return out

    # 1. Quoted reply (never expose raw fromusr wxid when displayname is absent)
    if app_type == 57 or refermsg is not None:
        q_fromusr = _findtext_any(refermsg, "fromusr") if refermsg is not None else ""
        q_sender = _findtext_any(refermsg, "displayname") if refermsg is not None else ""
        q_raw = _findtext_any(refermsg, "content") if refermsg is not None else ""
        q_type = _optional_int(refermsg.findtext("type")) if refermsg is not None else None
        q_svrid = _optional_int(refermsg.findtext("svrid")) if refermsg is not None else None
        q_snippet = ""
        if q_raw:
            if depth < 2:
                q_fmt = format_message_for_agent(
                    q_raw,
                    q_type or 1,
                    max_chars=160,
                    _depth=depth + 1,
                )
                q_snippet = " ".join(q_fmt["text"].split())
            else:
                q_snippet = " ".join(_XML_TAG_RE.sub("", q_raw).split())
            q_snippet = _truncate_text(q_snippet, 160)

        head = f"[回复 {q_sender}: {q_snippet}]" if q_sender and q_snippet else (
            f"[回复 {q_sender}]" if q_sender else (f"[回复: {q_snippet}]" if q_snippet else "[回复]")
        )
        body_title = _truncate_text(title, max_chars) if title else ""
        text = f"{head} {body_title}".strip()
        quoted_meta: Dict[str, Any] = {
            "sender": q_sender,
            "content": q_snippet,
            "server_id": q_svrid,
            "type": q_type,
        }
        if q_fromusr:
            quoted_meta["sender_wxid"] = q_fromusr
        return {
            "text": _truncate_text(text, max_chars),
            "kind": "quote_reply",
            "is_compact_summary": True,
            "quoted": quoted_meta,
        }

    # 2. File attachment
    if app_type == 6:
        file_name = title or _findtext_any(appmsg, "appattach/title") or "未命名文件"
        file_size = _safe_int(appmsg.findtext("appattach/totallen"), 0)
        size_str = _human_size(file_size)
        text = f"[文件] {file_name} ({size_str})" if size_str else f"[文件] {file_name}"
        out: Dict[str, Any] = {
            "text": _truncate_text(text, max_chars),
            "kind": "file",
            "is_compact_summary": True,
            "file_name": file_name,
        }
        if file_size > 0:
            out["file_size"] = file_size
        return out

    if app_type == 3:
        label = " — ".join(part for part in (title, des) if part)
        return {
            "text": _truncate_text(f"[音乐] {label}".strip(), max_chars),
            "kind": "music",
            "is_compact_summary": True,
        }

    if app_type in (51, 63) or appmsg.find("finderFeed") is not None or appmsg.find("finderLive") is not None:
        live = app_type == 63 or appmsg.find("finderLive") is not None
        node = "finderLive" if live else "finderFeed"
        label = title or _findtext_any(appmsg, f"{node}/desc", f"{node}/nickname") or des
        prefix = "[视频号直播]" if live else "[视频号]"
        return {
            "text": _truncate_text(f"{prefix} {label}".strip(), max_chars),
            "kind": "channels_live" if live else "channels_video",
            "is_compact_summary": True,
        }

    # 3. Link / Article
    if app_type in (4, 5):
        safe_url = _safe_http_url(_findtext_any(appmsg, "url", "lowurl"))
        label = title or des or safe_url or "链接"
        parts = [f"[链接] {label}"]
        if des and des != label:
            parts.append(f" — {_truncate_text(' '.join(des.split()), 120)}")
        if safe_url:
            parts.append(f" ({safe_url})")
        out = {
            "text": _truncate_text("".join(parts), max_chars),
            "kind": "link",
            "is_compact_summary": True,
        }
        if title:
            out["title"] = title
        if safe_url:
            out["url"] = safe_url
        return out

    # 4. Mini-program
    if app_type in (33, 36):
        weapp = appmsg.find("weappinfo")
        app_name = _findtext_any(appmsg, "weappinfo/sourcedisplayname", "sourcedisplayname", "appname")
        weapp_appid = _findtext_any(weapp, "appid") if weapp is not None else ""
        weapp_pagepath = _sanitize_weapp_pagepath(_findtext_any(weapp, "pagepath") if weapp is not None else "")
        weapp_username = _findtext_any(weapp, "username") if weapp is not None else ""
        label = title or des or "小程序"
        prefix = f"[小程序:{app_name}]" if app_name else "[小程序]"
        out = {
            "text": _truncate_text(f"{prefix} {label}", max_chars),
            "kind": "mini_program",
            "is_compact_summary": True,
        }
        if title:
            out["title"] = title
        if app_name:
            out["app_name"] = app_name
        mp_meta: Dict[str, str] = {}
        if app_name:
            mp_meta["app_name"] = app_name
        if weapp_appid:
            mp_meta["appid"] = weapp_appid
        if weapp_pagepath:
            mp_meta["pagepath"] = weapp_pagepath
        if weapp_username:
            mp_meta["username"] = weapp_username
        if mp_meta:
            out["mini_program"] = mp_meta
        return out

    # 5. Merged forward chat history
    if app_type == 19:
        label = title or "聊天记录"
        recorditem_el = appmsg.find("recorditem")
        forwarded_items: list[Dict[str, Any]] = []
        if recorditem_el is not None:
            from wechat_mcp.db.emoticons import _extract_recorditem

            forwarded_items, _ = _extract_recorditem(recorditem_el)
        if forwarded_items:
            preview = _summarize_forwarded_items(forwarded_items)
            text = f"[聊天记录] {label} — {preview}" if preview else f"[聊天记录] {label} (共{len(forwarded_items)}条)"
        else:
            summary = f" ({_truncate_text(' '.join(des.split()), 140)})" if des and des != label else ""
            text = f"[聊天记录] {label}{summary}"
        out = {
            "text": _truncate_text(text, max_chars),
            "kind": "merged_forward",
            "is_compact_summary": True,
        }
        if title:
            out["title"] = title
        if forwarded_items:
            out["forwarded_items"] = forwarded_items
            out["item_count"] = len(forwarded_items)
        return out

    # 6a. Transfer (sub_type == 2000)
    if app_type == 2000:
        wcpay = appmsg.find("wcpayinfo")
        amount = _findtext_any(wcpay, "feedesc") if wcpay is not None else ""
        memo = _findtext_any(wcpay, "pay_memo") if wcpay is not None else ""
        pay_sub_type = _optional_int(wcpay.findtext("paysubtype")) if wcpay is not None else None
        status_label = _TRANSFER_SUBTYPE_LABELS.get(pay_sub_type, "") if pay_sub_type is not None else ""
        transfer_id = _findtext_any(wcpay, "transferid") if wcpay is not None else ""
        tx_id = _findtext_any(wcpay, "transcationid") if wcpay is not None else ""

        parts = ["[转账]"]
        if amount:
            parts.append(amount)
        if status_label:
            parts.append(f"({status_label})")
        if memo:
            parts.append(f"— {memo}" if (amount or status_label) else memo)
        elif not amount and (title or des):
            parts.append(title or des)

        transfer_meta: Dict[str, Any] = {}
        if amount:
            transfer_meta["amount"] = amount
        if status_label:
            transfer_meta["status"] = status_label
        if pay_sub_type is not None:
            transfer_meta["pay_sub_type"] = pay_sub_type
        if memo:
            transfer_meta["memo"] = memo
        if transfer_id:
            transfer_meta["transfer_id"] = transfer_id
        if tx_id:
            transfer_meta["transaction_id"] = tx_id

        out = {
            "text": _truncate_text(" ".join(parts), max_chars),
            "kind": "transfer",
            "is_compact_summary": True,
        }
        if amount or memo or title:
            out["title"] = memo or amount or title
        if transfer_meta:
            out["transfer"] = transfer_meta
        return out

    # 6b. Red packet (sub_type == 2001)
    if app_type == 2001:
        wcpay = appmsg.find("wcpayinfo")
        sender_title = _findtext_any(wcpay, "sendertitle") if wcpay is not None else ""
        receiver_title = _findtext_any(wcpay, "receivertitle") if wcpay is not None else ""
        sender_des = _findtext_any(wcpay, "senderdes") if wcpay is not None else ""
        receiver_des = _findtext_any(wcpay, "receiverdes") if wcpay is not None else ""
        scene_text = _findtext_any(wcpay, "scenetext") if wcpay is not None else ""
        pay_msg_id = _findtext_any(wcpay, "paymsgid") if wcpay is not None else ""
        greeting = receiver_title or sender_title or title or des
        desc = receiver_des or sender_des or scene_text

        label = f"[红包] {greeting}" if greeting else "[红包]"
        if desc and desc != greeting:
            label = f"{label} ({desc})"

        rp_meta: Dict[str, Any] = {}
        if greeting:
            rp_meta["title"] = greeting
        if sender_title:
            rp_meta["sender_title"] = sender_title
        if receiver_title:
            rp_meta["receiver_title"] = receiver_title
        if desc:
            rp_meta["description"] = desc
        if scene_text:
            rp_meta["scene_text"] = scene_text
        if pay_msg_id:
            rp_meta["pay_msg_id"] = pay_msg_id

        out = {
            "text": _truncate_text(label, max_chars),
            "kind": "red_packet",
            "is_compact_summary": True,
        }
        if greeting:
            out["title"] = greeting
        if rp_meta:
            out["red_packet"] = rp_meta
        return out

    # 6c. Group announcement (sub_type == 87)
    if app_type == 87 or appmsg.find("textannouncement") is not None:
        ann_text = _extract_announcement_text(appmsg) or title or des
        ann_id = _findtext_any(appmsg, "announcement_id")
        out = {
            "text": _truncate_text(f"[群公告] {ann_text}".strip() if ann_text else "[群公告]", max_chars),
            "kind": "group_announcement",
            "is_compact_summary": True,
        }
        if ann_text:
            out["title"] = _truncate_text(ann_text, 120)
        ann_meta: Dict[str, str] = {}
        if ann_text:
            ann_meta["text"] = ann_text
        if ann_id:
            ann_meta["announcement_id"] = ann_id
        if ann_meta:
            out["announcement"] = ann_meta
        return out

    # 6d. Pat / nudge (sub_type == 62)
    if app_type == 62 or appmsg.find("patinfo") is not None:
        patinfo = appmsg.find("patinfo")
        from_user = _findtext_any(patinfo, "fromusername") if patinfo is not None else ""
        patted_user = _findtext_any(patinfo, "pattedusername") if patinfo is not None else ""
        chat_user = _findtext_any(patinfo, "chatusername") if patinfo is not None else ""
        pat_suffix = _findtext_any(patinfo, "patsuffix") if patinfo is not None else ""
        raw_tpl = _findtext_any(patinfo, "template") if patinfo is not None else ""
        readable = _clean_pat_template(raw_tpl, pat_suffix) or title or des
        out = {
            "text": _truncate_text(f"[拍一拍] {readable}".strip() if readable else "[拍一拍]", max_chars),
            "kind": "pat",
            "is_compact_summary": True,
        }
        pat_meta: Dict[str, str] = {}
        if from_user:
            pat_meta["from_user"] = from_user
        if patted_user:
            pat_meta["patted_user"] = patted_user
        if chat_user:
            pat_meta["chat_user"] = chat_user
        if pat_suffix:
            pat_meta["suffix"] = pat_suffix
        if readable:
            pat_meta["summary"] = readable
        if pat_meta:
            out["pat"] = pat_meta
        return out

    # 7. Fallback appmsg (Finder/Channels/Pat/Custom)
    label = title or des
    text = f"[应用消息] {label}" if label else "[应用消息]"
    out = {
        "text": _truncate_text(text, max_chars),
        "kind": "appmsg",
        "is_compact_summary": True,
    }
    if title:
        out["title"] = title
    return out


def format_message_for_agent(
    content: Any,
    msg_type: int,
    sub_type: int = 0,
    *,
    sender_wxid: Optional[str] = None,
    max_chars: int = 1200,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Convert raw WeChat message content into a compact, token-efficient agent representation."""
    raw = "" if content is None else (content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content))
    body = strip_group_sender_prefix(raw, sender_wxid=sender_wxid)
    base_type = msg_type & 0xFFFFFFFF if msg_type > 0xFFFFFFFF else msg_type

    if base_type == 1:
        cleaned = _truncate_text(body.strip(), max_chars) if body.strip() else ""
        return {"text": cleaned, "kind": "text", "is_compact_summary": False}

    root = _safe_parse_xml(body)

    if base_type == 49:
        return _format_appmsg(body, root, sub_type, max_chars=max_chars, depth=_depth)

    if base_type == 3:
        dims = ""
        if root is not None:
            img = root.find("img") if root.tag != "img" else root
            if img is not None:
                w = _safe_int(img.attrib.get("hdwidth") or img.attrib.get("width") or img.attrib.get("cdnthumbwidth"), 0)
                h = _safe_int(img.attrib.get("hdheight") or img.attrib.get("height") or img.attrib.get("cdnthumbheight"), 0)
                if w > 0 and h > 0:
                    dims = f" {w}x{h}"
        return {"text": f"[图片{dims}]", "kind": "image", "is_compact_summary": True}

    if base_type == 34:
        ms = 0
        if root is not None:
            voice = root.find("voicemsg") if root.tag != "voicemsg" else root
            if voice is not None:
                ms = _safe_int(voice.attrib.get("voicelength"), 0)
        if ms > 0:
            sec = max(1, round(ms / 1000))
            return {
                "text": f"[语音 {sec}s]",
                "kind": "voice",
                "is_compact_summary": True,
                "duration_sec": round(ms / 1000.0, 1),
            }
        return {"text": "[语音]", "kind": "voice", "is_compact_summary": True}

    if base_type == 43:
        sec = 0
        if root is not None:
            vid = root.find("videomsg") if root.tag != "videomsg" else root
            if vid is not None:
                sec = _safe_int(vid.attrib.get("playlength"), 0)
        if sec > 0:
            return {
                "text": f"[视频 {sec}s]",
                "kind": "video",
                "is_compact_summary": True,
                "duration_sec": sec,
            }
        return {"text": "[视频]", "kind": "video", "is_compact_summary": True}

    if base_type == 47:
        return {"text": "[表情]", "kind": "sticker", "is_compact_summary": True}

    if base_type == 48:
        poiname = ""
        label = ""
        lat = ""
        lng = ""
        if root is not None:
            loc = root.find("location") if root.tag != "location" else root
            if loc is not None:
                poiname = (loc.attrib.get("poiname") or "").strip()
                label = (loc.attrib.get("label") or "").strip()
                lat = (loc.attrib.get("x") or "").strip()
                lng = (loc.attrib.get("y") or "").strip()
        if poiname and label and poiname != label:
            summary = f"[位置] {poiname} ({label})"
        elif poiname or label:
            summary = f"[位置] {poiname or label}"
        else:
            summary = "[位置]"
        out: Dict[str, Any] = {
            "text": _truncate_text(summary, max_chars),
            "kind": "location",
            "is_compact_summary": True,
        }
        loc_meta: Dict[str, str] = {}
        if poiname:
            loc_meta["name"] = poiname
        if label:
            loc_meta["label"] = label
        if lat:
            loc_meta["lat"] = lat
        if lng:
            loc_meta["lng"] = lng
        if loc_meta:
            out["location"] = loc_meta
        return out

    if base_type == 42:
        nickname = ""
        if root is not None:
            card = root if root.tag == "msg" else root.find("msg")
            if card is not None:
                nickname = (card.attrib.get("nickname") or card.attrib.get("alias") or "").strip()
        text = f"[名片] {nickname}" if nickname else "[名片]"
        return {"text": _truncate_text(text, max_chars), "kind": "contact_card", "is_compact_summary": True}

    if base_type == 50:
        return {"text": "[语音/视频通话]", "kind": "voip_call", "is_compact_summary": True}

    if base_type in (10000, 10002):
        cleaned = _clean_sysmsg(body, root)
        return {
            "text": _truncate_text(cleaned, max_chars),
            "kind": "revoke" if base_type == 10002 else "system",
            "is_compact_summary": "<" in body,
        }

    # Unknown or fallback message types (never expose raw XML or embedded secrets)
    if root is not None:
        title = _findtext_any(root, ".//title", ".//des", ".//replacemsg")
        if title and not _SENSITIVE_ATTR_RE.search(title):
            return {
                "text": _truncate_text(title, max_chars),
                "kind": f"type_{base_type}",
                "is_compact_summary": True,
            }
        return {
            "text": f"[类型{base_type}消息]",
            "kind": f"type_{base_type}",
            "is_compact_summary": True,
        }
    if "<" in body and (
        _SENSITIVE_ATTR_RE.search(body)
        or body.lstrip().startswith(("<msg", "<?xml", "<sysmsg", "<voip"))
    ):
        return {
            "text": f"[类型{base_type}消息]",
            "kind": f"type_{base_type}",
            "is_compact_summary": True,
        }
    return {
        "text": _truncate_text(body.strip(), max_chars),
        "kind": f"type_{base_type}",
        "is_compact_summary": False,
    }


def extract_match_snippet(text: str, query: str, *, radius: int = 90) -> str:
    """Return a bounded excerpt centered around the first case-insensitive match."""
    collapsed = " ".join((text or "").split())
    if not collapsed:
        return ""
    radius = max(10, int(radius))
    q = (query or "").strip()
    if not q:
        return collapsed[: 2 * radius] + ("…" if len(collapsed) > 2 * radius else "")
    idx = collapsed.lower().find(q.lower())
    if idx < 0:
        return collapsed[: 2 * radius] + ("…" if len(collapsed) > 2 * radius else "")
    start = max(0, idx - radius)
    end = min(len(collapsed), idx + len(q) + radius)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(collapsed) else ""
    return f"{prefix}{collapsed[start:end]}{suffix}"
