"""Self-contained single-file HTML exporter for Markdown notes with base64 images."""

from __future__ import annotations

import base64
import html
import mimetypes
import re
from pathlib import Path

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((frames/[^)\s]+)\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MATH_SPAN_RE = re.compile(r"\$\$[^$\n]+\$\$|\$[^$\n]+\$")
_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^(?:[-*_]\s*){3,}$")
_UL_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _mime_for_image(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/jpeg"


def _split_table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_table_alignments(sep_line: str, count: int) -> list[str]:
    cells = _split_table_cells(sep_line)
    aligns: list[str] = []
    for idx in range(count):
        token = cells[idx] if idx < len(cells) else "---"
        left = token.startswith(":")
        right = token.endswith(":")
        if left and right:
            aligns.append("center")
        elif right:
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


class _HtmlNotesRenderer:
    """Convert subset/GFM Markdown into sanitized HTML with base64-embedded frame images."""

    def __init__(self, frames_dir: Path | None = None) -> None:
        self.frames_dir = frames_dir.resolve() if frames_dir is not None else None
        self.embedded_frames: list[str] = []
        self._embedded_seen: set[str] = set()
        self._b64_cache: dict[str, str] = {}

    def _encode_frame(self, rel_path: str) -> str | None:
        if self.frames_dir is None:
            return None
        fname = Path(rel_path).name
        if not fname:
            return None
        if fname in self._b64_cache:
            return self._b64_cache[fname]
        candidate = (self.frames_dir / fname).resolve()
        try:
            candidate.relative_to(self.frames_dir)
        except ValueError:
            return None
        if not candidate.is_file():
            return None
        raw = candidate.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        data_uri = f"data:{_mime_for_image(candidate)};base64,{b64}"
        self._b64_cache[fname] = data_uri
        if fname not in self._embedded_seen:
            self._embedded_seen.add(fname)
            self.embedded_frames.append(fname)
        return data_uri

    def format_inline(self, text: str) -> str:
        """Render inline Markdown cleanly while preventing raw HTML injection."""
        placeholders: list[str] = []

        def _hold(snippet: str) -> str:
            token = f"\x00PH{len(placeholders)}\x00"
            placeholders.append(snippet)
            return token

        def _img_repl(match: re.Match[str]) -> str:
            alt = html.escape(match.group(1).strip() or "Visual Cue", quote=True)
            rel_path = match.group(2).strip()
            data_uri = self._encode_frame(rel_path)
            if data_uri is None:
                fname = html.escape(Path(rel_path).name)
                return _hold(
                    f'<span class="visual-cue-missing">[Missing visual cue: {fname}]</span>'
                )
            return _hold(
                '<figure class="visual-cue">'
                f'<img src="{data_uri}" alt="{alt}" loading="lazy" />'
                f"<figcaption>{alt}</figcaption>"
                "</figure>"
            )

        def _code_repl(match: re.Match[str]) -> str:
            return _hold(f"<code>{html.escape(match.group(1))}</code>")

        def _math_repl(match: re.Match[str]) -> str:
            return _hold(f'<span class="math-inline">{html.escape(match.group(0))}</span>')

        def _link_repl(match: re.Match[str]) -> str:
            label = html.escape(match.group(1))
            href = html.escape(match.group(2), quote=True)
            return _hold(
                f'<a href="{href}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )

        # Protect code spans, math expressions, images, and links before escaping text
        working = _INLINE_CODE_RE.sub(_code_repl, text)
        working = _IMAGE_RE.sub(_img_repl, working)
        working = _LINK_RE.sub(_link_repl, working)
        working = _MATH_SPAN_RE.sub(_math_repl, working)

        escaped = html.escape(working, quote=False)
        escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
        escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)

        for idx, snippet in enumerate(placeholders):
            escaped = escaped.replace(f"\x00PH{idx}\x00", snippet)
        return escaped

    def render_body(self, markdown: str) -> str:
        lines = markdown.replace("\r\n", "\n").split("\n")
        out: list[str] = []
        n = len(lines)
        i = 0

        # Stack items: (list_indent_spaces, content_indent_spaces, tag)
        list_stack: list[tuple[int, int, str]] = []

        def _close_lists(target_len: int = 0) -> None:
            while len(list_stack) > target_len:
                _indent, _cindent, tag = list_stack.pop()
                out.append(f"</li></{tag}>")

        def _peek_next_nonblank(start_idx: int) -> str | None:
            j = start_idx
            while j < n:
                if lines[j].strip():
                    return lines[j]
                j += 1
            return None

        while i < n:
            raw = lines[i]
            trimmed = raw.strip()

            # Fenced code block
            if trimmed.startswith("```"):
                _close_lists()
                lang = re.sub(r"[^a-zA-Z0-9_+-]", "", trimmed[3:].strip())
                cls = f' class="language-{lang}"' if lang else ""
                code_lines: list[str] = []
                i += 1
                while i < n and not lines[i].strip().startswith("```"):
                    code_lines.append(html.escape(lines[i]))
                    i += 1
                out.append(f"<pre><code{cls}>{chr(10).join(code_lines)}</code></pre>")
                i += 1
                continue

            # Blank line
            if not trimmed:
                if list_stack:
                    nxt = _peek_next_nonblank(i + 1)
                    if nxt is not None:
                        nxt_ul = _UL_RE.match(nxt)
                        nxt_ol = _OL_RE.match(nxt)
                        nxt_lead = len(nxt) - len(nxt.lstrip(" \t"))
                        if nxt_ul or nxt_ol or (nxt_lead >= list_stack[-1][1] and not _HEADING_RE.match(nxt.strip())):
                            i += 1
                            continue
                    _close_lists()
                i += 1
                continue

            # Heading
            h_match = _HEADING_RE.match(trimmed)
            if h_match:
                _close_lists()
                lvl = len(h_match.group(1))
                out.append(f"<h{lvl}>{self.format_inline(h_match.group(2).strip())}</h{lvl}>")
                i += 1
                continue

            # Horizontal rule
            if _HR_RE.match(trimmed) and not _UL_RE.match(raw):
                _close_lists()
                out.append("<hr />")
                i += 1
                continue

            # Blockquote
            if trimmed.startswith(">"):
                _close_lists()
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    quote_lines.append(lines[i].strip()[1:].lstrip())
                    i += 1
                inner = "<br />".join(self.format_inline(ql) for ql in quote_lines if ql)
                out.append(f"<blockquote>{inner}</blockquote>")
                continue

            # Markdown table (header + separator row)
            if "|" in trimmed and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
                _close_lists()
                headers = _split_table_cells(raw)
                aligns = _parse_table_alignments(lines[i + 1], len(headers))
                out.append('<div class="table-wrap"><table><thead><tr>')
                for idx, cell in enumerate(headers):
                    out.append(
                        f'<th style="text-align:{aligns[idx]}">{self.format_inline(cell)}</th>'
                    )
                out.append("</tr></thead><tbody>")
                i += 2
                while i < n:
                    row_line = lines[i].strip()
                    if not row_line or "|" not in row_line or _HEADING_RE.match(row_line):
                        break
                    cells = _split_table_cells(row_line)
                    out.append("<tr>")
                    for idx in range(len(headers)):
                        val = cells[idx] if idx < len(cells) else ""
                        out.append(
                            f'<td style="text-align:{aligns[idx]}">{self.format_inline(val)}</td>'
                        )
                    out.append("</tr>")
                    i += 1
                out.append("</tbody></table></div>")
                continue

            # Unordered or ordered list item
            ul_match = _UL_RE.match(raw)
            ol_match = _OL_RE.match(raw)
            if ul_match or ol_match:
                if ul_match:
                    lead, marker, content = ul_match.group(1), ul_match.group(2), ul_match.group(3)
                    tag = "ul"
                    content_indent = len(lead) + len(marker) + 1
                else:
                    assert ol_match is not None
                    lead, num_str, content = ol_match.group(1), ol_match.group(2), ol_match.group(3)
                    tag = "ol"
                    content_indent = len(lead) + len(num_str) + 2
                indent = len(lead.replace("\t", "  "))

                while list_stack and list_stack[-1][0] > indent:
                    _, _, prev_tag = list_stack.pop()
                    out.append(f"</li></{prev_tag}>")

                if list_stack and list_stack[-1][0] == indent:
                    if list_stack[-1][2] == tag:
                        out.append("</li>")
                    else:
                        _, _, prev_tag = list_stack.pop()
                        out.append(f"</li></{prev_tag}>")
                        list_stack.append((indent, content_indent, tag))
                        out.append(f"<{tag}>")
                else:
                    list_stack.append((indent, content_indent, tag))
                    out.append(f"<{tag}>")

                out.append(f"<li>{self.format_inline(content)}")
                i += 1
                continue

            # Indented continuation line inside an open list item (e.g. ![Visual Cue](...))
            lead_spaces = len(raw) - len(raw.lstrip(" "))
            if list_stack and lead_spaces >= max(2, min(list_stack[-1][1], list_stack[-1][0] + 2)):
                rendered = self.format_inline(trimmed)
                if rendered.startswith("<figure "):
                    out.append(f'<div class="list-figure">{rendered}</div>')
                else:
                    out.append(f'<div class="list-cont">{rendered}</div>')
                i += 1
                continue

            # Standalone figure or paragraph
            _close_lists()
            if _IMAGE_RE.fullmatch(trimmed):
                out.append(self.format_inline(trimmed))
                i += 1
                continue

            para_lines = [trimmed]
            i += 1
            while i < n:
                nxt_raw = lines[i]
                nxt = nxt_raw.strip()
                if (
                    not nxt
                    or nxt.startswith("```")
                    or _HEADING_RE.match(nxt)
                    or _HR_RE.match(nxt)
                    or nxt.startswith(">")
                    or _UL_RE.match(nxt_raw)
                    or _OL_RE.match(nxt_raw)
                    or _IMAGE_RE.fullmatch(nxt)
                    or ("|" in nxt and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
                ):
                    break
                para_lines.append(nxt)
                i += 1
            out.append(f"<p>{self.format_inline(' '.join(para_lines))}</p>")

        _close_lists()
        return "\n".join(out)


def render_notes_html_document(
    markdown: str,
    *,
    title: str,
    session_id: str,
    created_at: str = "",
    preset: str = "",
    model_id: str = "",
    custom_instruction: str = "",
    frames_dir: Path | None = None,
) -> str:
    """Render meeting notes Markdown into a standalone single-file HTML document."""
    renderer = _HtmlNotesRenderer(frames_dir=frames_dir)
    body_html = renderer.render_body(markdown or "")

    safe_title = html.escape(title.strip() or f"Notes — {session_id}")
    meta_badges: list[str] = []
    if created_at:
        meta_badges.append(f'<span class="badge">Created: {html.escape(created_at)}</span>')
    if preset:
        meta_badges.append(f'<span class="badge">Preset: {html.escape(preset)}</span>')
    if model_id:
        meta_badges.append(f'<span class="badge">Model: {html.escape(model_id)}</span>')
    if renderer.embedded_frames:
        count = len(renderer.embedded_frames)
        meta_badges.append(
            f'<span class="badge badge-accent">{count} Embedded Visual Cue{"s" if count != 1 else ""}</span>'
        )
    instruction_html = (
        f'<p class="doc-instruction"><strong>Instruction:</strong> {html.escape(custom_instruction.strip())}</p>'
        if custom_instruction.strip()
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --paper: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0284c7;
      --accent-soft: #e0f2fe;
      --code-bg: #f1f5f9;
      --quote-bg: #f8fafc;
      --shadow: 0 4px 24px rgba(15, 23, 42, 0.06);
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120;
        --paper: #111827;
        --text: #e2e8f0;
        --muted: #94a3b8;
        --border: #1e293b;
        --accent: #38bdf8;
        --accent-soft: rgba(56, 189, 248, 0.14);
        --code-bg: #1e293b;
        --quote-bg: #0f172a;
        --shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 16px 56px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 15.5px;
      line-height: 1.65;
    }}
    .page {{
      max-width: 880px;
      margin: 0 auto;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 36px 42px;
      box-shadow: var(--shadow);
    }}
    .doc-header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 26px;
    }}
    .doc-header h1 {{
      margin: 0 0 10px;
      font-size: 1.65rem;
      line-height: 1.25;
      letter-spacing: -0.015em;
    }}
    .badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .badge {{
      display: inline-block;
      font-size: 12px;
      padding: 3px 9px;
      border-radius: 999px;
      background: var(--code-bg);
      color: var(--muted);
      border: 1px solid var(--border);
    }}
    .badge-accent {{
      background: var(--accent-soft);
      color: var(--accent);
      border-color: transparent;
      font-weight: 600;
    }}
    .doc-instruction {{
      margin: 12px 0 0;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    article h1, article h2, article h3, article h4, article h5, article h6 {{
      margin: 1.55em 0 0.55em;
      line-height: 1.3;
      color: var(--text);
    }}
    article h1 {{ font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    article h2 {{ font-size: 1.24rem; }}
    article h3 {{ font-size: 1.08rem; }}
    article p {{ margin: 0 0 0.9em; }}
    article ul, article ol {{ margin: 0.45em 0 1em; padding-left: 1.55em; }}
    article li {{ margin: 0.32em 0; }}
    article li > ul, article li > ol {{ margin: 0.3em 0 0.4em; }}
    .list-cont {{ margin-top: 0.3em; }}
    .list-figure {{ margin: 0.65em 0; }}
    hr {{
      border: 0;
      border-top: 1px solid var(--border);
      margin: 22px 0;
    }}
    blockquote {{
      margin: 14px 0;
      padding: 10px 16px;
      border-left: 3px solid var(--accent);
      background: var(--quote-bg);
      color: var(--muted);
      border-radius: 0 8px 8px 0;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.88em;
      background: var(--code-bg);
      padding: 2px 5px;
      border-radius: 5px;
    }}
    pre {{
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      overflow-x: auto;
      line-height: 1.45;
      margin: 14px 0;
    }}
    pre code {{
      background: transparent;
      padding: 0;
      font-size: 0.86rem;
    }}
    .table-wrap {{
      overflow-x: auto;
      margin: 16px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }}
    th, td {{
      padding: 8px 12px;
      border: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{
      background: var(--code-bg);
      font-weight: 600;
    }}
    a {{
      color: var(--accent);
      text-decoration: none;
    }}
    a:hover {{ text-decoration: underline; }}
    figure.visual-cue {{
      margin: 14px 0;
      padding: 10px;
      background: var(--quote-bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      break-inside: avoid;
      display: inline-block;
      max-width: 100%;
    }}
    figure.visual-cue img {{
      display: block;
      max-width: 100%;
      height: auto;
      max-height: 460px;
      border-radius: 6px;
      cursor: zoom-in;
    }}
    figure.visual-cue figcaption {{
      margin-top: 7px;
      font-size: 12.5px;
      color: var(--muted);
    }}
    .visual-cue-missing {{
      display: inline-block;
      font-size: 12.5px;
      color: var(--muted);
      padding: 4px 8px;
      border: 1px dashed var(--border);
      border-radius: 6px;
    }}
    .doc-footer {{
      margin-top: 32px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }}
    #img-lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(2, 6, 23, 0.86);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      z-index: 9999;
      cursor: zoom-out;
    }}
    #img-lightbox.open {{ display: flex; }}
    #img-lightbox img {{
      max-width: 95vw;
      max-height: 92vh;
      border-radius: 8px;
      box-shadow: 0 12px 48px rgba(0, 0, 0, 0.6);
    }}
    @media (max-width: 640px) {{
      .page {{ padding: 22px 18px; }}
    }}
    @media print {{
      body {{ background: #ffffff; color: #000000; padding: 0; }}
      .page {{ box-shadow: none; border: none; max-width: 100%; padding: 0; }}
      figure.visual-cue, table, pre {{ break-inside: avoid; }}
      #img-lightbox {{ display: none !important; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="doc-header">
      <h1>{safe_title}</h1>
      <div class="badges">{"".join(meta_badges)}</div>
      {instruction_html}
    </header>
    <article>
{body_html}
    </article>
    <footer class="doc-footer">
      Exported from local-transcribe · Session <code>{html.escape(session_id)}</code> · Self-contained single-file HTML
    </footer>
  </main>
  <div id="img-lightbox" role="dialog" aria-modal="true" aria-label="Image Preview">
    <img id="img-lightbox-target" src="" alt="" />
  </div>
  <script>
    (function () {{
      var box = document.getElementById("img-lightbox");
      var target = document.getElementById("img-lightbox-target");
      document.querySelectorAll("figure.visual-cue img").forEach(function (img) {{
        img.addEventListener("click", function () {{
          target.src = img.src;
          target.alt = img.alt || "";
          box.classList.add("open");
        }});
      }});
      box.addEventListener("click", function () {{
        box.classList.remove("open");
        target.src = "";
      }});
      document.addEventListener("keydown", function (ev) {{
        if (ev.key === "Escape") {{
          box.classList.remove("open");
          target.src = "";
        }}
      }});
    }})();
  </script>
</body>
</html>
"""
