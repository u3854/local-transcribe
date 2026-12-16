"""Self-contained single-file HTML exporter for Markdown notes with base64 images and LaTeX."""

from __future__ import annotations

import base64
import html
import mimetypes
import re
from pathlib import Path

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((frames/[^)\s]+)\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")
_DISPLAY_INLINE_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]")
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\s)((?:[^$\n]|\\\$)+?)(?<!\s)(?<!\\)\$(?!\$)")
_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^(?:[-*_]\s*){3,}$")
_UL_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

_LATEX_SYMBOLS: dict[str, str] = {
    # Operators & relations
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "ast": "∗",
    "star": "⋆",
    "circ": "∘",
    "bullet": "•",
    "approx": "≈",
    "simeq": "≃",
    "cong": "≅",
    "equiv": "≡",
    "neq": "≠",
    "ne": "≠",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "ll": "≪",
    "gg": "≫",
    "propto": "∝",
    "sim": "∼",
    # Arrows
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "Leftrightarrow": "⇔",
    "implies": "⟹",
    "iff": "⟺",
    "mapsto": "↦",
    "uparrow": "↑",
    "downarrow": "↓",
    # Logic & sets
    "in": "∈",
    "notin": "∉",
    "ni": "∋",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "cap": "∩",
    "emptyset": "∅",
    "varnothing": "∅",
    "forall": "∀",
    "exists": "∃",
    "neg": "¬",
    "land": "∧",
    "lor": "∨",
    # Calculus & big operators
    "infty": "∞",
    "partial": "∂",
    "nabla": "∇",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "ldots": "…",
    "cdots": "⋯",
    "dots": "…",
    "therefore": "∴",
    "because": "∵",
    "degree": "°",
    "angle": "∠",
    "perp": "⊥",
    "parallel": "∥",
    # Greek lowercase
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    # Greek uppercase
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    # Named functions
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "log": "log",
    "ln": "ln",
    "exp": "exp",
    "max": "max",
    "min": "min",
    "arg": "arg",
    "lim": "lim",
    "sup": "sup",
    "inf": "inf",
    "det": "det",
    "Pr": "Pr",
}

_TEXT_COMMANDS = {
    "text": "math-text",
    "mathrm": "math-text",
    "textrm": "math-text",
    "operatorname": "math-text",
    "textbf": "math-bold",
    "mathbf": "math-bold",
    "boldsymbol": "math-bold",
    "textit": "math-it",
    "mathit": "math-it",
    "mathsf": "math-sf",
    "mathtt": "math-tt",
    "texttt": "math-tt",
}

_SIZING_PREFIXES = {"left", "right", "big", "Big", "bigg", "Bigg", "middle"}


def _looks_like_math(inner: str) -> bool:
    """Avoid treating plain currency ranges like `$10 to $20` as inline math."""
    s = inner.strip()
    if not s:
        return False
    if re.match(r"^\d[\d,]*(?:\.\d+)?\s+[A-Za-z]{2,}", s) and not any(
        ch in s for ch in ("\\", "^", "_", "=", "<", ">")
    ):
        return False
    return True


def _render_latex_math(tex: str, *, plain_mode: bool = False) -> str:
    """Convert LaTeX math syntax into clean, offline-safe semantic HTML."""
    n = len(tex)
    pos = 0

    def _skip_ws() -> None:
        nonlocal pos
        while pos < n and tex[pos].isspace():
            pos += 1

    def _read_cmd_name() -> str:
        nonlocal pos
        start = pos
        while pos < n and tex[pos].isalpha():
            pos += 1
        return tex[start:pos]

    def _read_group() -> str:
        nonlocal pos
        _skip_ws()
        if pos >= n:
            return ""
        if tex[pos] == "{":
            pos += 1
            depth = 1
            start = pos
            while pos < n and depth > 0:
                if tex[pos] == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if tex[pos] == "{":
                    depth += 1
                elif tex[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        inner = tex[start:pos]
                        pos += 1
                        return inner
                pos += 1
            return tex[start:]
        if tex[pos] == "\\":
            pos += 1
            if pos < n and not tex[pos].isalpha():
                ch = tex[pos]
                pos += 1
                return "\\" + ch
            cmd = _read_cmd_name()
            if cmd in ("frac", "dfrac", "tfrac"):
                num = _read_group()
                den = _read_group()
                return f"\\{cmd}{{{num}}}{{{den}}}"
            if cmd in _TEXT_COMMANDS or cmd == "sqrt":
                arg = _read_group()
                return f"\\{cmd}{{{arg}}}"
            return "\\" + cmd
        ch = tex[pos]
        pos += 1
        return ch

    def _read_optional_bracket() -> str | None:
        nonlocal pos
        _skip_ws()
        if pos < n and tex[pos] == "[":
            pos += 1
            start = pos
            while pos < n and tex[pos] != "]":
                pos += 1
            val = tex[start:pos]
            if pos < n and tex[pos] == "]":
                pos += 1
            return val
        return None

    out: list[str] = []
    while pos < n:
        ch = tex[pos]

        if ch.isspace():
            _skip_ws()
            if out and not out[-1].endswith(" "):
                out.append(" ")
            continue

        if ch == "\\":
            pos += 1
            if pos >= n:
                break
            nxt = tex[pos]
            if not nxt.isalpha():
                pos += 1
                if nxt in (",", ";", ":", " "):
                    out.append("&thinsp;" if nxt == "," else " ")
                elif nxt == "!":
                    pass
                elif nxt == "\\":
                    out.append("<br />")
                else:
                    out.append(html.escape(nxt))
                continue

            cmd = _read_cmd_name()
            if cmd in _SIZING_PREFIXES:
                _skip_ws()
                if pos < n and tex[pos] == ".":
                    pos += 1
                continue
            if cmd in ("frac", "dfrac", "tfrac"):
                num_raw = _read_group()
                den_raw = _read_group()
                num_html = _render_latex_math(num_raw, plain_mode=plain_mode)
                den_html = _render_latex_math(den_raw, plain_mode=plain_mode)
                out.append(
                    '<span class="math-frac">'
                    f'<span class="math-num">{num_html}</span>'
                    f'<span class="math-den">{den_html}</span>'
                    "</span>"
                )
                continue
            if cmd == "sqrt":
                root_opt = _read_optional_bracket()
                inner_raw = _read_group()
                inner_html = _render_latex_math(inner_raw, plain_mode=plain_mode)
                prefix = f'<sup class="math-root">{_render_latex_math(root_opt)}</sup>' if root_opt else ""
                out.append(f'{prefix}√<span class="math-sqrt">{inner_html}</span>')
                continue
            if cmd in _TEXT_COMMANDS:
                cls = _TEXT_COMMANDS[cmd]
                inner_raw = _read_group()
                rendered = _render_latex_math(inner_raw, plain_mode=True)
                out.append(f'<span class="{cls}">{rendered}</span>')
                continue
            if cmd in _LATEX_SYMBOLS:
                sym = _LATEX_SYMBOLS[cmd]
                if cmd in {"sin", "cos", "tan", "log", "ln", "exp", "max", "min", "arg", "lim", "sup", "inf", "det", "Pr"}:
                    out.append(f'<span class="math-fn">{html.escape(sym)}</span>')
                else:
                    out.append(html.escape(sym))
                continue
            # Fallback: render command name cleanly without raw backslash
            out.append(html.escape(cmd))
            continue

        if ch in ("_", "^"):
            tag = "sub" if ch == "_" else "sup"
            pos += 1
            arg_raw = _read_group()
            arg_html = _render_latex_math(arg_raw, plain_mode=plain_mode)
            out.append(f"<{tag}>{arg_html}</{tag}>")
            continue

        if ch in ("{", "}"):
            pos += 1
            continue

        if plain_mode:
            out.append(html.escape(ch))
            pos += 1
            continue

        if ch.isalpha() and ch.isascii():
            out.append(f"<var>{html.escape(ch)}</var>")
            pos += 1
            continue

        if ch == "-":
            out.append("−")
            pos += 1
            continue

        out.append(html.escape(ch))
        pos += 1

    return "".join(out).strip()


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
    """Convert subset/GFM Markdown into sanitized HTML with base64 frames and LaTeX."""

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

        def _display_inline_repl(match: re.Match[str]) -> str:
            inner = (match.group(1) or match.group(2) or "").strip()
            rendered = _render_latex_math(inner)
            return _hold(f'<span class="math-block-inline">{rendered}</span>')

        def _paren_math_repl(match: re.Match[str]) -> str:
            rendered = _render_latex_math(match.group(1).strip())
            return _hold(f'<span class="math-inline">{rendered}</span>')

        def _dollar_math_repl(match: re.Match[str]) -> str:
            inner = match.group(1)
            if not _looks_like_math(inner):
                return match.group(0)
            rendered = _render_latex_math(inner.strip())
            return _hold(f'<span class="math-inline">{rendered}</span>')

        def _link_repl(match: re.Match[str]) -> str:
            label = html.escape(match.group(1))
            href = html.escape(match.group(2), quote=True)
            return _hold(
                f'<a href="{href}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )

        # Protect code spans, images, links, and math before HTML-escaping & emphasis
        working = _INLINE_CODE_RE.sub(_code_repl, text)
        working = _IMAGE_RE.sub(_img_repl, working)
        working = _LINK_RE.sub(_link_repl, working)
        working = _DISPLAY_INLINE_MATH_RE.sub(_display_inline_repl, working)
        working = _PAREN_MATH_RE.sub(_paren_math_repl, working)
        working = _INLINE_DOLLAR_RE.sub(_dollar_math_repl, working)

        escaped = html.escape(working, quote=False)
        escaped = escaped.replace("\\$", "$")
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

            # Standalone block math (`$$ ... $$` or `\[ ... \]`)
            if trimmed.startswith("$$") or trimmed.startswith("\\["):
                end_tok = "$$" if trimmed.startswith("$$") else "\\]"
                start_len = 2
                inner_parts: list[str] = []
                if trimmed.endswith(end_tok) and len(trimmed) > start_len + len(end_tok):
                    inner_parts.append(trimmed[start_len : -len(end_tok)].strip())
                    i += 1
                else:
                    first_rest = trimmed[start_len:].strip()
                    if first_rest:
                        inner_parts.append(first_rest)
                    i += 1
                    while i < n:
                        cur = lines[i].strip()
                        if cur.endswith(end_tok):
                            rem = cur[: -len(end_tok)].strip()
                            if rem:
                                inner_parts.append(rem)
                            i += 1
                            break
                        inner_parts.append(cur)
                        i += 1
                rendered = _render_latex_math(" ".join(p for p in inner_parts if p))
                if list_stack and (len(raw) - len(raw.lstrip(" "))) >= 2:
                    out.append(f'<div class="math-block">{rendered}</div>')
                else:
                    _close_lists()
                    out.append(f'<div class="math-block">{rendered}</div>')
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

            # Markdown table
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

            # Indented continuation line inside an open list item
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
                    or nxt.startswith("$$")
                    or nxt.startswith("\\[")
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
    custom_instruction: str = "",  # retained for API compatibility; intentionally omitted from report
    frames_dir: Path | None = None,
) -> str:
    """Render meeting notes Markdown into a standalone single-file HTML document."""
    del custom_instruction
    renderer = _HtmlNotesRenderer(frames_dir=frames_dir)
    body_html = renderer.render_body(markdown or "")

    safe_title = html.escape(title.strip() or f"Notes — {session_id}")
    meta_badges: list[str] = []
    if created_at:
        meta_badges.append(f'<span class="badge">Created {html.escape(created_at)}</span>')
    if preset:
        meta_badges.append(f'<span class="badge">{html.escape(preset)}</span>')
    if model_id:
        meta_badges.append(f'<span class="badge">{html.escape(model_id)}</span>')
    if renderer.embedded_frames:
        count = len(renderer.embedded_frames)
        meta_badges.append(
            f'<span class="badge badge-accent">{count} Visual Cue{"s" if count != 1 else ""}</span>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <script>
    (function () {{
      try {{
        var saved = localStorage.getItem("ltNotesTheme");
        var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        var theme = (saved === "dark" || saved === "light") ? saved : (prefersDark ? "dark" : "light");
        document.documentElement.setAttribute("data-theme", theme);
      }} catch (e) {{
        var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        document.documentElement.setAttribute("data-theme", prefersDark ? "dark" : "light");
      }}
    }})();
  </script>
  <style>
    :root,
    :root[data-theme="light"] {{
      --bg: #f3f2ee;
      --paper: #fcfbf9;
      --text: #27272a;
      --heading: #18181b;
      --muted: #6b6b73;
      --border: #e5e3dc;
      --accent: #527082;
      --accent-soft: #eaf0f3;
      --code-bg: #efede7;
      --quote-bg: #f7f6f2;
      --table-head: #f2f0ea;
      --shadow: 0 2px 18px rgba(24, 24, 27, 0.05);
    }}
    :root[data-theme="dark"] {{
      --bg: #111316;
      --paper: #181a1e;
      --text: #d4d4d8;
      --heading: #ececef;
      --muted: #8c8f98;
      --border: #262930;
      --accent: #82a3b5;
      --accent-soft: rgba(130, 163, 181, 0.13);
      --code-bg: #202329;
      --quote-bg: #14161a;
      --table-head: #1f2228;
      --shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 32px 16px 64px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Inter, sans-serif;
      font-size: 15px;
      line-height: 1.72;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.2s ease, color 0.2s ease;
    }}
    .page {{
      max-width: 840px;
      margin: 0 auto;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 40px 46px;
      box-shadow: var(--shadow);
      transition: background-color 0.2s ease, border-color 0.2s ease;
    }}
    .doc-header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 28px;
    }}
    .doc-header-top {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }}
    .doc-header h1 {{
      margin: 0 0 12px;
      color: var(--heading);
      font-size: 1.62rem;
      font-weight: 650;
      line-height: 1.28;
      letter-spacing: -0.02em;
    }}
    .theme-toggle {{
      flex-shrink: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 34px;
      height: 34px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--quote-bg);
      color: var(--muted);
      cursor: pointer;
      transition: color 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
    }}
    .theme-toggle:hover {{
      color: var(--heading);
      border-color: var(--accent);
      background: var(--code-bg);
    }}
    .theme-toggle svg {{
      width: 17px;
      height: 17px;
      display: block;
    }}
    :root[data-theme="dark"] .theme-toggle .icon-moon {{ display: none; }}
    :root:not([data-theme="dark"]) .theme-toggle .icon-sun {{ display: none; }}
    .badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }}
    .badge {{
      display: inline-block;
      font-size: 11.5px;
      font-weight: 500;
      padding: 2px 9px;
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
    article h1, article h2, article h3, article h4, article h5, article h6 {{
      margin: 1.65em 0 0.55em;
      line-height: 1.32;
      color: var(--heading);
      font-weight: 620;
      letter-spacing: -0.014em;
    }}
    article h1 {{ font-size: 1.38rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    article h2 {{ font-size: 1.18rem; }}
    article h3 {{ font-size: 1.03rem; }}
    article h4 {{ font-size: 0.96rem; color: var(--muted); }}
    article p {{ margin: 0 0 0.95em; }}
    article ul, article ol {{ margin: 0.45em 0 1.05em; padding-left: 1.55em; }}
    article li {{ margin: 0.36em 0; }}
    article li > ul, article li > ol {{ margin: 0.32em 0 0.45em; }}
    article strong {{ color: var(--heading); font-weight: 620; }}
    .list-cont {{ margin-top: 0.3em; }}
    .list-figure {{ margin: 0.7em 0; }}
    hr {{
      border: 0;
      border-top: 1px solid var(--border);
      margin: 24px 0;
    }}
    blockquote {{
      margin: 16px 0;
      padding: 10px 16px;
      border-left: 3px solid var(--accent);
      background: var(--quote-bg);
      color: var(--muted);
      border-radius: 0 8px 8px 0;
    }}
    code {{
      font-family: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace;
      font-size: 0.86em;
      background: var(--code-bg);
      color: var(--heading);
      padding: 2px 5px;
      border-radius: 5px;
    }}
    pre {{
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 14px 16px;
      overflow-x: auto;
      line-height: 1.5;
      margin: 16px 0;
    }}
    pre code {{
      background: transparent;
      padding: 0;
      font-size: 0.84rem;
    }}
    .table-wrap {{
      overflow-x: auto;
      margin: 18px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 9px 12px;
      border: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{
      background: var(--table-head);
      color: var(--heading);
      font-weight: 600;
    }}
    a {{
      color: var(--accent);
      text-decoration: underline;
      text-decoration-color: var(--border);
      text-underline-offset: 3px;
    }}
    a:hover {{ text-decoration-color: var(--accent); }}
    /* Clean offline LaTeX typography */
    .math-inline,
    .math-block,
    .math-block-inline {{
      font-family: "STIX Two Math", "Cambria Math", Georgia, "Times New Roman", serif;
      font-size: 1.03em;
      letter-spacing: 0.005em;
      color: var(--heading);
    }}
    .math-block {{
      margin: 14px 0;
      padding: 10px 14px;
      background: var(--quote-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      text-align: center;
      overflow-x: auto;
    }}
    .math-inline var,
    .math-block var,
    .math-block-inline var {{
      font-style: italic;
    }}
    .math-text,
    .math-fn {{
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
      font-size: 0.9em;
      font-style: normal;
    }}
    .math-bold {{
      font-weight: 700;
      font-style: normal;
    }}
    .math-it {{ font-style: italic; }}
    .math-tt {{
      font-family: ui-monospace, "SF Mono", Menlo, monospace;
      font-size: 0.86em;
      font-style: normal;
    }}
    .math-frac {{
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      vertical-align: middle;
      margin: 0 0.18em;
      font-size: 0.86em;
      line-height: 1.15;
    }}
    .math-frac .math-num {{
      padding: 0 3px 2px;
      border-bottom: 1px solid currentColor;
    }}
    .math-frac .math-den {{
      padding: 2px 3px 0;
    }}
    .math-sqrt {{
      border-top: 1px solid currentColor;
      padding: 1px 3px 0 2px;
      margin-left: 1px;
    }}
    sub, sup {{
      font-size: 0.75em;
      line-height: 0;
    }}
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
      font-size: 12px;
      color: var(--muted);
    }}
    .visual-cue-missing {{
      display: inline-block;
      font-size: 12px;
      color: var(--muted);
      padding: 4px 8px;
      border: 1px dashed var(--border);
      border-radius: 6px;
    }}
    .doc-footer {{
      margin-top: 34px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }}
    #img-lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(12, 14, 18, 0.88);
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
      .page {{ padding: 24px 18px; }}
    }}
    @media print {{
      :root, :root[data-theme="dark"] {{
        --bg: #ffffff;
        --paper: #ffffff;
        --text: #18181b;
        --heading: #000000;
        --muted: #52525b;
        --border: #d4d4d8;
        --quote-bg: #fafafa;
        --code-bg: #f4f4f5;
        --table-head: #f4f4f5;
      }}
      body {{ padding: 0; }}
      .page {{ box-shadow: none; border: none; max-width: 100%; padding: 0; }}
      .theme-toggle, #img-lightbox {{ display: none !important; }}
      figure.visual-cue, table, pre {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="doc-header">
      <div class="doc-header-top">
        <h1>{safe_title}</h1>
        <button id="theme-toggle-btn" class="theme-toggle" type="button" aria-label="Toggle light/dark mode" title="Toggle light/dark mode">
          <svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"></path>
          </svg>
          <svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
          </svg>
        </button>
      </div>
      <div class="badges">{"".join(meta_badges)}</div>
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
      var root = document.documentElement;
      var toggleBtn = document.getElementById("theme-toggle-btn");
      if (toggleBtn) {{
        toggleBtn.addEventListener("click", function () {{
          var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
          root.setAttribute("data-theme", next);
          try {{ localStorage.setItem("ltNotesTheme", next); }} catch (e) {{}}
        }});
      }}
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
