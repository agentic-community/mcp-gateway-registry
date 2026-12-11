"""Server-side rendering of the SPA shell (``index.html``).

The registry serves the built ``index.html`` for every UI route. Before it
does, it writes the deployment's UI title, the branded favicon and the branded
Apple touch icon into the document, so the browser tab, the bookmark title and
the first paint show the deployment's identity instead of the built-in one
until JavaScript has loaded.

Everything inserted here comes from operator configuration, so it is escaped
(the title) or validated against the branding file rules (icon names) before it
reaches the document.
"""

import html
import json
import logging
import re
from pathlib import Path

from registry.utils.branding_files import (
    BRANDING_NAME_PATTERN,
    BRANDING_PATH_SEGMENT,
    BrandingFileRefusedError,
    read_branding_file,
)

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

# Name of the <meta> tag that hands the UI title to the frontend, so the first
# render already shows it (useUiTitle reads it; change both together).
UI_TITLE_META_NAME: str = "ui-title"

# Appended to the UI title for the <meta name="description"> text.
DESCRIPTION_SUFFIX: str = "Manage your AI agents and MCP servers"

# Image extensions an icon may have; the same set the frontend accepts.
ICON_EXTENSIONS: frozenset[str] = frozenset({".svg", ".png", ".webp", ".jpg", ".jpeg", ".ico"})

MANIFEST_NAME: str = "manifest.json"
FAVICON_KEY: str = "favicon"
APPLE_TOUCH_ICON_KEY: str = "appleTouchIcon"

_TITLE_TAG = re.compile(r"<title>.*?</title>", re.IGNORECASE | re.DOTALL)
_DESCRIPTION_TAG = re.compile(r'<meta\s+name=["\']description["\'][^>]*>', re.IGNORECASE)
_ICON_LINK = re.compile(r'<link\b[^>]*(?<![\w-])rel=["\']icon["\'][^>]*>[ \t]*\n?', re.IGNORECASE)
_APPLE_LINK = re.compile(
    r'<link\b[^>]*(?<![\w-])rel=["\']apple-touch-icon["\'][^>]*>[ \t]*\n?', re.IGNORECASE
)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HEAD_CLOSE = "</head>"

# Manifest problems already logged, so a bad manifest does not log on every page load.
_LOGGED_MANIFEST_PROBLEMS: set[str] = set()


def _icon_name(
    value: object,
) -> str | None:
    """Return ``value`` when it is a bare image file name the branding route serves."""
    if not isinstance(value, str) or not BRANDING_NAME_PATTERN.fullmatch(value):
        return None
    dot = value.rfind(".")
    if dot == -1 or value[dot:].lower() not in ICON_EXTENSIONS:
        return None
    return value


def _log_manifest_problem(
    kind: str,
    detail: str,
) -> None:
    """Log an unusable manifest once per kind of problem, not on every request."""
    if kind in _LOGGED_MANIFEST_PROBLEMS:
        return
    _LOGGED_MANIFEST_PROBLEMS.add(kind)
    logger.warning(
        "Branding: ignoring unusable %s for the page head (%s: %s). Further problems of "
        "this kind are not logged until restart.",
        MANIFEST_NAME,
        kind,
        detail[:200],
    )


def read_branded_icons(
    branding_dir: Path,
) -> tuple[str | None, str | None]:
    """Read the favicon and Apple touch icon names from the branding manifest.

    The manifest is read on every call, like the ``/branding/`` route, so an
    edited ConfigMap shows up without a restart. A missing, oversized,
    unreadable or malformed manifest means "no branded icons".

    Args:
        branding_dir: The configured branding folder (may not exist).

    Returns:
        The favicon and the Apple touch icon file names, each None when unset
        or not a valid image file name.
    """
    try:
        manifest = json.loads(read_branding_file(branding_dir, MANIFEST_NAME))
    except FileNotFoundError:
        return None, None
    except (BrandingFileRefusedError, ValueError, RecursionError) as e:
        # RecursionError: json.loads on a deeply nested document. Icons are cosmetic,
        # so any problem here means "no branded icons", never a failed page.
        _log_manifest_problem(type(e).__name__, str(e))
        return None, None
    if not isinstance(manifest, dict):
        return None, None
    return _icon_name(manifest.get(FAVICON_KEY)), _icon_name(manifest.get(APPLE_TOUCH_ICON_KEY))


def _icon_link(
    rel: str,
    root_path: str,
    name: str,
) -> str:
    """Build a ``<link>`` for a branding file; ``name`` already passed ``_icon_name``."""
    href = f"{root_path.rstrip('/')}/{BRANDING_PATH_SEGMENT}/{name}"
    return f'<link rel="{rel}" href="{html.escape(href, quote=True)}" />\n    '


def _live_matches(
    document: str,
    pattern: re.Pattern[str],
) -> list[re.Match[str]]:
    """Matches of ``pattern`` that are not inside an HTML comment."""
    comments = [m.span() for m in _HTML_COMMENT.finditer(document)]
    return [
        m
        for m in pattern.finditer(document)
        if not any(start <= m.start() < end for start, end in comments)
    ]


def _replace_links(
    document: str,
    pattern: re.Pattern[str],
    link: str,
) -> str:
    """Replace the first matching ``<link>`` with ``link`` and drop the others.

    Links inside HTML comments are left alone. When the document has no match,
    ``link`` goes just before ``</head>``.
    """
    matches = _live_matches(document, pattern)
    if not matches:
        return document.replace(_HEAD_CLOSE, f"{link}{_HEAD_CLOSE}", 1)
    pieces: list[str] = []
    position = 0
    for index, match in enumerate(matches):
        pieces.append(document[position : match.start()])
        if index == 0:
            pieces.append(link)
        position = match.end()
    pieces.append(document[position:])
    return "".join(pieces)


def render_index_html(
    template: str,
    *,
    ui_title: str,
    root_path: str,
    favicon: str | None,
    apple_touch_icon: str | None,
) -> str:
    """Write the deployment's identity into the SPA shell.

    Args:
        template: The built ``index.html``, with any ROOT_PATH rewrites applied.
        ui_title: The operator's UI title. It is HTML-escaped here.
        root_path: The deployment's ``ROOT_PATH`` (empty when none), which
            prefixes the branding URLs.
        favicon: Branded favicon file name, or None to keep the built-in one.
        apple_touch_icon: Branded Apple touch icon file name, or None to keep
            the built-in one.

    Returns:
        The document with the title, meta description, a ``ui-title`` meta tag
        and any branded icon links written in.
    """
    # A title with bytes that are not valid UTF-8 would fail when the page is encoded.
    title = html.escape(ui_title.encode("utf-8", "replace").decode("utf-8"), quote=True)
    description = f"{title} - {DESCRIPTION_SUFFIX}"
    document = _TITLE_TAG.sub(lambda _: f"<title>{title}</title>", template, count=1)
    document = _DESCRIPTION_TAG.sub(
        lambda _: f'<meta name="description" content="{description}" />', document, count=1
    )
    meta = f'<meta name="{UI_TITLE_META_NAME}" content="{title}" />\n    '
    document = document.replace(_HEAD_CLOSE, f"{meta}{_HEAD_CLOSE}", 1)
    if favicon:
        document = _replace_links(document, _ICON_LINK, _icon_link("icon", root_path, favicon))
    if apple_touch_icon:
        document = _replace_links(
            document, _APPLE_LINK, _icon_link("apple-touch-icon", root_path, apple_touch_icon)
        )
    return document
