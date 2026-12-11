"""Tests for writing the UI title and branded icons into the SPA shell."""

import json
from pathlib import Path

import pytest

import registry.main as registry_main
from registry.core.config import settings
from registry.utils import index_html
from registry.utils.index_html import (
    MAX_TEMPLATE_CHARS,
    check_root_path,
    read_branded_icons,
    render_index_html,
)

TEMPLATE: str = (
    '<!DOCTYPE html><html lang="en"><head>\n'
    '    <meta charset="utf-8" />\n'
    '    <link rel="icon" href="/favicon.ico" sizes="32x32" />\n'
    '    <link rel="icon" type="image/svg+xml" href="/static/media/favicon.abc.svg" />\n'
    '    <link rel="apple-touch-icon" href="/static/media/apple-touch-icon.abc.png" />\n'
    '    <meta name="description" content="AI Gateway & Registry - Manage your AI agents'
    ' and MCP servers" />\n'
    "    <title>AI Gateway & Registry</title>\n"
    '  </head><body><div id="root"></div></body></html>'
)


def _render(
    ui_title: str = "Internal MCP Gateway",
    root_path: str = "",
    favicon: str | None = None,
    apple_touch_icon: str | None = None,
) -> str:
    return render_index_html(
        TEMPLATE,
        ui_title=ui_title,
        root_path=root_path,
        favicon=favicon,
        apple_touch_icon=apple_touch_icon,
    )


class TestTitle:
    def test_title_tag_carries_the_ui_title(self) -> None:
        assert "<title>Internal MCP Gateway</title>" in _render()

    def test_built_in_title_is_gone(self) -> None:
        assert "AI Gateway" not in _render()

    def test_description_carries_the_ui_title(self) -> None:
        assert 'content="Internal MCP Gateway - Manage your AI agents and MCP servers"' in _render()

    def test_page_hands_the_title_to_the_frontend(self) -> None:
        assert '<meta name="ui-title" content="Internal MCP Gateway" />' in _render()

    def test_title_is_html_escaped_everywhere(self) -> None:
        document = _render(ui_title='</title><script>alert(1)</script>"&')
        assert "<script>alert(1)" not in document
        assert document.count("&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;&quot;&amp;") == 3

    def test_title_with_regex_replacement_characters_is_kept_literally(self) -> None:
        assert "<title>A \\1 \\g&lt;0&gt; B</title>" in _render(ui_title="A \\1 \\g<0> B")


class TestIcons:
    def test_built_in_icons_stay_without_branding(self) -> None:
        document = _render()
        assert "/favicon.ico" in document
        assert "apple-touch-icon.abc.png" in document

    def test_branded_favicon_replaces_every_icon_link(self) -> None:
        document = _render(favicon="brand.svg")
        assert document.count('rel="icon"') == 1
        assert '<link rel="icon" href="/branding/brand.svg" />' in document
        assert "/favicon.ico" not in document

    def test_branded_apple_touch_icon_replaces_the_built_in_one(self) -> None:
        document = _render(apple_touch_icon="touch.png")
        assert document.count('rel="apple-touch-icon"') == 1
        assert '<link rel="apple-touch-icon" href="/branding/touch.png" />' in document

    def test_branded_favicon_leaves_the_apple_touch_icon_alone(self) -> None:
        assert "apple-touch-icon.abc.png" in _render(favicon="brand.svg")

    def test_icon_urls_carry_root_path(self) -> None:
        document = _render(root_path="/registry/", favicon="brand.svg", apple_touch_icon="t.png")
        assert 'href="/registry/branding/brand.svg"' in document
        assert 'href="/registry/branding/t.png"' in document

    def test_apple_touch_icon_is_added_when_the_shell_has_none(self) -> None:
        template = TEMPLATE.replace(
            '<link rel="apple-touch-icon" href="/static/media/apple-touch-icon.abc.png" />', ""
        )
        document = render_index_html(
            template,
            ui_title="T",
            root_path="",
            favicon=None,
            apple_touch_icon="t.png",
        )
        assert '<link rel="apple-touch-icon" href="/branding/t.png" />' in document


class TestRobustness:
    def test_icon_link_inside_a_comment_is_left_alone(self) -> None:
        template = TEMPLATE.replace(
            "<head>\n", '<head>\n    <!-- <link rel="icon" href="/old.ico"> -->\n', 1
        )
        document = render_index_html(
            template, ui_title="T", root_path="", favicon="brand.svg", apple_touch_icon=None
        )
        assert '<!-- <link rel="icon" href="/old.ico"> -->' in document
        assert document.count('<link rel="icon" href="/branding/brand.svg" />') == 1
        assert "/favicon.ico" not in document

    def test_data_rel_attribute_is_not_an_icon_link(self) -> None:
        template = TEMPLATE.replace("<head>\n", '<head>\n    <link data-rel="icon" href="/x">\n', 1)
        document = render_index_html(
            template, ui_title="T", root_path="", favicon="brand.svg", apple_touch_icon=None
        )
        assert '<link data-rel="icon" href="/x">' in document

    def test_title_with_invalid_utf8_bytes_still_encodes(self) -> None:
        document = _render(ui_title="Gateway \udcff")
        document.encode("utf-8")
        assert "Gateway" in document


class TestReadBrandedIcons:
    @staticmethod
    def _manifest(
        folder: Path,
        content: object,
    ) -> None:
        (folder / "manifest.json").write_text(
            content if isinstance(content, str) else json.dumps(content)
        )

    def test_reads_both_names(self, tmp_path: Path) -> None:
        self._manifest(tmp_path, {"favicon": "f.svg", "appleTouchIcon": "t.png"})
        assert read_branded_icons(tmp_path) == ("f.svg", "t.png")

    def test_missing_manifest_means_no_branding(self, tmp_path: Path) -> None:
        assert read_branded_icons(tmp_path) == (None, None)

    def test_missing_folder_means_no_branding(self, tmp_path: Path) -> None:
        assert read_branded_icons(tmp_path / "absent") == (None, None)

    @pytest.mark.parametrize("content", ["not json", "[]", '"text"', "null"])
    def test_unusable_manifest_means_no_branding(self, tmp_path: Path, content: str) -> None:
        self._manifest(tmp_path, content)
        assert read_branded_icons(tmp_path) == (None, None)

    @pytest.mark.parametrize(
        "value",
        [
            "https://evil.example/f.svg",
            "img/f.svg",
            "../f.svg",
            ".f.svg",
            "f.js",
            "f",
            'f.svg"><script>',
            ["f.svg"],
            7,
        ],
    )
    def test_names_that_are_not_branding_images_are_dropped(
        self, tmp_path: Path, value: object
    ) -> None:
        self._manifest(tmp_path, {"favicon": value, "appleTouchIcon": value})
        assert read_branded_icons(tmp_path) == (None, None)

    @pytest.mark.parametrize("opening", ["[", '{"a":'])
    def test_deeply_nested_manifest_means_no_branding_not_an_error(
        self, tmp_path: Path, opening: str
    ) -> None:
        closing = "]" if opening == "[" else "}"
        self._manifest(tmp_path, opening * 100_000 + closing * 100_000)
        assert read_branded_icons(tmp_path) == (None, None)

    def test_unusable_manifest_is_logged_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from registry.utils import index_html

        index_html._LOGGED_MANIFEST_PROBLEMS.clear()
        self._manifest(tmp_path, "not json")
        with caplog.at_level("WARNING"):
            for _ in range(5):
                read_branded_icons(tmp_path)
        assert caplog.text.count("ignoring unusable manifest.json") == 1

    def test_extension_match_ignores_case(self, tmp_path: Path) -> None:
        self._manifest(tmp_path, {"favicon": "F.SVG"})
        assert read_branded_icons(tmp_path) == ("F.SVG", None)


class TestIconCache:
    def test_unchanged_manifest_is_parsed_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "manifest.json").write_text(json.dumps({"favicon": "f.svg"}))
        calls: list[int] = []
        real = index_html._read_branded_icons
        monkeypatch.setattr(index_html, "_read_branded_icons", lambda d: calls.append(1) or real(d))
        for _ in range(5):
            assert read_branded_icons(tmp_path) == ("f.svg", None)
        assert len(calls) == 1

    def test_edited_manifest_is_read_again(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"favicon": "one.svg"}))
        assert read_branded_icons(tmp_path) == ("one.svg", None)
        manifest.write_text(json.dumps({"favicon": "two-longer.svg"}))
        assert read_branded_icons(tmp_path) == ("two-longer.svg", None)

    def test_replaced_symlink_target_is_read_again(self, tmp_path: Path) -> None:
        import os

        for name, icon in (("a", "one.svg"), ("b", "two.svg")):
            (tmp_path / name).mkdir()
            (tmp_path / name / "manifest.json").write_text(json.dumps({"favicon": icon}))
        os.symlink("a", tmp_path / "..data")
        os.symlink("..data/manifest.json", tmp_path / "manifest.json")
        assert read_branded_icons(tmp_path) == ("one.svg", None)
        (tmp_path / "..data").unlink()
        os.symlink("b", tmp_path / "..data")
        assert read_branded_icons(tmp_path) == ("two.svg", None)

    def test_removed_manifest_means_no_branding(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"favicon": "f.svg"}))
        assert read_branded_icons(tmp_path) == ("f.svg", None)
        manifest.unlink()
        assert read_branded_icons(tmp_path) == (None, None)


class TestRootPath:
    @pytest.mark.parametrize("value", ["", "/", "/registry", "/registry/", "/a/b-c_d.e~f"])
    def test_plain_paths_are_accepted(self, value: str) -> None:
        check_root_path(value)

    @pytest.mark.parametrize(
        "value",
        [
            "registry",
            "//evil.com",
            '/x"><script>',
            "/a b",
            "/a?b",
            "/a#b",
            "/a\\b",
            "/../x/",
            "http://x",
        ],
    )
    def test_anything_else_is_refused(self, value: str) -> None:
        with pytest.raises(ValueError, match="ROOT_PATH"):
            check_root_path(value)

    def test_startup_refuses_an_unsafe_root_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "index.html").write_text(TEMPLATE)
        monkeypatch.setattr(registry_main, "FRONTEND_BUILD_PATH", tmp_path)
        monkeypatch.setattr(registry_main, "_ROOT_PATH", '/x"><script>')
        with pytest.raises(ValueError, match="ROOT_PATH"):
            registry_main._build_cached_index_html()


class TestTemplateLimit:
    def test_oversized_index_is_served_unchanged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "index.html").write_text(TEMPLATE + " " * MAX_TEMPLATE_CHARS)
        monkeypatch.setattr(registry_main, "FRONTEND_BUILD_PATH", tmp_path)
        monkeypatch.setattr(registry_main, "_ROOT_PATH", "")
        assert registry_main._build_cached_index_html() is None


class TestRegistryIndex:
    def test_index_is_built_without_root_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "index.html").write_text(TEMPLATE)
        monkeypatch.setattr(registry_main, "FRONTEND_BUILD_PATH", tmp_path)
        monkeypatch.setattr(registry_main, "_ROOT_PATH", "")
        assert registry_main._build_cached_index_html() == TEMPLATE

    def test_render_uses_settings_and_branding_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "manifest.json").write_text(json.dumps({"favicon": "brand.svg"}))
        monkeypatch.setattr(settings, "ui_branding_dir", str(tmp_path))
        monkeypatch.setattr(settings, "ui_title", "Internal MCP Gateway")
        monkeypatch.setattr(registry_main, "_ROOT_PATH", "")

        document = registry_main._render_index_html(TEMPLATE)

        assert "<title>Internal MCP Gateway</title>" in document
        assert '<link rel="icon" href="/branding/brand.svg" />' in document

    def test_manifest_edit_shows_without_restart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "ui_branding_dir", str(tmp_path))
        monkeypatch.setattr(registry_main, "_ROOT_PATH", "")
        assert "branding/new.svg" not in registry_main._render_index_html(TEMPLATE)
        (tmp_path / "manifest.json").write_text(json.dumps({"favicon": "new.svg"}))
        assert "branding/new.svg" in registry_main._render_index_html(TEMPLATE)


@pytest.mark.skipif(
    not (registry_main.FRONTEND_BUILD_PATH / "index.html").exists(),
    reason="needs a built frontend (cd frontend && npm run build)",
)
class TestServedPage:
    """The SPA catch-all, end to end, against the real frontend build."""

    def test_login_page_is_served_with_the_branded_head(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from fastapi.testclient import TestClient

        (tmp_path / "manifest.json").write_text(
            json.dumps({"favicon": "brand.svg", "appleTouchIcon": "touch.png"})
        )
        monkeypatch.setattr(settings, "ui_branding_dir", str(tmp_path))
        monkeypatch.setattr(settings, "ui_title", "Internal MCP Gateway")

        response = TestClient(registry_main.app).get("/login")

        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
        assert "<title>Internal MCP Gateway</title>" in response.text
        assert '<meta name="ui-title" content="Internal MCP Gateway" />' in response.text
        assert '<link rel="icon" href="/branding/brand.svg" />' in response.text
        assert '<link rel="apple-touch-icon" href="/branding/touch.png" />' in response.text
        assert "AI Gateway" not in response.text
