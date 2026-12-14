"""Unit tests for registry.utils.merge_patch (RFC 7396, issue #2178)."""

import copy

import pytest

from registry.utils.merge_patch import apply_merge_patch


@pytest.mark.unit
class TestApplyMergePatch:
    """apply_merge_patch follows RFC 7396."""

    def test_sets_named_key_and_keeps_others(self):
        result = apply_merge_patch({"team": "core", "tier": "gold"}, {"team": "payments"})

        assert result == {"team": "payments", "tier": "gold"}

    def test_null_removes_key(self):
        result = apply_merge_patch({"team": "core", "legacy_id": "A-12"}, {"legacy_id": None})

        assert result == {"team": "core"}

    def test_null_for_missing_key_is_a_no_op(self):
        result = apply_merge_patch({"team": "core"}, {"absent": None})

        assert result == {"team": "core"}

    def test_nested_objects_merge(self):
        target = {"limits": {"rps": 5, "burst": 10}}

        result = apply_merge_patch(target, {"limits": {"rps": 20, "burst": None}})

        assert result == {"limits": {"rps": 20}}

    def test_list_replaces_stored_list(self):
        result = apply_merge_patch({"regions": ["us-east-1", "us-west-2"]}, {"regions": ["eu"]})

        assert result == {"regions": ["eu"]}

    def test_dict_replaces_non_dict_value(self):
        result = apply_merge_patch({"owner": "alice"}, {"owner": {"name": "alice"}})

        assert result == {"owner": {"name": "alice"}}

    def test_non_dict_patch_replaces_target(self):
        assert apply_merge_patch({"a": 1}, ["x"]) == ["x"]

    def test_empty_patch_returns_equal_copy(self):
        target = {"a": 1}

        result = apply_merge_patch(target, {})

        assert result == target
        assert result is not target

    def test_non_dict_target_starts_empty(self):
        assert apply_merge_patch(None, {"a": 1}) == {"a": 1}

    def test_inputs_are_not_modified(self):
        target = {"a": 1, "nested": {"b": 2}}
        patch = {"a": None, "nested": {"c": 3}}
        target_before = copy.deepcopy(target)
        patch_before = copy.deepcopy(patch)

        apply_merge_patch(target, patch)

        assert target == target_before
        assert patch == patch_before

    def test_rfc_7396_appendix_a_example(self):
        target = {
            "title": "Goodbye!",
            "author": {"givenName": "John", "familyName": "Doe"},
            "tags": ["example", "sample"],
            "content": "This will be unchanged",
        }
        patch = {
            "title": "Hello!",
            "phoneNumber": "+01-123-456-7890",
            "author": {"familyName": None},
            "tags": ["example"],
        }

        result = apply_merge_patch(target, patch)

        assert result == {
            "title": "Hello!",
            "author": {"givenName": "John"},
            "tags": ["example"],
            "content": "This will be unchanged",
            "phoneNumber": "+01-123-456-7890",
        }
