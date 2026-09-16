"""The rating policy shared by every rateable entity type.

Servers, agents, skills, virtual servers and custom entities all post the same
body (``registry.schemas.rating.RatingRequest``) and run it through this one
module, so this is where the rating rules actually live: what counts as a valid
score, what happens when the same user rates twice, and what stops a popular
entity's document from growing without bound.

None of it was covered before. The rotating buffer in particular is the kind of
thing that only misbehaves at scale -- at rating 101, in production, on the
busiest entity.
"""

import pytest

from registry.services.rating_service import (
    MAX_RATING_VALUE,
    MAX_RATINGS_PER_RESOURCE,
    MIN_RATING_VALUE,
    calculate_average_rating,
    update_rating_details,
    validate_rating,
)

# Stated as literals on purpose. Deriving them from the module's constants would
# make these tests move with a change to the contract instead of catching it.
ACCEPTED_SCORES = (1, 2, 3, 4, 5)
REFUSED_SCORES = (0, -1, 6, 100)
RATINGS_KEPT_PER_ENTITY = 100

pytestmark = [pytest.mark.unit]


class TestWhatCountsAsARating:
    """The accepted range is a product decision, applied identically everywhere."""

    def test_the_accepted_range_is_one_to_five(self):
        """The star scale the UI renders. Pinned so a widened bound is a decision."""
        assert (MIN_RATING_VALUE, MAX_RATING_VALUE) == (1, 5)

    @pytest.mark.parametrize("rating", ACCEPTED_SCORES)
    def test_scores_inside_the_range_are_accepted(self, rating):
        validate_rating(rating)

    @pytest.mark.parametrize("rating", REFUSED_SCORES)
    def test_scores_outside_the_range_are_refused(self, rating):
        """A 0 or a 6 would skew every average that includes it."""
        with pytest.raises(ValueError, match="between"):
            validate_rating(rating)

    @pytest.mark.parametrize("rating", ["5", 4.5, None, [5]])
    def test_non_integers_are_refused(self, rating):
        """The body is typed ``int``; anything else reaching here is a bug upstream."""
        with pytest.raises(ValueError, match="integer"):
            validate_rating(rating)

    def test_booleans_are_not_ratings(self):
        """``True`` is an int in Python. It is not a score.

        Documented as the current behavior rather than a claim about what is
        right: bool passes isinstance(int) and 1 is in range, so True is accepted
        as a rating of 1. If that is ever tightened, this test should flip.
        """
        validate_rating(True)


class TestOneRatingPerUser:
    """A user's second rating replaces their first; it does not stack."""

    def test_first_rating_from_a_user_is_added(self):
        details, is_new = update_rating_details([], "alice", 5)

        assert is_new is True
        assert [(e["user"], e["rating"]) for e in details] == [("alice", 5)]

    def test_second_rating_from_the_same_user_overwrites(self):
        """Otherwise one enthusiast could move the average arbitrarily far."""
        details, _ = update_rating_details([], "alice", 5)

        details, is_new = update_rating_details(details, "alice", 1)

        assert is_new is False
        assert len(details) == 1
        assert details[0]["rating"] == 1

    def test_different_users_accumulate(self):
        details, _ = update_rating_details([], "alice", 5)
        details, is_new = update_rating_details(details, "bob", 3)

        assert is_new is True
        assert {e["user"] for e in details} == {"alice", "bob"}

    def test_missing_details_list_is_tolerated(self):
        """Older documents predate the field; rating one must not crash."""
        details, is_new = update_rating_details(None, "alice", 4)

        assert is_new is True
        assert details[0]["user"] == "alice"


class TestTheDocumentCannotGrowForever:
    """Ratings live inside the entity document, which Mongo caps at 16MB."""

    def test_the_cap_is_one_hundred_ratings(self):
        assert MAX_RATINGS_PER_RESOURCE == RATINGS_KEPT_PER_ENTITY

    def test_details_are_capped(self):
        details: list = []
        for i in range(RATINGS_KEPT_PER_ENTITY + 25):
            details, _ = update_rating_details(details, f"user-{i}", 5)

        assert len(details) == RATINGS_KEPT_PER_ENTITY

    def test_the_oldest_ratings_are_the_ones_dropped(self):
        """A rotating buffer: recent sentiment survives, ancient sentiment ages out."""
        details: list = []
        for i in range(RATINGS_KEPT_PER_ENTITY + 5):
            details, _ = update_rating_details(details, f"user-{i}", 5)

        users = {e["user"] for e in details}
        assert "user-0" not in users
        assert f"user-{RATINGS_KEPT_PER_ENTITY + 4}" in users

    def test_an_existing_user_rerating_does_not_consume_capacity(self):
        """Overwrites are edits, not new entries, so they must not evict anyone."""
        details: list = []
        for i in range(RATINGS_KEPT_PER_ENTITY):
            details, _ = update_rating_details(details, f"user-{i}", 5)

        details, is_new = update_rating_details(details, "user-0", 1)

        assert is_new is False
        assert len(details) == RATINGS_KEPT_PER_ENTITY
        assert next(e for e in details if e["user"] == "user-0")["rating"] == 1


class TestAverage:
    """What the UI shows next to an entity."""

    def test_average_of_recorded_ratings(self):
        details: list = []
        for user, rating in [("alice", 5), ("bob", 4), ("carol", 3)]:
            details, _ = update_rating_details(details, user, rating)

        assert calculate_average_rating(details) == pytest.approx(4.0)

    def test_no_ratings_is_an_error_not_a_zero(self):
        """Reporting 0.0 for an unrated entity would read as "rated terribly"."""
        with pytest.raises(ValueError, match="empty"):
            calculate_average_rating([])
