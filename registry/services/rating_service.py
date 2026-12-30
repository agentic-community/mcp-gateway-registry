"""
Shared rating service utilities for every rated asset type.

A rating entry records who rated by username, account id (``owner_id``) and
login provider (``owner_provider``). The rater's own entry is found the way
ownership is decided (``registry.auth.ownership.find_own_rating_index``), so
``OWNERSHIP_ID_MATCH_MODE`` governs entries saved before account ids were
recorded. Those entries still count in the average in every mode.
"""

import logging
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from ..auth.ownership import (
    OWNER_ID_FIELD,
    OWNER_PROVIDER_FIELD,
    caller_owner_id,
    caller_owner_provider,
    find_own_rating_index,
    name_match_allowed,
)

logger = logging.getLogger(__name__)


# Rating configuration constants
MAX_RATINGS_PER_RESOURCE = 100
MIN_RATING_VALUE = 1
MAX_RATING_VALUE = 5

# Refusal for a caller with no account id in strict mode.
RATING_NEEDS_ACCOUNT_ID: str = "Rating needs an account id"


class Rater(BaseModel):
    """Who is rating, taken from the request's user context."""

    username: str
    owner_id: str | None = None
    owner_provider: str | None = None


def validate_rating(rating: int) -> None:
    """
    Validate rating value with detailed logging.

    Args:
        rating: The rating value to validate

    Raises:
        ValueError: If rating is not an integer or not in valid range
    """
    if not isinstance(rating, int):
        logger.error(f"Invalid rating type: {rating} (type={type(rating)})")
        raise ValueError("Rating must be an integer")

    if rating < MIN_RATING_VALUE or rating > MAX_RATING_VALUE:
        logger.error(
            f"Invalid rating value: {rating}. Must be between {MIN_RATING_VALUE} and {MAX_RATING_VALUE}."
        )
        raise ValueError(
            f"Rating must be between {MIN_RATING_VALUE} and {MAX_RATING_VALUE} (inclusive)"
        )


def rater_from_context(
    user_context: Mapping[str, Any] | None,
) -> Rater:
    """Build the rater from a request's user context.

    Args:
        user_context: The rating request's user context.

    Returns:
        The rater, with the caller's account id and login provider when the
        caller has an account id.
    """
    context = user_context or {}
    return Rater(
        username=str(context.get("username") or ""),
        owner_id=caller_owner_id(context),
        owner_provider=caller_owner_provider(context),
    )


def rater_may_rate(
    rater: Rater,
) -> bool:
    """Return False for a rater with no account id in ``strict`` mode.

    Without an account id the registry cannot tell a rater's earlier rating
    from anyone else's, so in ``strict`` each rating would add a new entry and
    push other users' ratings out of the buffer.

    Args:
        rater: Who is rating.

    Returns:
        True when the rater may rate.
    """
    if rater.owner_id:
        return True
    return name_match_allowed()


def update_rating_details(
    rating_details: list[dict[str, Any]] | None,
    rater: Rater,
    rating: int,
    *,
    entity_type: str,
    path: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Update a rating list with a new or changed rating from one rater.

    The rater's own entry is found by ``find_own_rating_index``: by account id
    first, then, outside ``strict``, an entry without an account id by
    username. A found entry gets the new value and nothing else, so an entry
    found by name never gains an account id. Otherwise a new entry with the
    rater's username, account id and provider is appended, and the oldest
    entry is dropped beyond ``MAX_RATINGS_PER_RESOURCE``.

    Args:
        rating_details: Current list of rating entries.
        rater: Who is rating.
        rating: Rating value (already validated).
        entity_type: Asset type, for the metrics and the warn log.
        path: Asset path, for the warn log.

    Returns:
        Tuple of (updated_rating_details, is_new_rating).

    Raises:
        ValueError: If the rater may not rate (see ``rater_may_rate``).
    """
    if not rater_may_rate(rater):
        raise ValueError(RATING_NEEDS_ACCOUNT_ID)
    if rating_details is None:
        rating_details = []

    index = find_own_rating_index(
        rating_details,
        rater.owner_id,
        rater.username,
        entity_type=entity_type,
        path=path,
    )
    if index is not None:
        rating_details[index]["rating"] = rating
        logger.info(f"Updated existing rating for user {rater.username} on {path} to {rating}")
        return rating_details, False

    rating_details.append(
        {
            "user": rater.username,
            OWNER_ID_FIELD: rater.owner_id,
            OWNER_PROVIDER_FIELD: rater.owner_provider,
            "rating": rating,
        }
    )
    logger.info(f"Added new rating for user {rater.username} on {path}: {rating}")

    # Maintain a rotating buffer of MAX_RATINGS_PER_RESOURCE entries
    if len(rating_details) > MAX_RATINGS_PER_RESOURCE:
        rating_details.pop(0)
        logger.info(f"Removed oldest rating to maintain {MAX_RATINGS_PER_RESOURCE} entries limit")

    return rating_details, True


def calculate_average_rating(rating_details: list[dict[str, Any]]) -> float:
    """
    Calculate average rating from rating details.

    Args:
        rating_details: List of rating detail dicts with 'rating' key

    Returns:
        Average rating as float

    Raises:
        ValueError: If rating_details is empty
    """
    if not rating_details:
        raise ValueError("Cannot calculate average from empty rating details")

    all_ratings = [entry["rating"] for entry in rating_details]
    average = float(sum(all_ratings) / len(all_ratings))

    logger.debug(f"Calculated average rating: {average:.2f} from {len(all_ratings)} ratings")

    return average
