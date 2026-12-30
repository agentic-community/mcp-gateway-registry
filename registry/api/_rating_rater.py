"""Who is rating, for the five rate routes.

Servers, agents, skills, custom entities and virtual servers each have a
``POST .../rate`` route. Each builds its rater here, so all five refuse the
same callers with the same answer.
"""

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException, status

from ..services.rating_service import (
    RATING_NEEDS_ACCOUNT_ID,
    Rater,
    rater_from_context,
    rater_may_rate,
)

logger = logging.getLogger(__name__)


def rater_for_request(
    user_context: Mapping[str, Any],
    path: str,
) -> Rater:
    """Return the rater for a rate request, or refuse it.

    In ``strict`` mode a caller with no account id (a static API key, for
    example) cannot rate: the registry could not find that caller's earlier
    rating, so every rating would add a new entry.

    Args:
        user_context: The request's user context.
        path: The rated asset's path, for the log line.

    Returns:
        The rater.

    Raises:
        HTTPException: 403 when the caller may not rate.
    """
    rater = rater_from_context(user_context)
    if not rater_may_rate(rater):
        logger.warning(
            "Refused a rating on %s from %s: no account id and OWNERSHIP_ID_MATCH_MODE=strict",
            path,
            rater.username,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=RATING_NEEDS_ACCOUNT_ID,
        )
    return rater
