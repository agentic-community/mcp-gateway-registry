"""The rating request body, shared by every rateable entity type.

Servers, agents, skills, virtual servers and custom entities all accept the same
body and run it through the same policy (``registry.services.rating_service``),
so the shape is declared once. Deliberately NOT validated here: the 1-5 bound
lives in ``rating_service.validate_rating`` so every entity type reports an
out-of-range rating the same way (a 400 from the route, not a 422 from FastAPI's
body parser).
"""

from pydantic import BaseModel


class RatingRequest(BaseModel):
    """Body for POST /api/<entity>/<id>/rate."""

    rating: int
