"""Authentication contracts shared across the deployable boundary.

Anything two processes must agree on byte-for-byte: the internal
service-to-service token (mint, verify, single-use enforcement), the
nginx-hop token audiences, OAuth session encryption, the privileged-group
markers, the RFC 8414/9728 metadata shapes, and the resource-binding claim
vocabulary.
"""
