"""Decode the registered final manifest and the array formats used by fixtures."""

from finmath.data_release import parse_seeds


def parse_manifest_seeds(payload: object, *, source: str) -> list[int]:
    if isinstance(payload, dict):
        fields = {"seeds_uint64_decimal", "seeds"}.intersection(payload)
        if len(fields) != 1:
            raise ValueError(
                f"{source}: expected exactly one seed array (seeds_uint64_decimal or seeds)"
            )
        payload = payload[fields.pop()]
    return parse_seeds(payload, source=source)
