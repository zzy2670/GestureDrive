"""The released checkpoint puts fist at index 3. The controller uses 5."""

_NATIVE_TO_WIRE = (0, 1, 2, 5, 3, 4)
_WIRE_TO_NATIVE = (0, 1, 2, 4, 5, 3)


def _validate(value: int) -> int:
    if type(value) is not int or value not in range(6):
        raise ValueError("Expected a command integer from 0 to 5")
    return value


def to_wire(native: int) -> int:
    return _NATIVE_TO_WIRE[_validate(native)]


def to_native(wire: int) -> int:
    return _WIRE_TO_NATIVE[_validate(wire)]


def arbitrate(votes) -> int:
    """Resolve accepted wire commands. A zero vote abstains."""
    active = {_validate(vote) for vote in votes} - {0}
    if 5 in active:
        return 5
    return active.pop() if len(active) == 1 else 0


def aggregate_commands(labels) -> int:
    """Compute the original label used by the evaluation scripts."""
    return to_native(arbitrate(map(to_wire, labels)))
