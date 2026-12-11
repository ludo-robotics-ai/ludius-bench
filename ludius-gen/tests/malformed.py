"""Every malformed variant of a valid episode the scene model could write: each
field, nested ones too, dropped or set to a value of each JSON type."""

from collections.abc import Callable, Iterator
from copy import deepcopy
from functools import reduce
from operator import getitem

DROPPED = object()
VALUES = (DROPPED, None, 0, "x", [], {}, [0], {"k": 0}, True)


def crashes(
    normalize: Callable[[dict], object], ep: dict, repairs: tuple[type[Exception], ...]
) -> list[str]:
    """Each variant of `ep` that `normalize` fails with an error outside `repairs`."""
    found = []
    for label, broken in _variants(ep):
        try:
            normalize(broken)
        except repairs:
            continue
        except Exception as error:
            found.append(f"{label}: {type(error).__name__}: {error}")
    return found


def _variants(ep: dict) -> Iterator[tuple[str, dict]]:
    for path in _paths(ep):
        for value in VALUES:
            broken = deepcopy(ep)
            *outer, last = path
            node = reduce(getitem, outer, broken)
            if value is DROPPED:
                del node[last]
            else:
                node[last] = value
            yield (
                "/".join(map(str, path)) + (" dropped" if value is DROPPED else f"={value!r}"),
                broken,
            )


def _paths(node, prefix=()):
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list):
        items = enumerate(node)
    else:
        return
    for key, value in items:
        yield (*prefix, key)
        yield from _paths(value, (*prefix, key))
