import threading
from collections.abc import Callable


def lazy[T](build: Callable[[], T]) -> Callable[[], T]:
    """A getter that builds the value on its first call, once across threads."""
    value: list[T] = []
    lock = threading.Lock()

    def get() -> T:
        if not value:
            with lock:
                if not value:
                    value.append(build())
        return value[0]

    return get
