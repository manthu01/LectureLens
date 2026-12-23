"""A cache for things that must be created only once, even by simultaneous first requests."""

import threading
from functools import lru_cache, wraps


def cached_once(fn):
    """Like `lru_cache`, but holds a lock while creating the value.

    `lru_cache` alone lets two threads that miss together both run `fn`. For the local Qdrant
    index that is an error (its folder can only be opened once); for models it loads them twice.
    """
    cached = lru_cache(fn)
    lock = threading.Lock()

    @wraps(fn)
    def wrapper(*args):
        with lock:
            return cached(*args)

    wrapper.cache_clear = cached.cache_clear
    return wrapper
