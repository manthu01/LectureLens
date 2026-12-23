"""First requests arriving together must share one lazily created client."""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from app.config import settings
from app.retrieval import store


def test_simultaneous_first_requests_open_the_index_once(tmp_path, monkeypatch):
    real, opened = store.QdrantClient, []

    def slow_open(**kwargs):
        opened.append(kwargs)
        time.sleep(0.05)  # widen the window in which a second thread could also open it
        return real(**kwargs)

    monkeypatch.setattr(store, "QdrantClient", slow_open)
    monkeypatch.setattr(settings, "qdrant_url", "")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    store._client.cache_clear()
    gate = Barrier(8)

    def first_request(_):
        gate.wait()
        return store._client()

    try:
        with ThreadPoolExecutor(8) as pool:
            clients = list(pool.map(first_request, range(8)))
        assert len(opened) == 1
        assert all(c is clients[0] for c in clients)
        clients[0].close()
    finally:
        store._client.cache_clear()
