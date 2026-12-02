import threading

from openhands.sdk.io.memory import InMemoryFileStore


def test_lock_is_reentrant_for_store_methods():
    store = InMemoryFileStore({"existing.txt": "value"})

    with store.lock("existing.txt"):
        store.write("new.txt", "new")
        assert store.read("new.txt") == "new"
        assert store.exists("existing.txt")


def test_concurrent_write_and_list_does_not_corrupt_iteration():
    store = InMemoryFileStore(max_size=20)
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for index in range(2_000):
                store.write(f"file-{index % 40}.txt", str(index))
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def lister() -> None:
        try:
            for _ in range(2_000):
                store.list("")
                store.exists("file-0.txt")
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=lister)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
