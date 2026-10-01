"""Resumable figshare download in build_kcl_cache.py, against a fake server that drops connections."""

import hashlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_kcl_cache  # noqa: E402

DATA = bytes(range(256)) * 400  # 102,400 bytes


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int, cut_after: int | None):
        super().__init__(body)
        self.status, self.cut_after, self.sent = status, cut_after, 0

    def read(self, n=-1):
        if self.cut_after is not None and self.sent >= self.cut_after:
            raise ConnectionResetError("laptop went to sleep")
        chunk = super().read(n if self.cut_after is None else min(n, self.cut_after - self.sent))
        self.sent += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def fake_server(monkeypatch, cuts, honour_range=True, data=DATA):
    """Each request serves from the requested offset; the i-th request dies after cuts[i] bytes."""
    calls = []

    def urlopen(req, timeout=None, context=None):
        rng = req.get_header("Range") if hasattr(req, "get_header") else None
        start = int(rng.split("=")[1].rstrip("-")) if rng and honour_range else 0
        calls.append(start)
        cut = cuts[len(calls) - 1] if len(calls) <= len(cuts) else None
        return FakeResponse(data[start:], 206 if start else 200, cut)

    monkeypatch.setattr(build_kcl_cache.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(build_kcl_cache.time, "sleep", lambda s: None)
    return calls


@pytest.fixture
def file_info(tmp_path, monkeypatch):
    monkeypatch.setattr(build_kcl_cache, "RAW", tmp_path)
    return {"name": "AP9_46plusDIV6.raw", "size": len(DATA), "computed_md5": hashlib.md5(DATA).hexdigest(),
            "download_url": "https://example.invalid/file"}


def test_resumes_after_dropped_connections(monkeypatch, file_info):
    calls = fake_server(monkeypatch, cuts=[30_000, 50_000])
    path = build_kcl_cache.download(file_info)
    assert path.read_bytes() == DATA
    assert calls == [0, 30_000, 80_000]  # picked up where each attempt stopped


def test_server_ignoring_range_starts_over(monkeypatch, file_info):
    fake_server(monkeypatch, cuts=[30_000], honour_range=False)
    assert build_kcl_cache.download(file_info).read_bytes() == DATA


def test_bad_checksum_restarts_then_gives_up(monkeypatch, file_info):
    fake_server(monkeypatch, cuts=[], data=b"x" * len(DATA))  # right size, wrong content, every time
    with pytest.raises(RuntimeError):
        build_kcl_cache.download(file_info, attempts=3)
    assert not (build_kcl_cache.RAW / "AP9_46plusDIV6.part").exists()


def test_no_progress_gives_up(monkeypatch, file_info):
    fake_server(monkeypatch, cuts=[0] * 10)
    with pytest.raises(RuntimeError):
        build_kcl_cache.download(file_info, attempts=3)
