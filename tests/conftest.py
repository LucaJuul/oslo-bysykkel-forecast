"""Keep the test suite self-contained.

Tests must pass on a fresh clone with no network, database, secrets or model
files, both locally and in CI. These fixtures enforce that, so a test that
quietly depends on one of them fails instead of passing by luck.
"""

import ipaddress
import socket

import pytest

SECRET_VARS = ["DATABASE_URL", "BYSYKKEL_CLIENT_ID", "FROST_CLIENT_ID"]

_real_connect = socket.socket.connect


def _is_loopback(address) -> bool:
    # Unix sockets have a path, not a (host, port) tuple.
    if not isinstance(address, tuple):
        return True
    host = address[0]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _guarded_connect(self, address):
    # Loopback is allowed: asyncio on Windows connects a local socket pair
    # internally, and that is not network access.
    if not _is_loopback(address):
        raise RuntimeError(f"Tests must not use the network (tried {address!r})")
    return _real_connect(self, address)


@pytest.fixture(scope="session", autouse=True)
def isolated(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _guarded_connect)
        for name in SECRET_VARS:
            mp.delenv(name, raising=False)
        # Run from an empty folder, so local data/ and models/ are never read.
        mp.chdir(tmp_path_factory.mktemp("cwd"))
        yield
