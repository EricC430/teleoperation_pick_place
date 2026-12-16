"""Wire format shared with sim/physics_replay.py (policy=<host:port>) and scripts/s10_policy_server.py:
4-byte big-endian length + an .npz (allow_pickle=False). Strings travel as 0-d numpy string arrays."""

from __future__ import annotations

import io
import socket
import struct

import numpy as np


def send(sock: socket.socket, **arrays) -> None:
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    data = bio.getvalue()
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int, *, allow_eof: bool = False) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            if allow_eof and not buf:
                return None
            raise ConnectionError("peer closed the connection in the middle of a message")
        buf += chunk
    return bytes(buf)


def recv(sock: socket.socket) -> dict | None:
    """One message as {key: ndarray}; None if the peer closed cleanly between messages."""
    head = _recv_exact(sock, 4, allow_eof=True)
    if head is None:
        return None
    body = _recv_exact(sock, struct.unpack(">I", head)[0])
    return dict(np.load(io.BytesIO(body), allow_pickle=False))
