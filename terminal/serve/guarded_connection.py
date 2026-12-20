"""Preserve a single HTTP byte stream across a lost read descriptor."""
from contextlib import contextmanager
import errno
import io
import os
import socket
import stat


class _Reader(io.RawIOBase):
    def __init__(self, owner):
        self.owner = owner

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError("read from closed stream")
        return self.owner.read_into(buffer)


class GuardedConnection:
    """One HTTP handler owns both references. Never reconnect or replay bytes."""

    def __init__(self, connection, audit=None):
        self.addresses = connection.getsockname(), connection.getpeername()
        self.current = connection
        self.reserve = connection.dup()
        self.audit = audit
        self._track(self.reserve, "reserve")

    def _track(self, sock, role):
        if self.audit is not None:
            try:
                self.audit.duplicate(self.current, sock, role)
            except Exception:
                pass  # Diagnostics must not change the stream.

    def _failure(self, sock, exc):
        if self.audit is not None:
            try:
                self.audit.failure(sock, exc)
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.current, name)

    def makefile(self, mode, buffering=-1):
        if mode != "rb":
            return self.current.makefile(mode, buffering)
        raw = _Reader(self)
        if buffering == 0:
            return raw
        return io.BufferedReader(raw, io.DEFAULT_BUFFER_SIZE if buffering < 0 else buffering)

    def _matches(self, sock):
        if sock.getsockname() != self.addresses[0]:
            return False
        try:
            return sock.getpeername() == self.addresses[1]
        except OSError as exc:
            # After a reset Darwin reports EINVAL, Linux ENOTCONN.
            # Let recv deliver the pending reset and close both references.
            if exc.errno in (errno.ENOTCONN, errno.EINVAL):
                return True
            raise

    def _duplicate(self):
        if os.name != "posix":
            return self.current.dup()
        # socket.dup() can leak its new fd if wrapping a reused file fails.
        # Check the duplicate, not the original number, to avoid a reuse race.
        fd = os.dup(self.current.fileno())
        try:
            if not stat.S_ISSOCK(os.fstat(fd).st_mode):
                raise OSError(errno.ENOTSOCK, "accepted descriptor is no longer a socket")
        except BaseException:
            os.close(fd)
            raise
        pinned = socket.socket(fileno=fd)
        pinned.settimeout(self.current.gettimeout())
        return pinned

    @contextmanager
    def _pinned(self):
        # Pin the open file description before checking the TCP endpoints.
        # A later reuse of the original fd cannot redirect this read.
        pinned = self._duplicate()
        try:
            if not self._matches(pinned):
                raise OSError(errno.EBADF, "accepted socket replaced")
        except BaseException:
            pinned.close()
            raise
        self._track(pinned, "pinned")
        operation_failed = False
        try:
            yield pinned
        except OSError as exc:
            self._failure(pinned, exc)
            operation_failed = True
            raise
        finally:
            # A close error must never cause a successful recv to be repeated:
            # those bytes have already been consumed from this byte stream.
            self._release(pinned, report_loss=not operation_failed)

    def sendall(self, data, flags=0):
        with self._pinned() as pinned:
            pinned.sendall(data, flags)

    def recv(self, size, flags=0):
        with self._pinned() as pinned:
            return pinned.recv(size, flags)

    def shutdown(self, how):
        with self._pinned() as pinned:
            pinned.shutdown(how)

    def _read(self, buffer):
        with self._pinned() as pinned:
            return pinned.recv_into(buffer)

    def read_into(self, buffer):
        try:
            return self._read(buffer)
        except OSError as exc:
            if exc.errno not in (errno.EBADF, errno.ENOTSOCK) or self.reserve is None:
                raise
            lost = self.current
            self._failure(lost, exc)
            timeout = lost.gettimeout()
            self.current, self.reserve = self.reserve, None
            self._release(lost)
            if not self._matches(self.current):
                raise
            self.current.settimeout(timeout)
            return self._read(buffer)

    def _release(self, sock, report_loss=False):
        if sock.fileno() < 0:
            return
        try:
            owned = self._matches(sock)
            if not owned:
                raise OSError(errno.EBADF, "socket was replaced")
        except OSError as exc:
            if exc.errno in (errno.EBADF, errno.ENOTSOCK):
                if report_loss:
                    self._failure(sock, exc)
                sock.detach()
                return
        try:
            sock.close()
        except OSError as exc:
            if exc.errno not in (errno.EBADF, errno.ENOTSOCK):
                raise
            self._failure(sock, exc)

    def close(self):
        try:
            self._release(self.current)
        finally:
            if self.reserve is not None:
                self._release(self.reserve)
