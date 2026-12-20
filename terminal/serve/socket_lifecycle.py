"""Bounded, opt-in diagnostics for accepted HTTP sockets; never record payloads."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import errno
import json
from itertools import islice
import os
import socket
import stat
import sys
import threading
import time
import traceback
import weakref


def _frames(frames):
    # No linecache lookups, source text, locals or new descriptors while recording a close.
    return [{'file': frame.f_code.co_filename, 'line': line, 'function': frame.f_code.co_name}
            for frame, line in frames]


class SocketLifecycle:
    def __init__(self, emit=None):
        self.emit = emit or (lambda value: print(json.dumps(value), file=sys.stderr, flush=True))
        self.lock = threading.RLock()
        self.events = deque(maxlen=256)
        self.by_id = {}
        self.by_fd = {}
        self.refs = {}
        self.sequence = 0
        self.originals = None

    def _record(self, operation, obj=None, fd=None):
        with self.lock:
            if obj is not None:
                owned = self.by_id.get(id(obj))
                current_fd = obj.fileno()
                if owned is None or self.refs.get(id(obj), lambda: None)() is not obj:
                    # An alias created with socket(fileno=...) can invalidate the accepted object.
                    owned = self.by_fd.get(current_fd)
                    if owned is None or current_fd < 0:
                        return
                fd = current_fd if current_fd >= 0 else owned.get('tracked_fd', owned['accepted_fd'])
            else:
                owned = self.by_fd.get(fd)
                if owned is None:
                    return
            entry = {'operation': operation, 'at_ns': time.time_ns(), 'fd': fd,
                     'accepted_sequence': owned['sequence'], 'socket_id': id(obj) if obj is not None else None,
                     'thread': threading.current_thread().name, 'native_thread': threading.get_native_id(),
                     'stack': _frames(islice(traceback.walk_stack(sys._getframe(1)), 9))[::-1]}
            self.events.append(entry)
            return entry

    def accepted(self, obj, peer):
        fd = obj.fileno()
        with self.lock:
            self.sequence += 1
            owned = {'sequence': self.sequence, 'accepted_fd': fd, 'peer': list(peer[:2]),
                     'socket_id': id(obj), 'accepted_at_ns': time.time_ns(),
                     'accepted_native_thread': threading.get_native_id()}
            self._track(obj, fd, owned)
            self.events.append({'operation': 'accepted', **owned})

    def duplicate(self, parent, obj, role):
        with self.lock:
            owned = self.by_id.get(id(parent))
            if owned is None:
                return
            fd = obj.fileno()
            self._track(obj, fd, {**owned, 'role': role, 'tracked_fd': fd, 'tracked_id': id(obj)})

    def _track(self, obj, fd, owned):
        socket_id = id(obj)

        def forget(ref):
            with self.lock:
                if self.refs.get(socket_id) is ref:
                    del self.refs[socket_id]
                    del self.by_id[socket_id]
                if self.by_fd.get(fd) is owned:
                    del self.by_fd[fd]

        self.by_id[socket_id] = owned
        self.refs[socket_id] = weakref.ref(obj, forget)
        self.by_fd[fd] = owned

    def failure(self, obj, error):
        if getattr(error, '_strata_reported', False):
            return
        if not isinstance(error, OSError) or error.errno not in (errno.EBADF, errno.ENOTSOCK):
            return
        fd = obj.fileno()
        with self.lock:
            owned = self.by_id.get(id(obj))
            if owned is None:
                return
            accepted_fd = owned['accepted_fd']
            related = {accepted_fd, owned.get('tracked_fd', accepted_fd)}
            recent = [dict(e) for e in self.events
                      if e.get('fd', e.get('accepted_fd')) in related
                      or e.get('accepted_sequence') == owned['sequence']][-24:]
            report = {'event': 'strata_socket_failure', 'at': datetime.now(timezone.utc).isoformat(),
                      'errno': error.errno, 'fd': fd, 'socket_closed': bool(getattr(obj, '_closed', False)),
                      'owner': dict(owned), 'recent_events': recent, 'native_thread': threading.get_native_id(),
                      'failure_stack': _frames(islice(traceback.walk_tb(error.__traceback__), 12))}
        try:
            info = os.fstat(fd)
            report['fd_valid'] = True
            report['fd_is_socket'] = stat.S_ISSOCK(info.st_mode)
        except OSError as exc:
            report['fd_valid'] = False
            report['fd_errno'] = exc.errno
        # A valid descriptor may already refer to another accepted connection.
        if report.get('fd_is_socket'):
            try:
                peer = obj.getpeername()
                if isinstance(peer, tuple):
                    report['peer_matches'] = list(peer[:2]) == owned['peer']
            except OSError as exc:
                report['peer_errno'] = exc.errno
            if sys.platform == 'darwin':
                # Apple XNU bsd/sys/socket_private.h: SO_ISDEFUNCT. Read only.
                # SO_ERROR would consume a pending error and change the observed stream.
                try:
                    report['darwin_defunct'] = bool(obj.getsockopt(socket.SOL_SOCKET, 0x1101))
                except OSError as exc:
                    report['darwin_query_errno'] = exc.errno
        self.emit(report)
        error._strata_reported = True

    def _invoke(self, operation, call, args, kwargs, *, obj=None, fd=None):
        try:
            event = self._record(operation, obj=obj, fd=fd)
        except Exception:
            event = None  # Diagnostics must not prevent the original operation.
        if event is None:
            return call(*args, **kwargs)
        try:
            value = call(*args, **kwargs)
        except BaseException as exc:
            with self.lock:
                event.update(outcome='failed', finished_ns=time.time_ns(), errno=getattr(exc, 'errno', None))
            raise
        with self.lock:
            event.update(outcome='returned', finished_ns=time.time_ns())
        return value

    def install(self):
        if self.originals is not None:
            return
        old_close, old_real_close, old_os_close = socket.socket.close, socket.socket._real_close, os.close
        old_detach, old_socket_close, old_dup2 = socket.socket.detach, socket.close, os.dup2
        self.originals = old_close, old_real_close, old_os_close, old_detach, old_socket_close, old_dup2

        # A returned socket.close() alone need not release a descriptor held by a file object.
        def close(obj, *args, **kwargs):
            return self._invoke('socket_close', old_close, (obj, *args), kwargs, obj=obj)
        def real_close(obj, *args, **kwargs):
            return self._invoke('socket_real_close', old_real_close, (obj, *args), kwargs, obj=obj)
        def os_close(fd, *args, **kwargs):
            return self._invoke('os_close', old_os_close, (fd, *args), kwargs, fd=fd)
        def detach(obj, *args, **kwargs):
            return self._invoke('socket_detach', old_detach, (obj, *args), kwargs, obj=obj)
        def socket_close(fd, *args, **kwargs):
            return self._invoke('socket_close_fd', old_socket_close, (fd, *args), kwargs, fd=fd)
        def dup2(fd, fd2, *args, **kwargs):
            return self._invoke('os_dup2_target', old_dup2, (fd, fd2, *args), kwargs, fd=fd2)
        socket.socket.close, socket.socket._real_close, os.close = close, real_close, os_close
        socket.socket.detach, socket.close, os.dup2 = detach, socket_close, dup2

    def uninstall(self):
        if self.originals is not None:
            (socket.socket.close, socket.socket._real_close, os.close,
             socket.socket.detach, socket.close, os.dup2) = self.originals
            self.originals = None


def enabled():
    return os.environ.get('STRATA_SOCKET_DIAGNOSTICS') == '1'


_instance = None

def diagnostics():
    global _instance
    if not enabled():
        return None
    if _instance is None:
        _instance = SocketLifecycle()
        _instance.install()
    return _instance
