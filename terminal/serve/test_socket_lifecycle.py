import errno
import json
import os
import socket
import threading
import unittest
from unittest.mock import patch
from serve.socket_lifecycle import SocketLifecycle, diagnostics

POSIX_SOCKETS = unittest.skipIf(os.name != "posix",
                                "a Windows socket is a handle, not a file descriptor: os.close, os.fstat and os.dup2 cannot reach it")


class SocketLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.reports = []
        self.audit = SocketLifecycle(self.reports.append)
        self.audit.install()
        self.addCleanup(self.audit.uninstall)

    def test_long_request_survives_short_connection_churn(self):
        class Connection:
            _closed = False

            def fileno(self):
                return -1

        active = Connection()
        self.audit.accepted(active, ('127.0.0.1', 12345))
        others = [Connection() for _ in range(1100)]
        for port, other in enumerate(others):
            self.audit.accepted(other, ('127.0.0.1', port))
        del others, other
        self.audit.failure(active, OSError(errno.EBADF, 'closed'))
        self.assertEqual(len(self.reports), 1)
        self.assertEqual(self.reports[0]['owner']['sequence'], 1)
        self.assertEqual(len(self.audit.by_id), 1)

    @POSIX_SOCKETS
    def test_reused_descriptor_is_not_the_original_connection(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            with socket.create_connection(listener.getsockname()) as first:
                original, peer = listener.accept()
                with original, socket.create_connection(listener.getsockname()) as second:
                    replacement, _ = listener.accept()
                    with replacement:
                        self.audit.accepted(original, peer)
                        os.dup2(replacement.fileno(), original.fileno())
                        self.audit.failure(original, OSError(errno.EBADF, 'read failed'))
                        self.assertTrue(self.reports[0]['fd_valid'])
                        self.assertFalse(self.reports[0]['peer_matches'])
                        self.assertEqual(original.getpeername(), second.getsockname())
                        self.assertNotEqual(first.getsockname(), second.getsockname())

    @POSIX_SOCKETS
    def test_external_fd_close_identifies_responsible_python_call(self):
        left, right = socket.socketpair()
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        fd = left.fileno()
        os.close(fd)
        try:
            left.recv(1)
        except OSError as error:
            self.audit.failure(left, error)
        self.assertEqual(len(self.reports), 1)
        report = self.reports[0]
        self.assertFalse(report['fd_valid'])
        self.assertFalse(report['socket_closed'])
        self.assertEqual(report['fd'], fd)
        event, = [e for e in report['recent_events'] if e['operation'] == 'os_close']
        self.assertEqual(event['outcome'], 'returned')
        self.assertGreaterEqual(event['finished_ns'], event['at_ns'])
        self.assertTrue(any(f['function'] == self._testMethodName for e in report['recent_events'] for f in e.get('stack', [])))
        left.detach()  # The intentionally invalid raw descriptor must not close a reused descriptor.

    def test_native_close_and_detach_have_separate_caller_events(self):
        left, right = socket.socketpair()
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        socket.close(left.detach())
        with self.assertRaises(OSError) as exc:
            left.recv(1)
        self.audit.failure(left, exc.exception)
        report, = self.reports
        events = [e for e in report['recent_events'] if e.get('accepted_sequence') == report['owner']['sequence']]
        self.assertEqual([e['operation'] for e in events], ['socket_detach', 'socket_close_fd'])
        self.assertEqual(report['native_thread'], threading.get_native_id())
        self.assertEqual(report['owner']['accepted_native_thread'], threading.get_native_id())
        self.assertTrue(all(e['native_thread'] == threading.get_native_id() for e in events))

    def test_close_through_another_object_identifies_the_actual_thread(self):
        left, right = socket.socketpair()
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        alias = socket.socket(fileno=left.fileno())
        thread = threading.Thread(target=alias.close, name="alias-closer")
        thread.start()
        thread.join()
        try:
            self.audit.failure(left, OSError(errno.EBADF, 'closed'))
            report, = self.reports
            event, = [e for e in report['recent_events'] if e['operation'] == 'socket_real_close']
            self.assertEqual(event['native_thread'], thread.native_id)
            self.assertEqual(event['socket_id'], id(alias))
            self.assertEqual(event['accepted_sequence'], report['owner']['sequence'])
            self.assertNotEqual(event['socket_id'], report['owner']['socket_id'])
        finally:
            left.detach()

    @POSIX_SOCKETS
    def test_failed_duplicate_is_a_call_attempt_not_evidence_of_a_close(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        with self.assertRaises(OSError):
            os.dup2(-1, left.fileno())
        self.audit.failure(left, OSError(errno.EBADF, 'copy failed'))
        report, = self.reports
        self.assertTrue(report['fd_valid'])
        event, = [e for e in report['recent_events'] if e['operation'] == 'os_dup2_target']
        self.assertEqual(event['outcome'], 'failed')
        self.assertEqual(event['errno'], errno.EBADF)
        right.sendall(b'x')
        self.assertEqual(left.recv(1), b'x')

    def test_object_close_is_distinguished_and_does_not_change_peer_eof(self):
        left, right = socket.socketpair()
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12346))
        left.close()
        self.assertEqual(right.recv(1), b'')
        try:
            left.recv(1)
        except OSError as error:
            self.audit.failure(left, error)
        report = self.reports[0]
        self.assertTrue(report['socket_closed'])
        self.assertEqual(report['fd'], -1)
        self.assertIn('socket_real_close', [e['operation'] for e in report['recent_events']])

    @POSIX_SOCKETS
    def test_payloads_and_error_text_are_never_emitted(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close); self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12347))
        self.audit.failure(left, OSError(errno.EBADF, 'private-token-prompt-and-image'))
        encoded = json.dumps(self.reports)
        self.assertNotIn('private-token-prompt-and-image', encoded)
        self.assertNotIn('linecache', encoded)
        self.assertTrue(self.reports[0]['fd_valid'])

    def test_disabled_has_no_global_hook(self):
        with patch.dict(os.environ, {'STRATA_SOCKET_DIAGNOSTICS': '0'}):
            self.assertIsNone(diagnostics())

    @POSIX_SOCKETS
    def test_darwin_reports_defunct_state_without_clearing_socket_errors(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        with patch('serve.socket_lifecycle.sys.platform', 'darwin'), \
                patch.object(socket.socket, 'getsockopt', return_value=8) as query:
            self.audit.failure(left, OSError(errno.EBADF, 'receive failed'))
            query.assert_called_once_with(socket.SOL_SOCKET, 0x1101)
        self.assertTrue(self.reports[0]['darwin_defunct'])
        self.assertTrue(self.reports[0]['fd_valid'])

    @POSIX_SOCKETS
    def test_optional_darwin_diagnostic_can_be_unavailable(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        self.audit.accepted(left, ('127.0.0.1', 12345))
        with patch('serve.socket_lifecycle.sys.platform', 'darwin'), \
                patch.object(socket.socket, 'getsockopt', side_effect=OSError(errno.ENOPROTOOPT, 'unsupported')):
            self.audit.failure(left, OSError(errno.EBADF, 'receive failed'))
        self.assertNotIn('darwin_defunct', self.reports[0])
        self.assertEqual(self.reports[0]['darwin_query_errno'], errno.ENOPROTOOPT)

    def test_non_ebadf_and_untracked_socket_have_no_report(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close); self.addCleanup(right.close)
        self.audit.failure(left, OSError(errno.EBADF, 'ignored'))
        self.audit.accepted(left, ('127.0.0.1', 12348))
        self.audit.failure(left, ConnectionResetError(errno.ECONNRESET, 'ignored'))
        self.assertEqual(self.reports, [])

if __name__ == '__main__':
    unittest.main()
