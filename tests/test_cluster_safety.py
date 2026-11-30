import contextlib
import io
import json
import shlex
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from scripts import launch_cluster as launcher


class HealthTests(unittest.TestCase):
    def test_health_requires_requested_model(self):
        class API(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                if self.path == '/v1/models':
                    self.wfile.write(json.dumps({'data': [{'id': 'actual-model'}]}).encode())

            def log_message(self, format, *args):
                pass

        with HTTPServer(('127.0.0.1', 0), API) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()

            try:
                for model, code in [('wrong-model', 1), ('actual-model', 0)]:
                    with self.subTest(model=model), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
                        launcher.main(['health', '--host', '127.0.0.1', '--port', str(server.server_port), '--served-model-name', model])
                    self.assertEqual(cm.exception.code, code)
            finally:
                server.shutdown()
                thread.join()


class LifecycleTests(unittest.TestCase):
    image = 'sha256:' + 'a' * 64

    def simulate(self, args, *, occupied=False, drift=False, unreachable=False, stopped=False):
        self.changes = []

        def invoke(rank, cmd):
            rc, out = 0, ''
            if rank and unreachable:
                rc = 255
            elif cmd[:2] == ['docker', 'ps'] and '--no-trunc' in cmd:
                out = ('1' if rank else '0') * 64 + ' safety-test' if occupied else ''
            elif cmd[:2] == ['docker', 'ps']:
                out = 'safety-test' if rank and occupied else ''
            elif cmd[:3] == ['docker', 'image', 'inspect']:
                out = self.image if not (drift and rank) else 'sha256:' + 'b' * 64
            elif cmd[:3] == ['docker', 'container', 'inspect']:
                out = ('exited' if rank and stopped else 'running') + ' ' + (self.image if not (rank and drift) else 'sha256:' + 'b' * 64)
            elif cmd[0] != 'test':
                self.changes.append(cmd)
            return subprocess.CompletedProcess(cmd, rc, out, 'unreachable' if rc else '')

        with patch.object(launcher, 'run_local', side_effect=lambda cmd: invoke(0, cmd)), patch.object(launcher, 'run_node1', side_effect=lambda host, cmd: invoke(1, shlex.split(cmd))), patch.object(launcher, 'check_http_ready', return_value=(True, 'READY')), contextlib.redirect_stdout(io.StringIO()):
            launcher.main([*args, '--container-name', 'safety-test', '--load-format', 'dummy'])

    def test_start_refuses_existing_name_without_mutation(self):
        with self.assertRaises(SystemExit):
            self.simulate(['start', '--drop-page-cache'], occupied=True)
        self.assertEqual(self.changes, [])

    def test_start_refuses_unknown_or_different_image_without_mutation(self):
        for scenario in [{'unreachable': True}, {'drift': True}]:
            with self.subTest(scenario=scenario), self.assertRaises(SystemExit):
                self.simulate(['start', '--drop-page-cache'], **scenario)
            self.assertEqual(self.changes, [])

    def test_start_launches_by_immutable_id_without_removal(self):
        self.simulate(['start'])
        runs = [cmd for cmd in self.changes if cmd[:2] == ['docker', 'run']]
        self.assertEqual(len(runs), 2)
        self.assertTrue(all(self.image in cmd for cmd in runs))
        self.assertFalse(any(cmd[:2] == ['docker', 'rm'] for cmd in self.changes))

    def test_status_fails_if_cluster_not_verified_even_when_api_ready(self):
        for scenario in [{'unreachable': True}, {'drift': True}, {'stopped': True}]:
            with self.subTest(scenario=scenario), self.assertRaises(SystemExit) as cm:
                self.simulate(['status'], **scenario)
            self.assertNotEqual(cm.exception.code, 0)
            self.assertEqual(self.changes, [])
        self.simulate(['status'])

    def test_stop_fails_before_removal_when_worker_is_unknown(self):
        with self.assertRaises(SystemExit):
            self.simulate(['stop'], occupied=True, unreachable=True)
        self.assertEqual(self.changes, [])

    def test_stop_only_removes_observed_ids_worker_first(self):
        self.simulate(['stop'], occupied=True)
        self.assertEqual(self.changes, [['docker', 'rm', '-f', '--', c * 64] for c in '10'])
        self.simulate(['stop'])
        self.assertEqual(self.changes, [])