"""Check the published episode and the local agent without model or simulator access."""
import http.client
import json
import re
import threading
import unittest
from unittest.mock import Mock

from demo.agent import DOCS, Episode, FRAMES, GOALS, MODEL, SCHEMA, VIDEO_SHA, record
from demo.agent_server import make_server


def action(obs, skill):
    return dict(observation_id=obs['observation_id'], skill=skill, reason='Test choice')


def choose(episode, skill):
    return episode.accept(action(episode.observe()[0], skill))


class TestPlayback(unittest.TestCase):
    def test_checkpoint_frames_match_original_video_and_native_clock(self):
        video = json.loads((DOCS / 'drafts/evidence/matched-v3-astra-recording.public.json').read_text())
        runs = json.loads((DOCS / 'evidence/rebuilt-matched-20261106-v3.json').read_text())
        entry = next(r for r in runs['scenarios'] if r['scenario_id'] == video['scenario_id'])
        arm = entry['arms']['astra']
        self.assertEqual(arm['model_id'], 'gpt-6-astra')
        self.assertEqual(video['source_video']['sha256'], VIDEO_SHA)
        for row in arm['model_execution']['decisions']:
            expected = row['reported_native_row_start'] // video['native_frame_stride']
            self.assertEqual(FRAMES[row['boundary']][0], expected)
        self.assertEqual(FRAMES['DETAIL'][0], FRAMES['PARKED'][0])

    def test_published_traces_are_bound_to_frames_and_legal_transitions(self):
        expected = {
            'cycle': ['approach_target', 'continue_local_control', 'retract'],
            'inspect': ['approach_target', 'inspect', 'continue_local_control', 'retract'],
            'cancel': ['approach_target', 'abort'],
        }
        self.assertEqual(set(expected), set(GOALS))
        for mission, skills in expected.items():
            trace = json.loads((DOCS / 'data' / f'agent-{mission}.json').read_text())
            self.assertEqual(trace['schema'], SCHEMA)
            self.assertEqual(trace['mission'], mission)
            self.assertEqual(trace['model'], 'gpt-6.3-astra')
            self.assertEqual(trace['model'], MODEL)
            self.assertEqual(trace['video_sha256'], VIDEO_SHA)
            self.assertIs(trace['playback_only'], True)
            self.assertEqual([s['skill'] for s in trace['steps']], skills)
            episode = Episode(mission)
            for step in trace['steps']:
                self.assertGreater(step.pop('inference_s'), 0)
                decision = {k: step[k] for k in ('observation_id', 'skill', 'reason')}
                self.assertEqual(episode.accept(decision), step)
            self.assertNotIn(episode.view, FRAMES)
            with self.assertRaises(ValueError):
                episode.observe()

    def test_controller_never_admits_arbitrary_motion_or_stale_requests(self):
        episode = Episode('inspect')
        stale = action(episode.observe()[0], 'approach_target')
        episode.accept(stale)
        for decision in [stale, dict(stale, force=4), action(episode.observe()[0], 'retract'),
                         action(episode.observe()[0], 'continue_local_control')]:
            with self.assertRaises(ValueError):
                episode.accept(decision)
        self.assertEqual(episode.view, 'PARKED')
        choose(episode, 'inspect')
        with self.assertRaises(ValueError):
            choose(episode, 'inspect')
        self.assertEqual(choose(episode, 'abort')['next_view'], 'STOPPED')

    def test_operator_veto_overrides_model(self):
        episode = Episode('cancel')
        choose(episode, 'approach_target')
        for skill in ('inspect', 'continue_local_control'):
            with self.assertRaisesRegex(ValueError, 'Cancelled'):
                choose(episode, skill)

    def test_no_retry_or_pre_recorded_fallback(self):
        client = Mock()
        client.invoke.side_effect = RuntimeError('Model unavailable')
        with self.assertRaises(RuntimeError):
            record('cycle', client)
        client.invoke.assert_called_once()

    def test_custom_goal_does_not_script_the_outcome(self):
        episode = Episode('custom', 'Review R3')
        other = Episode('custom', 'Stop')
        self.assertNotEqual(episode.observe()[0]['observation_id'], other.observe()[0]['observation_id'])
        choose(episode, 'approach_target')
        choose(episode, 'inspect')
        choose(episode, 'abort')
        self.assertEqual(episode.view, 'STOPPED')
        for goal in ('', 'x' * 161, '\nnot one line', None):
            with self.assertRaises(ValueError):
                Episode('custom', goal)

    def test_native_transport_matches_portable_export(self):
        for module in ('astra_supervisor.py', 'astra_service.py'):
            root = DOCS.parent
            self.assertEqual((root / 'sim/ausc_policy' / module).read_bytes(),
                             (root / 'demo' / module).read_bytes())
        cfg = DOCS.parent / 'configs/astra_supervisor_given_contact_v1.merge.json'
        self.assertEqual(json.loads(cfg.read_text())['astra_supervisor']['model'], MODEL)


class TestAgentServer(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.invoke.side_effect = lambda p, schema, obs, image: (
            action(obs, 'approach_target' if obs['boundary'] == 'HOME' else 'abort'), [])
        server = make_server(self.client, 0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.host = '127.0.0.1:' + str(server.server_port)
        threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True).start()
        status, page = self.request('GET', '/')
        self.assertEqual(status, 200)
        key = re.search(r'name="session" content="([^"]+)"', page).group(1)
        self.headers = {'X-Session': key, 'Content-Type': 'application/json', 'Origin': 'http://' + self.host}

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(self.host, timeout=3)
        try:
            conn.request(method, path, None if body is None else json.dumps(body), headers or {})
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()

    def test_local_requests_require_host_origin_and_session(self):
        for header in ('X-Session', 'Host', 'Origin', 'Content-Type'):
            headers = {**self.headers, header: 'other'}
            self.assertEqual(self.request('POST', '/step', dict(mission='cycle', ticket=None), headers)[0], 403)
        self.assertEqual(self.request('GET', '/../.git/config')[0], 404)
        self.assertEqual(self.request('POST', '/step', dict(mission='cycle', ticket=None, argv=[]), self.headers)[0], 400)
        self.client.invoke.assert_not_called()

    def test_instruction_then_single_use_continuation(self):
        status, raw = self.request('POST', '/step', dict(mission='custom', ticket=None, goal='先看近景'), self.headers)
        self.assertEqual(status, 200)
        body = dict(mission='custom', ticket=json.loads(raw)['ticket'])
        self.assertEqual(self.client.invoke.call_args.args[2]['goal'], '先看近景')
        status, raw = self.request('POST', '/step', body, self.headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)['step']['next_view'], 'STOPPED')
        self.assertIsNone(json.loads(raw)['ticket'])
        self.assertEqual(self.request('POST', '/step', body, self.headers)[0], 409)
        self.assertEqual(self.client.invoke.call_count, 2)

    def test_inference_error_does_not_disclose_process_output(self):
        self.client.invoke.side_effect = RuntimeError('private error detail')
        status, raw = self.request('POST', '/step', dict(mission='cycle', ticket=None), self.headers)
        self.assertEqual(status, 503)
        self.assertNotIn('private error detail', raw)
        self.client.invoke.assert_called_once()


if __name__ == '__main__':
    unittest.main()
