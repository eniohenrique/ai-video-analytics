import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from analyze import analyze, probe


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'mock.mp4'
        self.path.touch()
        self.metadata = {'streams': [{'type': 'video'}, {'type': 'audio'}]}

    def test_optional_engines(self):
        t = Mock(return_value=[{'text': 'Exemplo', 'start': 0, 'end': 1}])
        d = Mock(return_value=[{'label': 'example', 'confidence': .8}])
        report = analyze(self.path, whisper_model='local', yolo_weights='local',
                         probe_fn=Mock(return_value=self.metadata), transcribe_fn=t, detect_fn=d)
        self.assertEqual(report['transcription']['status'], 'completed')
        self.assertEqual(report['objects']['detections'][0]['confidence'], .8)
        t.assert_called_once()
        d.assert_called_once()

    def test_no_audio(self):
        report = analyze(self.path, whisper_model='local',
                         probe_fn=lambda _: {'streams': [{'type': 'video'}]})
        self.assertEqual(report['transcription']['status'], 'no_audio')
        self.assertEqual(report['objects']['status'], 'not_requested')

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            analyze(self.path, interval=float('nan'))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg ausente')
    def test_real_synthetic_media(self):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'color=c=blue:s=160x120:r=10', '-t', '1', '-c:v', 'mpeg4', str(self.path)], check=True)
        report = analyze(self.path)
        self.assertEqual(report['metadata']['streams'][0]['width'], 160)
        self.assertAlmostEqual(report['metadata']['duration'], 1, places=1)


if __name__ == '__main__':
    unittest.main()
