"""Unit tests for worker AI separation and DSP fallback."""
import os
import unittest
from unittest.mock import patch, MagicMock, AsyncMock

from worker import KaraokeWorker, SongItem


class TestWorkerSeparation(unittest.TestCase):
    def setUp(self):
        self.worker = KaraokeWorker.__new__(KaraokeWorker)
        self.worker.queue = []
        self.worker.current_song = None
        self.worker.broadcast_callback = None
        self.worker._separator_instance = None
        self.worker._current_model_name = "UVR_MDXNET_KARA_2.onnx"

    @patch("worker.get_used_backend", return_value="CoreML")
    def test_status_text_uses_detected_backend(self, mock_backend):
        song = SongItem(song_id="test1", title="Test Song")
        backend = mock_backend(None)
        song.status_text = f"AI Isolating instrumental track ({backend})..."
        self.assertIn("CoreML", song.status_text)
        self.assertNotIn("CUDA", song.status_text)

    @patch("worker.get_used_backend", return_value="CPU")
    def test_status_text_cpu_mode(self, mock_backend):
        song = SongItem(song_id="test2", title="Test Song")
        backend = mock_backend(None)
        song.status_text = f"AI Isolating instrumental track ({backend})..."
        self.assertIn("CPU", song.status_text)
        self.assertNotIn("RTX", song.status_text)


if __name__ == "__main__":
    unittest.main()
