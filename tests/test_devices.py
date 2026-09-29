"""Unit tests for audio device discovery and capture command construction."""
import sys
import unittest
from unittest.mock import patch, MagicMock

import devices
from config import AppConfig


SAMPLE_FFMPEG_AVFOUNDATION_STDERR = """
[AVFoundation indev @ 0xa20c20140] AVFoundation video devices:
[AVFoundation indev @ 0xa20c20140] [0] FaceTime HD Camera
[AVFoundation indev @ 0xa20c20140] [1] Capture screen 0
[AVFoundation indev @ 0xa20c20140] AVFoundation audio devices:
[AVFoundation indev @ 0xa20c20140] [0] Built-in Microphone
[AVFoundation indev @ 0xa20c20140] [1] External USB Mic
[in#0 @ 0xa20c20000] Error opening input: Input/output error
"""

SAMPLE_PACTL_SOURCES = """
Source #1
	State: RUNNING
	Name: alsa_input.pci-0000_00_1f.3.analog-stereo
	Description: Built-in Audio Analog Stereo
	Monitor of Sink: n/a
"""


class TestDevices(unittest.TestCase):
    def test_avfoundation_parser(self):
        """Verifies parsing representative FFmpeg stderr for AVFoundation audio devices."""
        devs = devices._avfoundation_sources(SAMPLE_FFMPEG_AVFOUNDATION_STDERR)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["id"], "0")
        self.assertEqual(devs[0]["name"], "Built-in Microphone")
        self.assertEqual(devs[0]["backend"], "avfoundation")
        self.assertTrue(devs[0]["is_default"])

        self.assertEqual(devs[1]["id"], "1")
        self.assertEqual(devs[1]["name"], "External USB Mic")
        self.assertFalse(devs[1]["is_default"])

    def test_capture_command_avfoundation_default(self):
        """Verifies AVFoundation capture command construction with default mic."""
        cmd = devices.capture_command("", backend="avfoundation", sample_rate=16000, channels=1)
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn("-f", cmd)
        self.assertIn("avfoundation", cmd)
        self.assertIn(":default", cmd)
        self.assertNotIn("-fragment_size", cmd)

    def test_capture_command_avfoundation_explicit(self):
        """Verifies AVFoundation capture command construction with explicit device id."""
        cmd = devices.capture_command("1", backend="avfoundation", sample_rate=16000, channels=1)
        self.assertIn("avfoundation", cmd)
        self.assertIn(":1", cmd)
        self.assertNotIn("-fragment_size", cmd)

        cmd_colon = devices.capture_command(":2", backend="avfoundation", sample_rate=16000, channels=1)
        self.assertIn(":2", cmd_colon)

    def test_capture_command_pulse_regression(self):
        """Verifies PulseAudio capture command retains -fragment_size 1024."""
        cmd = devices.capture_command("my_source", backend="pulse", sample_rate=16000, channels=1)
        self.assertIn("-fragment_size", cmd)
        self.assertIn("1024", cmd)
        self.assertIn("pulse", cmd)
        self.assertIn("my_source", cmd)

    def test_capture_command_alsa_regression(self):
        """Verifies ALSA capture command retains -fragment_size 1024."""
        cmd = devices.capture_command("hw:0,0", backend="alsa", sample_rate=16000, channels=1)
        self.assertIn("-fragment_size", cmd)
        self.assertIn("1024", cmd)
        self.assertIn("alsa", cmd)
        self.assertIn("hw:0,0", cmd)

    def test_persisted_linux_settings_reset_on_macos(self):
        """Verifies loading persisted Linux pulse/alsa settings on macOS resets to avfoundation default."""
        import tempfile
        from pathlib import Path
        with tempfile.NamedTemporaryFile("w+", suffix=".json") as tmp:
            tmp.write('{"audio_input_backend": "pulse", "audio_input_device": "alsa_input.pci-123"}')
            tmp.flush()

            with patch("sys.platform", "darwin"):
                cfg = AppConfig(Path(tmp.name))
                self.assertEqual(cfg.get("audio_input_backend"), "avfoundation")
                self.assertEqual(cfg.get("audio_input_device"), "")


if __name__ == "__main__":
    unittest.main()
