"""Unit tests for video hardware acceleration, encoding options, and mpv launch arguments."""
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

import worker
from main import MPVController


class TestVideoAcceleration(unittest.TestCase):
    def test_has_videotoolbox_on_macos(self):
        """Verifies has_videotoolbox() detects encoder on macOS."""
        if sys.platform == "darwin":
            self.assertTrue(worker.has_videotoolbox())
        else:
            self.assertFalse(worker.has_videotoolbox())

    def test_get_h264_encode_args_macos_hardware(self):
        """Verifies VideoToolbox is selected on macOS when available and preferred."""
        with patch("worker.has_videotoolbox", return_value=True):
            args = worker.get_h264_encode_args(prefer_hardware=True, target_bitrate="4000k")
            self.assertIn("-c:v", args)
            self.assertIn("h264_videotoolbox", args)
            self.assertIn("yuv420p", args)
            self.assertIn("4000k", args)

    def test_get_h264_encode_args_fallback_or_linux(self):
        """Verifies libx264 is returned when prefer_hardware=False or on Linux."""
        with patch("worker.has_videotoolbox", return_value=False):
            args = worker.get_h264_encode_args(prefer_hardware=True)
            self.assertIn("-c:v", args)
            self.assertIn("libx264", args)

        # Force prefer_hardware=False even if videotoolbox exists
        args_sw = worker.get_h264_encode_args(prefer_hardware=False)
        self.assertIn("-c:v", args_sw)
        self.assertIn("libx264", args_sw)

    def test_mpv_launch_args_contain_hwdec(self):
        """Verifies mpv launch arguments include --hwdec=auto and respect OS display environment."""
        controller = MPVController(ipc_socket_path="/tmp/test_mpv.ipc")
        with patch.dict(os.environ, {}, clear=True), \
             patch("main.find_mpv_binary", return_value="/usr/local/bin/mpv"), \
             patch("subprocess.Popen") as mock_popen, \
             patch("time.time", return_value=1000.0):
            controller.ensure_mpv_running()
            self.assertTrue(mock_popen.called)
            cmd = mock_popen.call_args[0][0]
            env = mock_popen.call_args[1]["env"]

            self.assertIn("--hwdec=auto", cmd)
            self.assertIn("--idle=yes", cmd)

            if sys.platform == "darwin":
                # On macOS, DISPLAY=:0 should not be forcefully injected
                self.assertNotIn("DISPLAY", env)
            else:
                self.assertEqual(env.get("DISPLAY"), ":0")


if __name__ == "__main__":
    unittest.main()
