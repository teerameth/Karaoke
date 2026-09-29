"""Unit tests for hardware backend detection and status reporting."""
import sys
import unittest
from unittest.mock import patch, MagicMock

from backend import probe_backend, get_used_backend


class TestBackendDetection(unittest.TestCase):
    def test_real_probe(self):
        """Verifies real environment probe on current machine."""
        result = probe_backend()
        self.assertIn("system", result)
        self.assertIn("machine", result)
        self.assertIn("detected_backend", result)
        self.assertIn("onnx_providers", result)
        if result["system"] == "Darwin" and result["machine"] == "arm64":
            self.assertEqual(result["detected_backend"], "CoreML")
            self.assertTrue(result["accelerated"])
            self.assertIn("CoreMLExecutionProvider", result["onnx_providers"])

    def test_mocked_cuda_linux(self):
        """Verifies CUDA backend detection on Linux."""
        with patch("platform.system", return_value="Linux"), \
             patch("platform.machine", return_value="x86_64"), \
             patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
             patch("torch.cuda.is_available", return_value=True):
            result = probe_backend()
            self.assertEqual(result["detected_backend"], "CUDA")
            self.assertTrue(result["accelerated"])
            self.assertIn("CUDA Accelerated", result["device_label"])

    def test_mocked_cpu_only(self):
        """Verifies CPU fallback when no accelerator is available in providers."""
        with patch("platform.system", return_value="Darwin"), \
             patch("platform.machine", return_value="arm64"), \
             patch("onnxruntime.get_available_providers", return_value=["CPUExecutionProvider"]):
            result = probe_backend()
            self.assertEqual(result["detected_backend"], "CPU")
            self.assertFalse(result["accelerated"])
            self.assertIn("CPU Mode", result["device_label"])

    def test_mocked_coreml_macos(self):
        """Verifies CoreML backend detection on macOS Apple Silicon."""
        with patch("platform.system", return_value="Darwin"), \
             patch("platform.machine", return_value="arm64"), \
             patch("onnxruntime.get_available_providers", return_value=["CoreMLExecutionProvider", "CPUExecutionProvider"]):
            result = probe_backend()
            self.assertEqual(result["detected_backend"], "CoreML")
            self.assertTrue(result["accelerated"])
            self.assertIn("CoreML / MPS", result["device_label"])

    def test_get_used_backend_from_instance(self):
        """Verifies inspecting separator instance distinguishes active provider from system probe."""
        mock_sep = MagicMock()
        mock_sep.model_instance.onnx_execution_provider = ["CoreMLExecutionProvider"]
        self.assertEqual(get_used_backend(mock_sep), "CoreML")

        mock_sep.model_instance.onnx_execution_provider = ["CUDAExecutionProvider"]
        self.assertEqual(get_used_backend(mock_sep), "CUDA")

        mock_sep.model_instance.onnx_execution_provider = ["CPUExecutionProvider"]
        self.assertEqual(get_used_backend(mock_sep), "CPU")

    def test_unavailable_accelerator_not_advertised(self):
        """Verifies an unavailable accelerator is visible as CPU rather than falsely advertised."""
        mock_sep = MagicMock()
        mock_sep.model_instance.onnx_execution_provider = ["CPUExecutionProvider"]
        mock_sep.onnx_execution_provider = ["CPUExecutionProvider"]
        self.assertEqual(get_used_backend(mock_sep), "CPU")


if __name__ == "__main__":
    unittest.main()
