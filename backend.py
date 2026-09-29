"""
Hardware backend detection and diagnostic probe for Karaoke AI vocal separation.
Supports Apple Silicon (CoreML/MPS), NVIDIA (CUDA), and CPU fallback.
"""
import os
import sys
import platform
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("karaoke.backend")


def probe_backend() -> Dict[str, Any]:
    """
    Probes system architecture, PyTorch accelerators, and ONNX Runtime providers.
    Distinguishes available execution providers from the detected target.
    """
    system = platform.system()
    machine = platform.machine()

    torch_mps = False
    torch_cuda = False
    try:
        import torch
        torch_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        torch_cuda = bool(torch.cuda.is_available())
    except Exception as e:
        logger.debug(f"PyTorch probe error: {e}")

    onnx_providers: List[str] = []
    try:
        import onnxruntime as ort
        onnx_providers = list(ort.get_available_providers())
    except Exception as e:
        logger.debug(f"ONNX Runtime probe error: {e}")

    # Determine detected / available separator backend
    detected_backend = "CPU"
    if "CoreMLExecutionProvider" in onnx_providers and system == "Darwin" and machine == "arm64":
        detected_backend = "CoreML"
    elif "CUDAExecutionProvider" in onnx_providers and (torch_cuda or system == "Linux"):
        detected_backend = "CUDA"
    elif "DirectMLExecutionProvider" in onnx_providers:
        detected_backend = "DirectML"

    # Human-readable hardware description label
    if detected_backend == "CoreML":
        device_label = f"Apple Silicon ({machine}) • CoreML / MPS Accelerated"
    elif detected_backend == "CUDA":
        device_label = f"NVIDIA GPU ({machine}) • CUDA Accelerated"
    else:
        device_label = f"CPU Mode ({machine})"

    return {
        "system": system,
        "machine": machine,
        "torch_mps_available": torch_mps,
        "torch_cuda_available": torch_cuda,
        "onnx_providers": onnx_providers,
        "detected_backend": detected_backend,
        "device_label": device_label,
        "accelerated": detected_backend in ("CoreML", "CUDA", "DirectML"),
    }


def get_used_backend(separator_instance=None) -> str:
    """
    Returns the execution backend actually configured or used by the separator instance.
    Distinguishes active provider from available providers.
    """
    if separator_instance is not None:
        try:
            # 1. Check model instance onnx_execution_provider
            model_inst = getattr(separator_instance, "model_instance", None)
            if model_inst:
                providers = getattr(model_inst, "onnx_execution_provider", None)
                if providers:
                    if "CoreMLExecutionProvider" in providers:
                        return "CoreML"
                    if "CUDAExecutionProvider" in providers:
                        return "CUDA"
                    if "CPUExecutionProvider" in providers:
                        return "CPU"

            # 2. Check separator top-level onnx_execution_provider
            sep_providers = getattr(separator_instance, "onnx_execution_provider", None)
            if sep_providers:
                if "CoreMLExecutionProvider" in sep_providers:
                    return "CoreML"
                if "CUDAExecutionProvider" in sep_providers:
                    return "CUDA"
                if "CPUExecutionProvider" in sep_providers:
                    return "CPU"
        except Exception as e:
            logger.debug(f"Error inspecting separator instance providers: {e}")

    # Fallback to probe
    return probe_backend()["detected_backend"]
