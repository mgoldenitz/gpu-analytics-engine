"""Run the GPU tests only where CuPy and an NVIDIA GPU are present.

GitHub runners have neither, so CI runs the CPU-only tests and skips the rest.
Add every new file that imports CuPy to GPU_TESTS.
"""
import pytest

GPU_TESTS = ["test_filter.py", "test_groupby.py", "test_q1.py", "test_q1_v3.py", "test_scan.py"]


def _gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # CuPy missing, or no driver or device
        return False


try:
    import cupy  # noqa: F401
    # Without CuPy these files fail to import, so they are left out of the run entirely.
    collect_ignore = []
except ImportError:
    collect_ignore = GPU_TESTS

HAS_GPU = _gpu_available()


def pytest_collection_modifyitems(config, items):
    if HAS_GPU:
        return
    skip = pytest.mark.skip(reason="needs CuPy and an NVIDIA GPU")
    for item in items:
        if item.path.name in GPU_TESTS:
            item.add_marker(skip)
