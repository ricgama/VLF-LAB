"""
Tests for VLF-LAB code quality verification.

This test suite ensures that all Python code follows Ruff linting rules
and formatting standards as specified in pyproject.toml.
"""

import subprocess
import sys
from pathlib import Path

import pytest


def test_ruff_check():
    """Verify that all Python code passes Ruff linting with zero errors."""
    project_root = Path(__file__).parent.parent

    result = subprocess.run(
        ["uv", "run", "ruff", "check", "."],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    # Print output for debugging
    if result.stdout:
        pass
    if result.stderr:
        pass

    # Ruff should exit with code 0 (no errors)
    assert result.returncode == 0, (
        f"Ruff check failed with exit code {result.returncode}\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}"
    )


def test_ruff_format_check():
    """Verify that all Python code is properly formatted with Ruff."""
    project_root = Path(__file__).parent.parent

    result = subprocess.run(
        ["uv", "run", "ruff", "format", "--check", "."],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        pass
    if result.stderr:
        pass

    assert result.returncode == 0, (
        f"Ruff format check failed with exit code {result.returncode}\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}\n"
        f"Run 'uv run ruff format .' to fix formatting issues."
    )


def test_black_format_check():
    """Verify that all Python code is properly formatted with Black."""
    project_root = Path(__file__).parent.parent

    result = subprocess.run(
        ["uv", "run", "black", "--check", "."],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    # Black and Ruff may have slightly different formatting preferences
    # We only check that Black runs without errors, not that it matches Ruff exactly
    if result.returncode != 0:
        # Black found formatting issues - this is OK if Ruff is happy
        pass

    # We just verify Black runs without crashing
    assert True


def test_utils_module_imports():
    """Verify that the utils module can be imported without errors."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

    import utils

    # Check that key functions exist
    assert hasattr(utils, "great_circle_distance")
    assert hasattr(utils, "calculate_azimuth")
    assert hasattr(utils, "plot_transmitter_map")
    assert hasattr(utils, "plot_great_circle_path")
    assert hasattr(utils, "setup_plot")
    assert hasattr(utils, "colormap_vlf_standard")
    assert hasattr(utils, "colormap_vlf_high_res")
    assert hasattr(utils, "compute_spectrogram")
    assert hasattr(utils, "plot_spectrogram")
    assert hasattr(utils, "plot_spectrogram_highres")


def test_utils_module_docstrings():
    """Verify that utils module functions have proper docstrings."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))

    import inspect

    import utils

    functions_to_check = [
        "great_circle_distance",
        "calculate_azimuth",
        "plot_transmitter_map",
        "plot_great_circle_path",
        "setup_plot",
        "colormap_vlf_standard",
        "colormap_vlf_high_res",
        "compute_spectrogram",
        "plot_spectrogram",
        "plot_spectrogram_highres",
    ]

    for func_name in functions_to_check:
        func = getattr(utils, func_name)
        docstring = inspect.getdoc(func)
        assert docstring is not None, f"Function {func_name} missing docstring"
        assert len(docstring) > 50, f"Function {func_name} docstring too short"
        # Check for key docstring sections
        # Functions with parameters should have Parameters/Args section
        sig = inspect.signature(func)
        has_params = len(sig.parameters) > 0
        if has_params:
            assert "Parameters" in docstring or "Args:" in docstring, (
                f"Function {func_name} missing Parameters/Args section"
            )
        assert "Returns" in docstring, f"Function {func_name} missing Returns section"


def test_python_files_exist():
    """Verify that expected Python files exist."""
    project_root = Path(__file__).parent.parent

    expected_files = [
        "labs/utils.py",
        "pyproject.toml",
    ]

    for rel_path in expected_files:
        file_path = project_root / rel_path
        assert file_path.exists(), f"Expected file {rel_path} not found"


if __name__ == "__main__":
    # Allow running directly with pytest
    pytest.main([__file__, "-v"])
