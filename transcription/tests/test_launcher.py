"""The CUDA loader must see pip library paths before Python starts."""

import os
import subprocess
import sys
import sysconfig
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transcription.run_service import service_environment


class LauncherTests(unittest.TestCase):
    def test_library_paths_are_exported_and_existing_path_is_preserved(self):
        with TemporaryDirectory() as folder:
            site = Path(folder)
            paths = [site / 'nvidia' / name / 'lib' for name in ('cublas', 'cudnn')]
            for path in paths:
                path.mkdir(parents=True)
            original = {'LD_LIBRARY_PATH': '/existing', 'OTHER': 'value'}
            with patch('transcription.run_service.sysconfig.get_path', return_value=folder):
                env = service_environment(original)
            self.assertEqual(env['LD_LIBRARY_PATH'], os.pathsep.join([str(p) for p in paths] + ['/existing']))
            self.assertEqual(original['LD_LIBRARY_PATH'], '/existing')
            self.assertEqual(env['OTHER'], 'value')

    def test_cpu_install_needs_no_nvidia_packages(self):
        with TemporaryDirectory() as folder:
            with patch('transcription.run_service.sysconfig.get_path', return_value=folder):
                self.assertEqual(service_environment({'OTHER': 'value'}), {'OTHER': 'value'})

    @unittest.skipUnless((Path(sysconfig.get_path('purelib')) / 'nvidia/cublas/lib').is_dir(),
                         'Optional GPU libraries are not installed')
    def test_new_python_can_load_cuda_libraries_by_name(self):
        result = subprocess.run([sys.executable, '-c',
                                 "import ctypes; ctypes.CDLL('libcublas.so.12'); ctypes.CDLL('libcudnn.so.9')"],
                                env=service_environment(), capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
