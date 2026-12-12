# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the standalone build information generator."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import gen_build_info


class BuildInfoTest(unittest.TestCase):

  def setUp(self):
    directory = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, directory)
    self.output = os.path.join(directory, "build_info.py")

  def test_values_round_trip(self):
    value = "path=a=b\n'quoted'"
    gen_build_info.write_build_info(self.output, "cuda",
                                   ["flags=" + value, "extra="])
    fields = runpy.run_path(self.output)
    self.assertTrue(fields["is_cuda_build"])
    self.assertEqual(value, fields["flags"])
    self.assertEqual("", fields["extra"])

  def test_no_extra_fields(self):
    gen_build_info.write_build_info(self.output, "cpu", None)
    self.assertFalse(runpy.run_path(self.output)["is_cuda_build"])

  def test_non_ascii_values_use_portable_source(self):
    value = u"\u00e9t\u00e9=\u661f\U0001f680\\literal"
    gen_build_info.write_build_info(self.output, "cpu", [u"label=" + value])
    with open(self.output, "rb") as module:
      module.read().decode("ascii")
    self.assertEqual(value, runpy.run_path(self.output)["label"])

  def test_unknown_configuration_preserves_the_previous_module(self):
    gen_build_info.write_build_info(self.output, "cuda", None)
    for name in ("", "cdua", "CPU"):
      with self.assertRaises(ValueError):
        gen_build_info.write_build_info(self.output, name, [])
    self.assertTrue(runpy.run_path(self.output)["is_cuda_build"])

  def test_cli_combines_repeated_options_and_checks_all_duplicates(self):
    script = os.path.join(os.path.dirname(__file__), "gen_build_info.py")
    args = [sys.executable, script,
            "--raw_generate", self.output, "--build_config", "cpu",
            "--key_value", "first=one", "--key_value", "last=two=three"]
    subprocess.check_call(args)
    fields = runpy.run_path(self.output)
    self.assertEqual(fields["first"], "one")
    self.assertEqual(fields["last"], "two=three")
    with self.assertRaises(subprocess.CalledProcessError):
      subprocess.check_output(args + ["--key_value", "first=duplicate"],
                              stderr=subprocess.STDOUT)
    self.assertEqual(runpy.run_path(self.output)["first"], "one")

  def test_invalid_assignments_leave_previous_output_intact(self):
    gen_build_info.write_build_info(self.output, "cpu", ["version=1"])
    for args in (["missing"], ["=empty"], ["class=x"], ["x\n=y"],
                 ["not valid=x"], ["is_cuda_build=1"], ["__debug__=x"],
                 ["one=a", "one=b"]):
      with self.assertRaises(ValueError):
        gen_build_info.write_build_info(self.output, "cuda", args)
    self.assertEqual("1", runpy.run_path(self.output)["version"])


if __name__ == "__main__":
  unittest.main()
