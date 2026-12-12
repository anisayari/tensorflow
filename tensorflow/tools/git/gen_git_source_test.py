#!/usr/bin/env python
# Copyright 2016 The TensorFlow Authors. All Rights Reserved.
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
"""Offline tests for the standalone C++ git version generator."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import gen_git_source


class VersionTest(unittest.TestCase):

  def setUp(self):
    root = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, root)
    self.dest = os.path.join(root, "version.cc")
    self.spec = os.path.join(root, "spec.json")
    self.head = os.path.join(root, "head")

  def read_source(self):
    with open(self.dest, "rb") as source:
      return source.read()

  def test_cli_build_without_git(self):
    with open(self.spec, "w") as spec:
      json.dump({"git": False}, spec)
    script = os.path.join(os.path.dirname(__file__), "gen_git_source.py")
    subprocess.check_call([sys.executable, script, "--generate", self.spec,
                           self.head, "unused", self.dest])
    self.assertIn(b'tf_git_version() {return "unknown";}', self.read_source())

  def test_raw_generation_preserves_tag_bytes(self):
    self.addCleanup(setattr, subprocess, "check_output", subprocess.check_output)
    subprocess.check_output = lambda command: b"v1.6.0-42-gabc1234\n"
    gen_git_source.raw_generate(self.dest)
    self.assertIn(b'return "v1.6.0-42-gabc1234";', self.read_source())

  def test_missing_git_executable(self):
    def missing(command):
      del command
      raise OSError("git is not installed")
    self.addCleanup(setattr, subprocess, "check_output", subprocess.check_output)
    subprocess.check_output = missing
    gen_git_source.raw_generate(self.dest)
    self.assertIn(b'return "unknown";', self.read_source())

  def test_invalid_multiline_or_quoted_versions_use_the_fallback(self):
    for value in (b'bad"version', b"bad\nversion", b"bad\x00version"):
      gen_git_source.write_version_info(self.dest, value)
      self.assertIn(b'return "git_version_is_invalid";', self.read_source())

  def test_configure_rejects_an_existing_file_without_touching_it(self):
    with open(self.dest, "w") as output:
      output.write("untouched")
    with self.assertRaises(RuntimeError):
      gen_git_source.configure(os.path.dirname(self.dest), self.dest)
    self.assertEqual(self.read_source(), b"untouched")

  def test_changed_branch_leaves_previous_output_intact(self):
    gen_git_source.write_version_info(self.dest, b"existing")
    with open(self.spec, "w") as spec:
      json.dump({"git": True, "branch": "refs/heads/old"}, spec)
    with open(self.head, "w") as head:
      head.write("ref: refs/heads/new\n")
    with self.assertRaises(RuntimeError):
      gen_git_source.generate([self.spec, self.head, "unused", self.dest])
    self.assertIn(b'return "existing";', self.read_source())


if __name__ == "__main__":
  unittest.main()
