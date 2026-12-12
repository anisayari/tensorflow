#!/usr/bin/env python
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
"""Generates a Python module containing information about the build."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import argparse
import keyword
import re


def write_build_info(filename, build_config, key_value_list):
  """Writes a Python module that describes the build.

  Args:
    filename: filename to write to.
    build_config: A string that represents the config used in this build (e.g.
      "cuda").
    key_value_list: A list of "key=value" strings that will be added to the
      module as additional fields.

  Raises:
    ValueError: For an unknown build configuration, invalid assignments,
      duplicate names or reserved keys.
  """
  module_docstring = "\"\"\"Generates a Python module containing information "
  module_docstring += "about the build.\"\"\""
  if build_config not in ("cpu", "cuda"):
    raise ValueError("Expected build_config to be 'cpu' or 'cuda'.")
  build_config_bool = str(build_config == "cuda")

  key_value_pair_stmts = []
  if key_value_list:
    seen = set()
    for arg in key_value_list:
      key, separator, value = arg.partition("=")
      if (not separator or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\Z", key)
          or keyword.iskeyword(key) or key == "__debug__"):
        raise ValueError("Expected a Python identifier followed by =value.")
      if key in seen:
        raise ValueError("Duplicate build information key: %s" % key)
      seen.add(key)
      if key == "is_cuda_build":
        raise ValueError("The key \"is_cuda_build\" cannot be passed as one of "
                         "the --key_value arguments.")
      key_value_pair_stmts.append("%s = %r" % (key, value))
  key_value_pair_content = "\n".join(key_value_pair_stmts)

  contents = """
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
%s
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

is_cuda_build = %s

%s
""" % (module_docstring, build_config_bool, key_value_pair_content)
  # Only string literals can contain non-ASCII text here. Escape them before
  # opening the output so the build host's locale cannot truncate the module.
  encoded = contents.encode("ascii", "backslashreplace")
  with open(filename, "wb") as output:
    output.write(encoded)


def main():
  parser = argparse.ArgumentParser(
      description="Build info injection into the PIP package.")
  parser.add_argument(
      "--build_config", required=True,
      help="Either 'cuda' for GPU builds or 'cpu' for CPU builds.")
  parser.add_argument("--raw_generate", required=True, help="Generate build_info.py")
  parser.add_argument(
      "--key_value", nargs="*", action="append", default=[],
      help="List of key=value pairs. May be repeated.")
  args = parser.parse_args()
  try:
    fields = [pair for group in args.key_value for pair in group]
    write_build_info(args.raw_generate, args.build_config, fields)
  except ValueError as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
