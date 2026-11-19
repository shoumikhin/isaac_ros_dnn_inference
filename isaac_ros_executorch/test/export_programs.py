#!/usr/bin/env python3
# Copyright 2026 Meta Platforms, Inc. and affiliates.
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
#
# SPDX-License-Identifier: Apache-2.0
"""
Write the CPU programs of the launch test, the .pte files next to this script.

    # with the packages from the README's step 2
    python export_programs.py
"""

from pathlib import Path

from executorch.exir import ExecutorchBackendConfig, to_edge
from executorch.exir.passes import MemoryPlanningPass
import torch


class Affine(torch.nn.Module):

    def forward(self, x):
        return 2 * x + 1


class Identity(torch.nn.Module):
    """Return the input, so that the output is not in the reply's buffer."""

    def forward(self, x):
        return x


class Slow(torch.nn.Module):
    """Take a second or more, so that the test can unload the node during a frame."""

    def forward(self, x):
        matrix = x.sum() + torch.ones(16, 1024, 1024)
        return (matrix @ matrix)[0, :2, :3]


def main():
    for name, module in (('affine', Affine()), ('identity', Identity()), ('slow', Slow())):
        exported = torch.export.export(module, (torch.zeros(2, 3),))
        program = to_edge(exported).to_executorch(ExecutorchBackendConfig(
            # The node hands message storage to the program, so inputs and outputs are not planned.
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False, alloc_graph_output=False),
        ))
        with open(Path(__file__).with_name(f'{name}.pte'), 'wb') as file:
            program.write_to_file(file)


if __name__ == '__main__':
    main()
