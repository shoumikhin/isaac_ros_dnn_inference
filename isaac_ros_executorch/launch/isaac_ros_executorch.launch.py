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
"""Run the ExecuTorch inference node. The tensor names default to the ones Isaac ROS DOPE uses."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_file_path', description='Path to the .pte file'),
        DeclareLaunchArgument(
            'data_file_paths', default_value='[""]',
            description='A list of .ptd files; pass every one the export wrote'),
        DeclareLaunchArgument(
            'input_tensor_names', default_value='["input_tensor"]',
            description="A list of message tensor names, in the program's input order"),
        DeclareLaunchArgument(
            'output_tensor_names', default_value='["output"]',
            description="A list of reply tensor names, in the program's output order"),
        ComposableNodeContainer(
            name='executorch_container',
            namespace='',
            package='rclcpp_components',
            executable='component_container_mt',
            composable_node_descriptions=[
                ComposableNode(
                    package='isaac_ros_executorch',
                    plugin='nvidia::isaac_ros::dnn_inference::ExecuTorchNode',
                    name='executorch_node',
                    parameters=[{
                        'model_file_path': LaunchConfiguration('model_file_path'),
                        'data_file_paths': LaunchConfiguration('data_file_paths'),
                        'input_tensor_names': LaunchConfiguration('input_tensor_names'),
                        'output_tensor_names': LaunchConfiguration('output_tensor_names'),
                    }],
                ),
            ],
            output='screen',
        ),
    ])
