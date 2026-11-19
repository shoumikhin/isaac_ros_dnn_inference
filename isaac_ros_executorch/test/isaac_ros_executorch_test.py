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
Run small CPU programs through ExecuTorchNode in the package's launch file and check the replies.

Plain launch_testing, because isaac_ros_test imports cv2 and cv_bridge, which this package
does not need.
"""

from array import array
import os
import time
import unittest

from composition_interfaces.srv import LoadNode, UnloadNode
from isaac_ros_tensor_msgs.msg import TensorList
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import PushRosNamespace
import launch_testing
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from rclpy.parameter import Parameter
from tensor_msgs.msg import ExperimentalTensor

# Its own namespace, so that other ROS nodes on the machine cannot answer or listen.
NAMESPACE = f'/isaac_ros_executorch_test_{os.getpid()}'
DIRECTORY = os.path.dirname(os.path.realpath(__file__))
SHAPE = [2, 3]
# DLPack data type code for floating point.
FLOAT = 2
# For one test. The limit in CMakeLists.txt is above the sum of the tests.
TIMEOUT_SEC = 100.0
NO_REPLY_WAIT_SEC = 3.0


@pytest.mark.rostest
def generate_test_description():
    return LaunchDescription([
        PushRosNamespace(NAMESPACE),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(DIRECTORY, '..', 'launch', 'isaac_ros_executorch.launch.py')),
            launch_arguments={
                'model_file_path': os.path.join(DIRECTORY, 'affine.pte'),
                'input_tensor_names': '["x"]',
                'output_tensor_names': '["y"]',
            }.items()),
        launch_testing.actions.ReadyToTest(),
    ])


def make_request(frame_id, values, name='x'):
    request = TensorList(names=[name], tensors=[ExperimentalTensor(
        shape=SHAPE, dtype_code=FLOAT, dtype_bits=32, dtype_lanes=1,
        data=array('f', values).tobytes())])
    request.header.frame_id = frame_id
    request.header.stamp.sec = 1
    return request


class ExecuTorchNodeTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('executorch_node_test', namespace=NAMESPACE)
        cls.replies = []
        cls.node.create_subscription(TensorList, 'tensor_sub', cls.replies.append, 10)
        cls.publisher = cls.node.create_publisher(TensorList, 'tensor_pub', 10)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def setUp(self):
        self.end = time.time() + TIMEOUT_SEC

    def wait_for(self, what, condition):
        while not condition() and time.time() < self.end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertTrue(condition(), f'no {what} within {TIMEOUT_SEC} s')

    def call(self, service, name, request):
        client = self.node.create_client(service, f'executorch_container/_container/{name}')
        self.wait_for(f'{name} service', client.service_is_ready)
        future = client.call_async(request)
        self.wait_for(f'{name} answer', future.done)
        self.assertTrue(future.result().success, future.result().error_message)
        return future.result()

    def load(self, name):
        """Load one more node, with another program of this directory, in its own namespace."""
        loaded = self.call(LoadNode, 'load_node', LoadNode.Request(
            package_name='isaac_ros_executorch',
            plugin_name='nvidia::isaac_ros::dnn_inference::ExecuTorchNode',
            node_namespace=f'{NAMESPACE}/{name}',
            parameters=[Parameter(
                'model_file_path',
                value=os.path.join(DIRECTORY, f'{name}.pte')).to_parameter_msg()]))
        publisher = self.node.create_publisher(TensorList, f'{name}/tensor_pub', 10)
        self.wait_for(f'{name} node', publisher.get_subscription_count)
        return loaded.unique_id, publisher

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)

    def reply_to(self, frame_id):
        return next((r for r in self.replies if r.header.frame_id == frame_id), None)

    def check_reply(self, frame_id, x):
        # The node may still be loading the program, so keep sending until it answers.
        request = make_request(frame_id, x)
        while self.reply_to(frame_id) is None and time.time() < self.end:
            self.publisher.publish(request)
            rclpy.spin_once(self.node, timeout_sec=0.5)
        reply = self.reply_to(frame_id)
        self.assertIsNotNone(reply, f'no reply to {frame_id} within {TIMEOUT_SEC} s')
        self.assertEqual(reply.header, request.header)
        self.assertEqual(list(reply.names), ['y'])
        tensor = reply.tensors[0]
        self.assertEqual(list(tensor.shape), SHAPE)
        self.assertEqual((tensor.dtype_code, tensor.dtype_bits), (FLOAT, 32))
        y = array('f')
        y.frombytes(bytes(tensor.data))
        self.assertEqual(list(y), [2 * v + 1 for v in x])

    def check_skip(self, request):
        frame_id = request.header.frame_id
        self.check_reply(f'before_{frame_id}', [i - 2.5 for i in range(6)])
        self.publisher.publish(request)
        self.spin(NO_REPLY_WAIT_SEC)
        self.assertIsNone(self.reply_to(frame_id))
        self.check_reply(f'after_{frame_id}', [0.5 * i for i in range(6)])

    def test_skips_a_message_without_data(self):
        self.check_skip(make_request('no_data', []))

    def test_skips_a_message_without_its_input(self):
        self.check_skip(make_request('wrong_name', [0.0] * 6, name='other'))

    def test_skips_an_output_outside_the_reply(self, proc_output):
        replies = []
        self.node.create_subscription(TensorList, 'identity/tensor_sub', replies.append, 10)
        _, publisher = self.load('identity')
        publisher.publish(make_request('identity', [1.0] * 6, name='input_tensor'))
        proc_output.assertWaitFor(
            'output 0 is not in the reply', timeout=self.end - time.time())
        self.spin(NO_REPLY_WAIT_SEC)
        self.assertFalse(replies)

    def test_unload_during_a_frame(self):
        unique_id, publisher = self.load('slow')
        replies = []
        self.node.create_subscription(TensorList, 'slow/tensor_sub', replies.append, 10)
        request = make_request('slow', [0.0] * 6, name='input_tensor')
        # A reply shows that both nodes are connected, so the next frame starts at once.
        publisher.publish(request)
        self.wait_for('reply to the first frame', lambda: replies)
        replies.clear()
        publisher.publish(request)
        self.spin(0.5)
        self.assertFalse(replies, 'the frame ended before the unload')
        self.call(UnloadNode, 'unload_node', UnloadNode.Request(unique_id=unique_id))
        self.wait_for('reply to the running frame', lambda: replies)
        self.check_reply('after_unload', [-1.0 * i for i in range(6)])


@launch_testing.post_shutdown_test()
class ExecuTorchContainerTest(unittest.TestCase):

    def test_exit_code(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info)
