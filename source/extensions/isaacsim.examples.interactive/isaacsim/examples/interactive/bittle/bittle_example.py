# SPDX-FileCopyrightText: Copyright (c) 2020-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import carb
import numpy as np
import omni
import omni.appwindow  # Contains handle to keyboard
from isaacsim.examples.interactive.base_sample import BaseSample
from isaacsim.robot.policy.examples.robots.bittle import  BittleFlatTerrainPolicy


import rclpy
import threading
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

def ros_spin(node):
    rclpy.spin(node)

class CmdSubscriber(Node):
    def __init__(self):
        super().__init__('bittle_cmd_sub')
        self.subscription = self.create_subscription(
            Float64MultiArray,
            '/joy_directions',
            self.callback,
            1
        )
        self.latest_cmd = None

    def callback(self, msg):
        self.latest_cmd = msg.data


rclpy.init()
ros_node = CmdSubscriber()

spin_thread = threading.Thread(
    target=ros_spin,
    args=(ros_node,),
    daemon=True
)
spin_thread.start()

class BittleExample(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._world_settings["stage_units_in_meters"] = 1
        self._world_settings["physics_dt"] = 1.0 / 500.0
        self._world_settings["rendering_dt"] = 10.0 / 500.0
        self._base_command = [0.0, 0.0, 0.0]

        self._vx = 0
        self._vy = 0     
        self._wz = 0

        self._max_vx = .1
        self._max_vy = .1
        self._max_wz = .1

        # bindings for keyboard to command
        self._input_keyboard_mapping = {
            # forward command
            "UP": [0.1, 0.0, 0.0],
            # back command
            "DOWN": [-0.1, 0.0, 0.0],
            # left command
            "RIGHT": [0.0, -0.15, 0.0],
            # right command
            "LEFT": [0.0, 0.15, 0.0],
            # yaw command (positive)
            "N": [0.0, 0.0, 0.6],
            # yaw command (negative)
            "M": [0.0, 0.0, -0.6],
        }

    def setup_scene(self) -> None:
        self._world.scene.add_default_ground_plane(
            z_position=-.08,
            name="default_ground_plane",
            prim_path="/World/defaultGroundPlane",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.01,
        )
        self.bittle = BittleFlatTerrainPolicy(
            prim_path="/World/bittle",
            name="Bittle",
            position=np.array([0, 0, 0.0]),
        )
        timeline = omni.timeline.get_timeline_interface()
        self._event_timer_callback = timeline.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.PLAY), self._timeline_timer_callback_fn
        )

    async def setup_post_load(self) -> None:
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._sub_keyboard_event)
        self._physics_ready = False
        if not self.get_world().physics_callback_exists("physics_step"):
            self.get_world().add_physics_callback("physics_step", callback_fn=self.on_physics_step)
        await self.get_world().play_async()

    async def setup_post_reset(self) -> None:
        self._physics_ready = False
        await self._world.play_async()
        if not self.get_world().physics_callback_exists("physics_step"):
            self.get_world().add_physics_callback("physics_step", callback_fn=self.on_physics_step)

    def on_physics_step(self, step_size) -> None:
        if ros_node.latest_cmd is not None:
            lx, ly, rx, ry, up, down, left, right = ros_node.latest_cmd

            if ly >0 or up or ry >0:
                if  self._vy <= self._max_vy:
                    self._vy += 0.01    
            elif(ly <0 or down or ry <0):
                if  self._vy >= -self._max_vy:
                    self._vy -= 0.01     
            else:
                self._vy = 0     

            if lx >0 or left or rx >0:
                if  self._vx <= self._max_vx:
                    self._vx += 0.01    
            elif lx <0 or right or rx <0:
                if  self._vx >= -self._max_vx:
                    self._vx -= 0.01     
            else :
                self._vx = 0     

            self._wz =  0


            self._base_command = [self._vx, self._vy, self._wz]


        if self._physics_ready:
            self.bittle.forward(step_size, self._base_command)
        else:
            self._physics_ready = True
            self.bittle.initialize()
            self.bittle.post_reset()
            self.bittle.robot.set_joints_default_state(self.bittle.default_pos)

    def _sub_keyboard_event(self, event, *args, **kwargs) -> bool:
        """Subscriber callback to when kit is updated."""

        # when a key is pressedor released  the command is adjusted w.r.t the key-mapping
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # on pressing, the command is incremented
            if event.input.name in self._input_keyboard_mapping:
                self._base_command += np.array(self._input_keyboard_mapping[event.input.name])

        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            # on release, the command is decremented
            if event.input.name in self._input_keyboard_mapping:
                self._base_command -= np.array(self._input_keyboard_mapping[event.input.name])
        return True

    def _timeline_timer_callback_fn(self, event) -> None:
        if self.bittle:
            self._physics_ready = False
        if not self.get_world().physics_callback_exists("physics_step"):
            self.get_world().add_physics_callback("physics_step", callback_fn=self.on_physics_step)

    def world_cleanup(self):
        self._event_timer_callback = None
        if self._world.physics_callback_exists("physics_step"):
            self._world.remove_physics_callback("physics_step")
