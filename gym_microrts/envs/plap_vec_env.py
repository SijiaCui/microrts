import json
import os
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET

import gymnasium as gym
import jpype
import jpype.imports
import numpy as np
from jpype.imports import registerDomain
from jpype.types import JArray, JInt

import gym_microrts

MICRORTS_PATH = os.path.join(gym_microrts.__path__[0], "microrts")

BOT_JARS = [
    "lib/bots/Coac.jar",
    "lib/bots/Droplet.jar",
    "lib/bots/GRojoA3N.jar",
    "lib/bots/Izanagi.jar",
    "lib/bots/MixedBot.jar",
    "lib/bots/TiamatBot.jar",
    "lib/bots/UMSBot.jar",
    "lib/bots/mayariBot.jar",
]

MICRORTS_MAC_OS_RENDER_MESSAGE = """
gym-microrts render is not available on MacOS. See https://github.com/jpype-project/jpype/issues/906

It is however possible to record the videos via `env.render(mode='rgb_array')`.
"""


def _ensure_java_home():
    if os.environ.get("JAVA_HOME") or sys.platform != "darwin":
        return
    try:
        subprocess.run(
            ["/usr/libexec/java_home"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    for candidate in (
        "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
        "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home",
        "/opt/homebrew/opt/openjdk@11/libexec/openjdk.jdk/Contents/Home",
        "/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk@11/libexec/openjdk.jdk/Contents/Home",
        "/usr/local/opt/openjdk/libexec/openjdk.jdk/Contents/Home",
    ):
        if os.path.isdir(candidate):
            os.environ["JAVA_HOME"] = candidate
            return


def _start_jvm(autobuild, jvm_args):
    """Build microrts.jar if asked or missing, then start the JVM (once per process)."""
    if jpype.isJVMStarted():
        return
    jar_path = os.path.join(MICRORTS_PATH, "microrts.jar")
    if autobuild or not os.path.exists(jar_path):
        print(f"building {jar_path}...")
        root_dir = os.path.dirname(gym_microrts.__path__[0])
        subprocess.run(["bash", "build.sh"], cwd=root_dir, check=True)
    _ensure_java_home()
    registerDomain("ts", alias="tests")
    registerDomain("ai")
    registerDomain("rts")
    for jar in ["microrts.jar"] + BOT_JARS:
        jpype.addClassPath(os.path.join(MICRORTS_PATH, jar))
    jpype.startJVM(*jvm_args, convertStrings=False)


def _map_size(map_path):
    root = ET.parse(os.path.join(MICRORTS_PATH, map_path)).getroot()
    return int(root.get("height")), int(root.get("width"))


def _reward_functions():
    from ai.reward import (
        AttackRewardFunction,
        ProduceBuildingRewardFunction,
        ProduceCombatUnitRewardFunction,
        ProduceWorkerRewardFunction,
        ResourceGatherRewardFunction,
        RewardFunctionInterface,
        WinLossRewardFunction,
    )

    return JArray(RewardFunctionInterface)(
        [
            WinLossRewardFunction(),
            ResourceGatherRewardFunction(),
            ProduceWorkerRewardFunction(),
            ProduceBuildingRewardFunction(),
            AttackRewardFunction(),
            ProduceCombatUnitRewardFunction(),
        ]
    )


class MicroRTSGridModePLAPVecEnv:
    """Vectorized microRTS where Python plays: agents vs AI bots, or self-play.

    Each observation is (planes of shape [6, height, width], resources of both players).
    The planes are unit id, hp, resources, owner, unit type and current action.
    An action is one row per map cell, each of 7 values:
    [action type(6), move direction(4), harvest direction(4), return direction(4),
     produce direction(4), produce unit type(7), attack target in a 7x7 square(49)].
    Call get_action_mask() before each step.
    """

    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 150}

    def __init__(
        self,
        num_selfplay_envs,
        num_bot_envs,
        partial_obs=False,
        max_steps=2000,
        ai2s=[],
        map_paths=["maps/10x10/basesTwoWorkers10x10.xml"],
        reward_weight=np.array([0.0, 1.0, 0.0, 0.0, 0.0, 5.0]),
        autobuild=False,
        jvm_args=[],
    ):
        self.num_selfplay_envs = num_selfplay_envs
        self.num_bot_envs = num_bot_envs
        self.num_envs = num_selfplay_envs + num_bot_envs
        assert self.num_bot_envs == len(
            ai2s
        ), "for each environment, a microrts ai should be provided"
        self.partial_obs = partial_obs
        self.max_steps = max_steps
        self.ai2s = ai2s
        if len(map_paths) == 1:
            map_paths = map_paths * self.num_envs
        assert (
            len(map_paths) == self.num_envs
        ), "if multiple maps are provided, they should be provided for each environment"
        self.map_paths = map_paths
        self.reward_weight = reward_weight
        self.microrts_path = MICRORTS_PATH
        self.height, self.width = _map_size(self.map_paths[0])

        _start_jvm(autobuild, jvm_args)
        from rts.units import UnitTypeTable

        self.real_utt = UnitTypeTable()
        self.rfs = _reward_functions()
        self.start_client()

        self.action_space_dims = [6, 4, 4, 4, 4, len(self.utt["unitTypes"]), 7 * 7]
        self.action_space = gym.spaces.MultiDiscrete(
            np.array([self.action_space_dims] * self.height * self.width).flatten()
        )
        self.source_unit_idxs = np.tile(
            np.arange(self.height * self.width), (self.num_envs, 1)
        )
        self.source_unit_idxs = self.source_unit_idxs.reshape(
            (self.source_unit_idxs.shape + (1,))
        )

    def start_client(self):
        from ai.core import AI
        from ts import JNIGridnetPLAPVecClient as Client

        self.vec_client = Client(
            self.num_selfplay_envs,
            self.num_bot_envs,
            self.max_steps,
            self.rfs,
            self.microrts_path,
            self.map_paths,
            JArray(AI)([ai2(self.real_utt) for ai2 in self.ai2s]),
            self.real_utt,
            self.partial_obs,
        )
        self.render_client = (
            self.vec_client.selfPlayClients[0]
            if len(self.vec_client.selfPlayClients) > 0
            else self.vec_client.clients[0]
        )
        # get the unit type table
        self.utt = json.loads(str(self.render_client.sendUTT()))

    def reset(self):
        responses = self.vec_client.reset([0] * self.num_envs)
        obs = [np.array(ro) for ro in responses.observation]
        return list(zip(obs, np.array(responses.resources)))

    def step_async(self, actions):
        actions = actions.reshape((self.num_envs, self.width * self.height, -1))
        actions = np.concatenate(
            (self.source_unit_idxs, actions), 2
        )  # specify source unit
        # valid actions
        actions = actions[np.where(self.source_unit_mask == 1)]
        action_counts_per_env = self.source_unit_mask.sum(1)
        java_actions = [None] * len(action_counts_per_env)
        action_idx = 0
        for outer_idx, action_count in enumerate(action_counts_per_env):
            java_valid_action = [None] * action_count
            for idx in range(action_count):
                java_valid_action[idx] = JArray(JInt)(actions[action_idx])
                action_idx += 1
            java_actions[outer_idx] = JArray(JArray(JInt))(java_valid_action)
        self.actions = JArray(JArray(JArray(JInt)))(java_actions)

    def step_wait(self):
        responses = self.vec_client.gameStep(self.actions, [0] * self.num_envs)
        reward, done = np.array(responses.reward), np.array(responses.done)
        obs = [np.array(ro) for ro in responses.observation]
        infos = [{"raw_rewards": item} for item in reward]
        return (
            list(zip(obs, np.array(responses.resources))),
            reward @ self.reward_weight,
            done[:, 0],
            infos,
        )

    def step(self, ac):
        self.step_async(ac)
        return self.step_wait()

    def render(self, mode="human"):
        if mode == "human":
            self.render_client.render(False)
            # give warning on macos because the render is not available
            if sys.platform == "darwin":
                warnings.warn(MICRORTS_MAC_OS_RENDER_MESSAGE)
        elif mode == "rgb_array":
            from PIL import Image

            bytes_array = np.array(self.render_client.render(True))
            image = Image.frombytes("RGB", (640, 640), bytes_array)
            return np.array(image)[:, :, ::-1]

    def close(self):
        if jpype.isJVMStarted():
            self.vec_client.close()

    def get_action_mask(self):
        """
        :return: Mask for action types and action parameters,
        of shape [num_envs, map height * width, action types + params]
        """
        # action_mask shape: [num_envs, map height, map width, 1 + action types + params]
        action_mask = np.array(self.vec_client.getMasks(0))
        # self.source_unit_mask shape: [num_envs, map height * map width * 1]
        self.source_unit_mask = action_mask[:, :, :, 0].reshape(self.num_envs, -1)
        action_type_and_parameter_mask = action_mask[:, :, :, 1:].reshape(
            self.num_envs, self.height * self.width, -1
        )
        return action_type_and_parameter_mask


class MicroRTSBotPLAPVecEnv(MicroRTSGridModePLAPVecEnv):
    """AI bot (ai1s, blue) vs AI bot (ai2s, red). step() ignores its actions."""

    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 150}

    def __init__(
        self,
        ai1s=[],
        ai2s=[],
        partial_obs=False,
        max_steps=2000,
        map_paths=["maps/10x10/basesTwoWorkers10x10.xml"],
        reward_weight=np.array([0.0, 1.0, 0.0, 0.0, 0.0, 5.0]),
        autobuild=False,
        jvm_args=[],
    ):
        assert len(ai1s) == len(
            ai2s
        ), "for each environment, a microrts ai should be provided"
        self.ai1s = ai1s
        self.ai2s = ai2s
        self.num_envs = len(ai1s)
        self.partial_obs = partial_obs
        self.max_steps = max_steps
        self.map_paths = map_paths
        self.reward_weight = reward_weight
        self.microrts_path = MICRORTS_PATH
        self.height, self.width = _map_size(self.map_paths[0])

        _start_jvm(autobuild, jvm_args)
        from rts.units import UnitTypeTable

        self.real_utt = UnitTypeTable()
        self.rfs = _reward_functions()
        self.start_client()

    def start_client(self):
        from ai.core import AI
        from ts import JNIGridnetPLAPVecClient as Client

        self.vec_client = Client(
            self.max_steps,
            self.rfs,
            self.microrts_path,
            self.map_paths,
            JArray(AI)([ai1(self.real_utt) for ai1 in self.ai1s]),
            JArray(AI)([ai2(self.real_utt) for ai2 in self.ai2s]),
            self.real_utt,
            self.partial_obs,
        )
        self.render_client = self.vec_client.botClients[0]
        # get the unit type table
        self.utt = json.loads(str(self.render_client.sendUTT()))

    def step_async(self, actions):
        # the bots ignore the actions, but the Java client still takes an array
        self.actions = JArray(JArray(JArray(JInt)))(
            [JArray(JArray(JInt))([JArray(JInt)([1])])]
        )
