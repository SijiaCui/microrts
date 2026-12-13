import os
import shutil
import subprocess
from typing import Callable


class PLAPVecVideoRecorder:
    """
    Lightweight video recorder wrapper without stable-baselines3 or gym monitoring.
    Requires ffmpeg (and optional pillow for env.render(mode='rgb_array')).
    """

    def __init__(
        self,
        venv,
        video_folder: str,
        record_video_trigger: Callable[[int], bool],
        video_length: int = 200,
        name_prefix: str = "",
    ):
        self.venv = venv
        self.env = venv
        self.metadata = getattr(venv, "metadata", {})
        self.record_video_trigger = record_video_trigger
        self.video_folder = os.path.abspath(video_folder)
        os.makedirs(self.video_folder, exist_ok=True)
        self.name_prefix = name_prefix
        self.record_id = 0
        self.step_id = 0
        self.video_length = video_length
        self.recording = False
        self.recorded_frames = 0
        self._proc = None
        self._video_path = None

    def __getattr__(self, name):
        return getattr(self.venv, name)

    def _capture_frame(self) -> None:
        frame = self.env.render(mode="rgb_array")
        if frame is None:
            return
        if self._proc is None:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError("ffmpeg is required for --record_video")
            h, w, _ = frame.shape
            fps = int(self.metadata.get("video.frames_per_second", 30))
            self._proc = subprocess.Popen(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-s",
                    f"{w}x{h}",
                    "-pix_fmt",
                    "rgb24",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    self._video_path,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if self._proc.stdin is not None:
            self._proc.stdin.write(frame.tobytes())

    def reset(self):
        obs = self.venv.reset()
        self.record_id += 1
        self.step_id = 0
        if self._video_enabled():
            self.start_video_recorder()
        else:
            self.close_video_recorder()
        return obs

    def start_video_recorder(self) -> None:
        self.close_video_recorder()
        if self.name_prefix == "":
            video_name = f"record-{self.record_id}-step-{self.step_id}-to-{self.step_id + self.video_length}.mp4"
        else:
            video_name = f"{self.name_prefix}-record-{self.record_id}-step-{self.step_id}-to-{self.step_id + self.video_length}.mp4"
        self._video_path = os.path.join(self.video_folder, video_name)
        self.recording = True
        self._capture_frame()
        self.recorded_frames = 1

    def _video_enabled(self) -> bool:
        return self.record_video_trigger(self.step_id)

    def step_async(self, actions):
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        self.step_id += 1
        if self.recording:
            self._capture_frame()
            self.recorded_frames += 1
            if self.recorded_frames > self.video_length:
                print(f"Saving video to {self._video_path}")
                self.close_video_recorder()

        if not self.recording and self._video_enabled():
            self.start_video_recorder()

        return obs, rews, dones, infos

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def close_video_recorder(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
        self.recording = False
        self.recorded_frames = 1

    def close(self) -> None:
        self.close_video_recorder()
        self.venv.close()

    def __del__(self):
        try:
            self.close_video_recorder()
        except Exception:
            pass
