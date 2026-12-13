from __future__ import annotations

import threading


class RunStopped(Exception):
    """用户请求停止当前任务。"""


class ControlGate:
    """运行中暂停 / 继续 / 停止。"""

    def __init__(self) -> None:
        self._pause = threading.Event()
        self._pause.set()  # set = 运行中
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._stop.clear()
            self._pause.set()

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    def stop(self) -> None:
        self._stop.set()
        self._pause.set()  # 解除 pause 阻塞以便立刻退出

    @property
    def paused(self) -> bool:
        return not self._pause.is_set() and not self._stop.is_set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        if self._stop.is_set():
            raise RunStopped("stopped_by_user")
        while not self._pause.is_set():
            if self._stop.is_set():
                raise RunStopped("stopped_by_user")
            self._pause.wait(0.05)
