from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from desk_harness.adapters.embodiment.factory import build_embodiment
from desk_harness.adapters.model.factory import build_model
from desk_harness.config_loader import load_run_config
from desk_harness.console.bus import EventBus
from desk_harness.console.control import ControlGate, RunStopped
from desk_harness.console.display import to_display_event
from desk_harness.console.frames import ControlledModel, FrameStore, LiveEmbodiment
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog


@dataclass
class RunState:
    busy: bool = False
    paused: bool = False
    instruction: str | None = None
    provider: str | None = None
    task: str | None = None
    seed: int | None = None
    mode: str = "harness"
    log_path: str | None = None
    success: bool | None = None
    error: str | None = None
    started_at: float | None = None
    finished_at: float | None = None


class ConsoleRunner:
    def __init__(self, bus: EventBus, *, config_path: Path | None = None):
        self.bus = bus
        self.config_path = config_path
        self.state = RunState()
        self.frames = FrameStore(max_side=640, quality=68, min_interval_s=1 / 30)
        self.gate = ControlGate()
        self._lock = threading.Lock()
        # Serialize MuJoCo observe/step/close across run + preview (never nest under _lock).
        self._sim_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._run_gen = 0
        self._preview_emb: Any = None
        self._preview_gen = 0
        self._preview_task: str | None = None
        self._preview_seed: int | None = None
        self._preview_loading = False
        self._preview_error: str | None = None
        self._preview_instruction: str | None = None
        # Persistent desk after a run — next instruction continues without reset.
        self._session_emb: Any = None
        self._session_task: str | None = None
        self._session_seed: int | None = None
        # Prior turns on the same desk (instruction + outcome) for model context.
        self._session_history: list[dict[str, Any]] = []

    def _safe_close(self, emb: Any) -> None:
        """MuJoCo close can block — never under self._lock; never wedge API on sim_lock."""
        if emb is None:
            return

        def _do() -> None:
            held = False
            try:
                held = self._sim_lock.acquire(timeout=1.0)
                emb.close()
            except Exception:  # noqa: BLE001
                pass
            finally:
                if held:
                    try:
                        self._sim_lock.release()
                    except RuntimeError:
                        pass

        t = threading.Thread(target=_do, daemon=True, name="desk-harness-emb-close")
        t.start()
        t.join(timeout=2.5)

    def status(self) -> dict[str, Any]:
        # Keep this path lock-only + cheap; never close/get_obs under the lock.
        with self._lock:
            self._reap_dead_run_locked()
            s = self.state
            return {
                "busy": s.busy,
                "paused": s.paused or (s.busy and self.gate.paused),
                "instruction": s.instruction,
                "provider": s.provider,
                "task": s.task,
                "seed": s.seed,
                "mode": s.mode,
                "log_path": s.log_path,
                "success": s.success,
                "error": s.error,
                "started_at": s.started_at,
                "finished_at": s.finished_at,
                "cameras": self.frames.cameras(),
                "preview_task": self._preview_task,
                "preview_seed": self._preview_seed,
                "preview_loading": self._preview_loading,
                "preview_error": self._preview_error,
                "preview_instruction": self._preview_instruction,
                "session_live": self._session_emb is not None,
                "session_task": self._session_task,
                "session_seed": self._session_seed,
                "session_history_len": len(self._session_history),
            }

    def list_tasks(self) -> list[str]:
        try:
            from lerobot_env_so101.tasks.base import discover

            return sorted(discover())
        except Exception:  # noqa: BLE001
            return [
                "place_red_in_plate",
                "place_blue_in_plate",
                "place_green_in_plate",
                "place_yellow_in_plate",
                "stack_red_on_blue",
                "stack_blue_on_red",
                "stack_yellow_on_blue",
                "stack_green_on_yellow",
            ]

    def set_preview(
        self,
        task: str | None,
        seed: int = 0,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Idle 时加载任务场景到右侧相机；切换 task/seed 立即换景（会结束当前会话）。"""
        # Config I/O outside lock — never nest status()/close() under this Lock (not RLock).
        cfg = load_run_config(self.config_path)
        task_id = (task or "").strip() or str(cfg["run"].get("task") or "place_red_in_plate")
        seed_i = int(seed)

        refresh_emb = None
        stale: list[Any] = []
        start_loader = False
        gen = 0
        with self._lock:
            self._reap_dead_run_locked()
            if self.state.busy and not force:
                raise RuntimeError("任务运行中，无法切换场景预览")
            # 会话中且 task/seed 相同：只刷一帧，不复位世界（force 则重建）
            if (
                not force
                and self._session_emb is not None
                and self._session_task == task_id
                and self._session_seed == seed_i
            ):
                refresh_emb = self._session_emb
                self._preview_task = task_id
                self._preview_seed = seed_i
            elif (
                not force
                and self._preview_emb is not None
                and self._preview_task == task_id
                and self._preview_seed == seed_i
                and not self._preview_loading
                and self._session_emb is None
            ):
                refresh_emb = self._preview_emb
            else:
                stale.append(self._detach_session_locked())
                stale.append(self._detach_preview_locked())
                self._preview_gen += 1
                gen = self._preview_gen
                self._preview_task = task_id
                self._preview_seed = seed_i
                self._preview_loading = True
                self._preview_error = None
                start_loader = True

        for emb in stale:
            self._safe_close(emb)
        if start_loader:
            threading.Thread(
                target=self._load_preview,
                kwargs={"task": task_id, "seed": seed_i, "gen": gen},
                daemon=True,
                name="desk-harness-preview",
            ).start()
            return self.status()

        # MuJoCo get_obs NEVER under _lock — otherwise /api/status freezes.
        if refresh_emb is not None:
            try:
                LiveEmbodiment(refresh_emb, self.frames, sim_lock=self._sim_lock).get_obs()
            except Exception:  # noqa: BLE001
                pass
        return self.status()

    def _detach_preview_locked(self) -> Any:
        emb = self._preview_emb
        self._preview_emb = None
        self._preview_instruction = None
        return emb

    def _detach_session_locked(self) -> Any:
        emb = self._session_emb
        self._session_emb = None
        self._session_task = None
        self._session_seed = None
        self._session_history = []
        return emb

    def _live(self, emb: Any, *, gate: Any | None = None) -> LiveEmbodiment:
        return LiveEmbodiment(emb, self.frames, gate=gate, sim_lock=self._sim_lock)

    def close_preview(self) -> None:
        with self._lock:
            self._preview_gen += 1
            self._preview_loading = False
            emb = self._detach_preview_locked()
        self._safe_close(emb)

    def _reap_dead_run_locked(self) -> None:
        """If busy but worker thread is gone, clear stuck busy so UI can reset."""
        if not self.state.busy:
            return
        t = self._thread
        if t is not None and t.is_alive():
            return
        self.state.busy = False
        self.state.paused = False
        self.gate.reset()

    def _join_worker(self, timeout: float = 2.0) -> None:
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)

    def reset_session(
        self,
        *,
        force: bool = True,
        task: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """显式重置桌面：关闭会话并强制重新加载初始布局（刷新页面也应走这里）。"""
        stale: list[Any] = []
        with self._lock:
            self._reap_dead_run_locked()
            if self.state.busy:
                if force:
                    self.gate.stop()
                    self.state.busy = False
                    self.state.paused = False
                else:
                    raise RuntimeError("任务运行中，无法重置场景")
            task_id = (
                (task or "").strip()
                or self.state.task
                or self._session_task
                or self._preview_task
                or "place_red_in_plate"
            )
            if seed is not None:
                seed_i = int(seed)
            elif self.state.seed is not None:
                seed_i = int(self.state.seed)
            elif self._session_seed is not None:
                seed_i = int(self._session_seed)
            else:
                seed_i = int(self._preview_seed or 0)
            # Invalidate in-flight preview loads; detach envs under lock only.
            # _detach_session_locked also clears _session_history.
            self._preview_gen += 1
            self._preview_loading = False
            stale.append(self._detach_session_locked())
            stale.append(self._detach_preview_locked())
            self.state.success = None
            self.state.error = None
            self.state.finished_at = None
            self.state.instruction = None
            self.state.task = task_id
            self.state.seed = seed_i
        # Stopped worker may still own MuJoCo briefly — wait outside the lock.
        self._join_worker(2.0)
        for emb in stale:
            self._safe_close(emb)
        self.frames.clear()
        self.bus.clear()
        self.gate.reset()
        self._publish_raw(
            {
                "ts": time.time(),
                "kind": "console.status",
                "title": "场景已重置",
                "body": "会话结束，桌面恢复为任务初始布局",
            }
        )
        return self.set_preview(task_id, seed_i, force=True)

    def _load_preview(self, *, task: str, seed: int, gen: int) -> None:
        emb = None
        try:
            cfg = load_run_config(self.config_path)
            run = dict(cfg["run"])
            run["task"] = task
            run["images"] = True
            emb = build_embodiment(cfg["robot"], run, cfg["root"])
            obs = emb.reset(seed=seed)
            discard = False
            with self._lock:
                if gen != self._preview_gen or self.state.busy:
                    discard = True
                else:
                    self._preview_emb = emb
                    self._preview_instruction = obs.get("instruction") or getattr(emb, "_instruction", None)
                    self._preview_loading = False
                    self._preview_error = None
                    emb = None  # ownership transferred
            if discard:
                self._safe_close(emb)
                emb = None
                return
            # 写入帧缓冲供 MJPEG（锁外）
            with self._lock:
                parked = self._preview_emb if gen == self._preview_gen else None
                instruction = self._preview_instruction
            if parked is None:
                return
            try:
                self._live(parked).get_obs()
            except Exception:  # noqa: BLE001
                pass
            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.status",
                    "title": "场景已切换",
                    "body": f"{task} · seed={seed}",
                    "meta": {
                        "task": task,
                        "seed": seed,
                        "instruction": instruction,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if gen == self._preview_gen:
                    self._preview_loading = False
                    self._preview_error = str(exc)
            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.error",
                    "message": f"场景预览失败: {exc}",
                }
            )
        finally:
            self._safe_close(emb)

    def frame_data_urls(self) -> dict[str, str]:
        return self.frames.snapshot_data_urls()

    def jpeg(self, camera: str) -> bytes | None:
        return self.frames.get_jpeg(camera)

    def wait_jpeg(self, camera: str, *, after_seq: int = 0, timeout: float = 1.0) -> tuple[bytes | None, int]:
        return self.frames.wait_jpeg(camera, after_seq=after_seq, timeout=timeout)

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if not self.state.busy:
                raise RuntimeError("当前没有运行中的任务")
            self.gate.pause()
            self.state.paused = True
        self._publish_raw(
            {
                "ts": time.time(),
                "kind": "console.status",
                "title": "已暂停",
                "body": "任务已暂停，可继续或停止",
            }
        )
        return self.status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if not self.state.busy:
                raise RuntimeError("当前没有运行中的任务")
            self.gate.resume()
            self.state.paused = False
        self._publish_raw(
            {
                "ts": time.time(),
                "kind": "console.status",
                "title": "已继续",
                "body": "任务继续执行",
            }
        )
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            busy = self.state.busy
            if busy:
                self.gate.stop()
                self.state.paused = False
        if not busy:
            return self.status()
        self._publish_raw(
            {
                "ts": time.time(),
                "kind": "console.status",
                "title": "正在停止",
                "body": "已请求停止，等待当前步骤退出",
            }
        )
        return self.status()

    def start(
        self,
        instruction: str,
        *,
        provider: str | None = None,
        task: str | None = None,
        seed: int | None = None,
        mode: str = "harness",
        max_agent_turns: int | None = None,
        preempt: bool = True,
    ) -> dict[str, Any]:
        """Start a run. If preempt=True (default), a new instruction interrupts the current one."""
        instruction = (instruction or "").strip()
        if not instruction:
            raise ValueError("指令不能为空")
        cfg = load_run_config(self.config_path)
        task_id = (task or "").strip() or str(cfg["run"].get("task") or "place_red_in_plate")
        seed_i = int(seed if seed is not None else (cfg["run"].get("seeds") or [0])[0])
        stale: list[Any] = []
        preempted = False
        with self._lock:
            self._reap_dead_run_locked()
            if self.state.busy:
                if not preempt:
                    raise RuntimeError("已有任务在运行")
                # Interrupt in-flight run so the user can always send the next instruction.
                self.gate.stop()
                self.state.busy = False
                self.state.paused = False
                preempted = True
            self._run_gen += 1
            run_gen = self._run_gen
        if preempted:
            self._join_worker(2.5)
            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.status",
                    "title": "已抢占上一轮",
                    "body": "收到新指令，停止上一任务并继续同一桌面会话",
                }
            )
        with self._lock:
            self.gate.reset()
            # 运行占用仿真：关掉预览环境，避免双开 MuJoCo（会话环境保留给本轮复用）
            self._preview_gen += 1
            self._preview_loading = False
            stale.append(self._detach_preview_locked())
            # task/seed 变更 → 结束旧会话，下一轮会新建并 reset
            if self._session_emb is not None and (
                self._session_task != task_id or self._session_seed != seed_i
            ):
                stale.append(self._detach_session_locked())
            continue_session = self._session_emb is not None
            self.state = RunState(
                busy=True,
                paused=False,
                instruction=instruction,
                mode=mode,
                task=task_id,
                seed=seed_i,
                started_at=time.time(),
            )
            self._preview_task = task_id
            self._preview_seed = seed_i
        for emb in stale:
            self._safe_close(emb)
        if not continue_session:
            self.bus.clear()
            self.frames.clear()
        self._publish_raw(
            {
                "ts": time.time(),
                "kind": "console.status",
                "title": "继续执行" if continue_session else "排队执行",
                "body": instruction,
                "meta": {
                    "task": task_id,
                    "seed": seed_i,
                    "session_continue": continue_session,
                    "preempted": preempted,
                },
            }
        )
        self._thread = threading.Thread(
            target=self._run,
            kwargs={
                "instruction": instruction,
                "provider": provider,
                "task": task_id,
                "seed": seed_i,
                "mode": mode,
                "max_agent_turns": max_agent_turns,
                "reset_env": not continue_session,
                "run_gen": run_gen,
            },
            daemon=True,
            name="desk-harness-console-run",
        )
        self._thread.start()
        return self.status()

    def _run(
        self,
        *,
        instruction: str,
        provider: str | None,
        task: str | None,
        seed: int | None,
        mode: str,
        max_agent_turns: int | None,
        reset_env: bool = True,
        run_gen: int = 0,
    ) -> None:
        embodiment: LiveEmbodiment | None = None
        raw_emb: Any = None
        log: SessionLog | None = None
        stopped = False
        keep_session = False
        try:
            cfg = load_run_config(self.config_path)
            run = dict(cfg["run"])
            root: Path = cfg["root"]
            if provider:
                from desk_harness.config_loader import load_yaml

                providers = load_yaml(root / "config" / "providers.yaml")
                provider_cfg = dict(providers["providers"][provider])
                provider_cfg["name"] = provider
                cfg["provider"] = provider_cfg
            if task:
                run["task"] = task
            if max_agent_turns is not None:
                run["max_agent_turns"] = max_agent_turns

            seed_i = int(seed if seed is not None else (run.get("seeds") or [0])[0])
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = root / run.get("log_dir", "runs") / f"console_{stamp}"
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = out_dir / f"{mode}_seed{seed_i}.jsonl"

            stale_session = None
            history_snapshot: list[dict[str, Any]] = []
            with self._lock:
                self.state.provider = cfg["provider"]["name"]
                self.state.task = run["task"]
                self.state.seed = seed_i
                self.state.log_path = str(log_path)
                history_snapshot = list(self._session_history)
                # Reuse live session world when continuing.
                if not reset_env and self._session_emb is not None:
                    raw_emb = self._session_emb
                    self._session_emb = None  # take ownership for this run
                else:
                    stale_session = self._detach_session_locked()
                    history_snapshot = []
            self._safe_close(stale_session)

            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.status",
                    "title": "环境就绪",
                    "body": (
                        f"provider={cfg['provider']['name']} · task={run['task']} · seed={seed_i}"
                        + (" · continue" if not reset_env else "")
                    ),
                    "meta": {
                        "provider": cfg["provider"]["name"],
                        "task": run["task"],
                        "seed": seed_i,
                        "log_path": str(log_path),
                        "session_continue": not reset_env,
                    },
                }
            )

            if raw_emb is None:
                raw_emb = build_embodiment(cfg["robot"], run, root)
            embodiment = self._live(raw_emb, gate=self.gate)
            model = ControlledModel(build_model(cfg["provider"]), self.gate)
            log = SessionLog(log_path, listeners=[self._on_log_event])

            result = run_episode(
                embodiment=embodiment,
                model=model,
                log=log,
                mode=mode,
                task=run["task"],
                seed=seed_i,
                max_steps=int(run.get("max_steps", 1800)),
                max_agent_turns=int(run.get("max_agent_turns", 40)),
                measure_backend=str(run.get("measure_backend", "hybrid")),
                enable_ik=bool(run.get("enable_ik", True)),
                control_hz=int(cfg["robot"].get("control_hz", 30)),
                provider_name=cfg["provider"]["name"],
                attach_images=bool(run.get("images", True)),
                perception_cfg=cfg.get("perception"),
                instruction_override=instruction,
                robot_cfg=cfg.get("robot"),
                reset_env=reset_env,
                session_history=history_snapshot or None,
            )
            try:
                embodiment.get_obs()
            except RunStopped:
                stopped = True
            except Exception:  # noqa: BLE001
                pass
            keep_session = True
            with self._lock:
                # Interactive console: prefer agent camera verify over scene GT scorer.
                if stopped:
                    self.state.success = False
                elif result.agent_believes_success is not None:
                    self.state.success = bool(result.agent_believes_success)
                else:
                    self.state.success = bool(result.success)
                self.state.finished_at = time.time()
                self.state.error = "stopped_by_user" if stopped else result.reason
        except RunStopped:
            stopped = True
            keep_session = raw_emb is not None
            with self._lock:
                self.state.success = False
                self.state.finished_at = time.time()
                self.state.error = "stopped_by_user"
            if log is not None:
                try:
                    log.emit("episode.end", success=False, reason="stopped_by_user", steps=0, turns=0)
                except Exception:  # noqa: BLE001
                    pass
            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.status",
                    "title": "已停止",
                    "body": "用户停止了任务（桌面状态保留，可继续发指令）",
                }
            )
        except Exception as exc:  # noqa: BLE001
            keep_session = raw_emb is not None
            with self._lock:
                self.state.error = str(exc)
                self.state.finished_at = time.time()
                self.state.success = False
            self._publish_raw(
                {
                    "ts": time.time(),
                    "kind": "console.error",
                    "message": str(exc),
                }
            )
        finally:
            if log is not None:
                log.close()
            preempted_out = False
            with self._lock:
                # Newer start() bumped _run_gen — do not clobber the new run's busy/session.
                if run_gen and run_gen != self._run_gen:
                    preempted_out = True
                else:
                    self.state.busy = False
                    self.state.paused = False
                    task_id = self.state.task
                    seed_i = int(self.state.seed if self.state.seed is not None else 0)
                    provider_name = self.state.provider
                    success_v = self.state.success
                    reason_v = self.state.error
                    self._session_history.append(
                        {
                            "instruction": instruction,
                            "success": success_v,
                            "reason": reason_v,
                            "error": reason_v,
                            "provider": provider_name,
                            "ts": time.time(),
                        }
                    )
                    self._session_history = self._session_history[-8:]
                    if keep_session and raw_emb is not None:
                        self._session_emb = raw_emb
                        self._session_task = task_id
                        self._session_seed = seed_i
                        raw_emb = None
                        embodiment = None
                    else:
                        self._session_emb = None
                        self._session_task = None
                        self._session_seed = None
                        self._session_history = []
            if preempted_out:
                # Hand the live desk back for the newer start()/join — never close it here.
                with self._lock:
                    self._session_history.append(
                        {
                            "instruction": instruction,
                            "success": False,
                            "reason": "preempted_by_new_instruction",
                            "error": "preempted_by_new_instruction",
                            "provider": self.state.provider,
                            "ts": time.time(),
                        }
                    )
                    self._session_history = self._session_history[-8:]
                    if raw_emb is not None and self._session_emb is None:
                        self._session_emb = raw_emb
                        raw_emb = None
                    elif raw_emb is not None and raw_emb is not self._session_emb:
                        # Newer owner already parked a different session; drop ours.
                        pass
                    else:
                        raw_emb = None
                # LiveEmbodiment is a thin wrapper — do not close (would tear down MuJoCo).
                embodiment = None
                if raw_emb is not None:
                    self._safe_close(raw_emb)
                return
            if embodiment is not None:
                try:
                    embodiment.close()
                except Exception:  # noqa: BLE001
                    pass
            elif raw_emb is not None:
                self._safe_close(raw_emb)
            # Refresh camera from parked session (post-task pose).
            with self._lock:
                parked = self._session_emb
            if parked is not None:
                try:
                    self._live(parked).get_obs()
                except Exception:  # noqa: BLE001
                    pass
            if stopped:
                self.bus.publish(
                    {
                        "channel": "event",
                        "id": f"stop-{time.time()}",
                        "ts": time.time(),
                        "type": "run_end",
                        "title": "任务已停止",
                        "success": False,
                        "body": "stopped_by_user",
                        "meta": {"success": False, "reason": "stopped_by_user", "session_live": True},
                    }
                )

    def _on_log_event(self, event: dict[str, Any]) -> None:
        display = to_display_event(event)
        if display is not None:
            self.bus.publish({"channel": "event", **display})

    def _publish_raw(self, raw: dict[str, Any]) -> None:
        display = to_display_event(raw)
        if display is not None:
            self.bus.publish({"channel": "event", **display})
