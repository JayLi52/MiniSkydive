"""7x24 always-on streaming runtime with:
a) No-CoT fast streaming model -> actions execute IMMEDIATELY line-by-line while tokens are still streaming.
b) Post-action low-thinking model -> strict JSON deciding `task_completed`, `should_continue`, and `next_action_plan`.
c) Shared 32K KV-cache memory (immutable system prompt + append-only timestamped screenshots/actions)
   + persistent `history.txt` & `frames/` archive.
"""
from __future__ import annotations

import asyncio
import inspect
import io
import math
import time
from typing import Any, Awaitable, Callable

from PIL import Image, ImageDraw

from ..actions.bash_tool import BashExecResult, parse_bash_directive, run_safe_bash
from ..actions import ax_probe
from ..actions.effects import (
    EFFECT_CONFIRMED,
    EFFECT_VISIBLE_CHANGE,
    LOCAL_CONFIRMED_VERBS,
    NON_ACTION_VERBS,
    assess_step_results,
    has_confirmed_gui_evidence,
    normalize_action_signature,
    step_signature,
)
from ..actions.interjections import (
    CANCEL as INTERJECT_CANCEL,
    CORRECTION as INTERJECT_CORRECTION,
    FALSE_TRIGGER as INTERJECT_FALSE_TRIGGER,
    SUPPLEMENT as INTERJECT_SUPPLEMENT,
    build_continuation_note,
    classify_interjection,
)
from ..actions.safety_policy import classify_bash_command
from ..actions.executor import (
    ActionExecutor,
    DryRunExecutor,
    MacOSExecutor,
    _catmull_rom_smooth,
    capture_macos_screen,
    capture_platform_screen,
    check_macos_permissions,
    check_platform_permissions,
    make_platform_executor,
    normalize_device_target,
)
from ..actions.parser import LineActionParser, match_instant_clear, match_instant_partial_prep, parse_action_line
from ..actions.intent import normalize_partial_key, predict_intent
from ..audio.asr import FastASR, make_asr
from ..audio.vad import StreamingVAD, make_vad
from ..config import AppConfig
from ..context.history_store import HistoryStore, frame_retention_from_config, parse_recall_directive
from ..context.memory import SharedKVCacheMemory32K
from ..context.task_memory import TaskMemoryStore
from ..llm.client import DualModeLLM, LLMRequestCancelled, UnifiedDualModeLLM
from .. import telemetry as perf
from ..trajectory import TrajectoryRecorder
from ..types import ActionCommand, ActionResult, EngineEvent, ReflectionDecision, ScreenFrame, format_ts
from .prompts import build_system_prompt
from .reflector import PostActionReflector

EventCallback = Callable[[EngineEvent], Awaitable[None] | None]
_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
_EARLY_PARTIAL_SAFE_VERBS = _OVERLAY_VERBS | frozenset({
    "say", "open_app", "open_url", "move", "click", "double_click", "scroll", "wait", "noop",
})
_FAST_OUTPUT = (
    "Emit exactly one GUI command, or stream the full sequence of screen overlay lines followed by done, "
    'or reply with `say "..."` + `done` (never output `noop` to a direct user request). No thinking or prose.'
)


class SkyDiveRuntime:
    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        llm: DualModeLLM | None = None,
        asr: FastASR | None = None,
        executor: ActionExecutor | None = None,
        history: HistoryStore | None = None,
        frame_provider: Callable[[int], ScreenFrame] | None = None,
        fresh_frame_provider: Callable[[int], ScreenFrame | Awaitable[ScreenFrame] | None] | None = None,
    ):
        self.cfg = cfg or AppConfig()
        if history is not None:
            self.history: HistoryStore = history
        elif self.cfg.context.persistent_desktop_memory:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                session_id=self.cfg.context.desktop_memory_id,
                include_legacy_sessions=True,
                frame_retention=frame_retention_from_config(self.cfg.context),
            )
        else:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                frame_retention=frame_retention_from_config(self.cfg.context),
            )
        self._owns_llm = llm is None
        self._owns_asr = asr is None
        if llm is not None:
            self.llm: DualModeLLM = llm
        elif self.cfg.llm.transport in ("ws", "ws_session"):
            from ..llm.ws_client import WsDualModeLLM
            self.llm = WsDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        else:
            self.llm = UnifiedDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        self.asr: FastASR = asr or make_asr(self.cfg.asr)
        self._custom_executor = executor is not None
        self.executor: ActionExecutor = executor or self._build_default_executor()
        self.vad: StreamingVAD = make_vad(self.cfg.vad)
        self.task_memory = TaskMemoryStore(self.history.session_dir / "task_memory.json")
        self.trajectory = TrajectoryRecorder(
            self.history.session_dir / "trajectory.jsonl",
            enabled=bool(getattr(self.cfg.agent, "trajectory_enabled", True)),
        )
        self.memory = SharedKVCacheMemory32K(build_system_prompt(self._resolved_target(), coord_space=self.cfg.agent.coord_space), self.cfg.context)
        self.memory.set_task_memory_digest_provider(lambda: self.task_memory.digest(max_chars=700))
        self.reflector = PostActionReflector(self.llm)
        self.reflector._barge_wait = self._await_barge_resume
        self._frame_provider = frame_provider
        self._fresh_frame_provider = fresh_frame_provider

        self._latest_frame: ScreenFrame | None = None
        self._initial_frame_recorded: bool = False
        self._frame_seq: int = getattr(self.history, "last_frame_seq", 0)
        if self.cfg.context.restore_recent_memory and hasattr(self.history, "build_startup_digest"):
            digest = self.history.build_startup_digest()
            if digest:
                self.memory.append_user(digest, frame=None, tag="prior_memory_digest")
                self.memory.append_assistant(
                    "Understood — prior persistent computer memory loaded.",
                    tag="prior_memory_ack",
                )
            task_digest = self.task_memory.digest(max_chars=600)
            if task_digest:
                self.memory.append_user(task_digest, frame=None, tag="long_task_memory")
                self.memory.append_assistant(
                    "Understood — long-task memory loaded.", tag="long_task_memory_ack"
                )
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()
        self._callbacks: list[EventCallback] = []

        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._server_len_checked: bool = False
        self._current_goal: str | None = None
        self._state: str = "idle"
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # set = running; cleared = soft-paused while user is speaking
        self._last_reflection: ReflectionDecision | None = None
        self._started_at = time.time()
        self._tasks_processed = 0
        self._user_request_count = 0
        self._active_watch_items: list[str] = []
        self.last_action_finished_at: float = 0.0
        self._pending_partial_text: str | None = None
        self._partial_requeue_task: asyncio.Task[Any] | None = None
        self._last_partial_key: tuple[str, float] | None = None
        self._partial_stats: dict[str, int] = {
            "started": 0, "instant": 0, "queued": 0, "skipped": 0, "deduped": 0, "acted": 0, "noop": 0,
        }
        self._early_instant_history: set[str] = set()
        self._last_visual_seq_seen: int = -1
        self._live_stream_notes: list[str] = []
        self._live_stream_frames: list[ScreenFrame] = []
        self._live_stream_event = asyncio.Event()
        self._live_speech_event = asyncio.Event()
        self._barge_paused: bool = False
        self._barge_resume_ev: asyncio.Event | None = None
        self._barge_epoch: int = 0
        self._turn_ctx: dict[str, Any] = {}
        self._active_plan: str = ""

    @property
    def session_id(self) -> str:
        return self.history.session_id

    def _llm_is_remote(self) -> bool:
        """Whether the model server is remote: explicit `llm.deployment` wins, URL guess only for 'auto'."""
        cfg = getattr(self.llm, "cfg", None)
        dep = str(getattr(cfg, "deployment", "auto") or "auto").strip().lower()
        if dep in ("local", "private", "localhost", "loopback"):
            return False
        if dep in ("remote", "cloud", "public", "wan"):
            return True
        llm_url = str(getattr(cfg, "base_url", "") or "")
        return bool(llm_url) and not llm_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))

    def _should_prune_old_images(self) -> bool:
        """Prune old inline screenshots only on remote servers without WS image cache / dedup proxy."""
        return (
            self._llm_is_remote()
            and not getattr(self.llm, "_supports_image_cache", False)
            and not getattr(self.llm, "_dedup_enabled", False)
        )

    @property
    def is_idle(self) -> bool:
        return self._state == "idle" and (self._active_task is None or self._active_task.done())

    @staticmethod
    def _annotate_pointer_marker(
        frame: ScreenFrame | None,
        step_results: list[ActionResult],
        *,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
        """Draw a crisp red crosshair at the last pointer target and mirror desktop overlay ink strokes
        so closed-loop verification sees `OverlayPanel` drawings excluded from ScreenCaptureKit."""
        if frame is None:
            return None, None
        pt: tuple[int, int] | None = None
        for r in reversed(step_results):
            v = r.command.verb.lower()
            a = r.command.args
            if v in ("click", "double_click", "right_click", "move", "scroll") and "x" in a and "y" in a:
                pt = (int(a["x"]), int(a["y"]))
                break
            if v == "drag" and "x2" in a and "y2" in a:
                pt = (int(a["x2"]), int(a["y2"]))
                break
        ink_cmds = [r.command for r in step_results if r.ok and r.command.verb.lower() in ("circle", "ellipse", "stroke")]
        if pt is None and not ink_cmds:
            return frame, None
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
                im = raw_im.convert("RGB")
                w, h = im.size
                draw = ImageDraw.Draw(im)

                def _map_xy(x: float, y: float) -> tuple[float, float]:
                    if coord_space == "pixel":
                        return (max(0.0, min(float(w - 1), float(x))), max(0.0, min(float(h - 1), float(y))))
                    return (
                        max(0.0, min(1000.0, float(x))) / 1000.0 * max(1, w - 1),
                        max(0.0, min(1000.0, float(y))) / 1000.0 * max(1, h - 1),
                    )

                for cmd in ink_cmds:
                    cv = cmd.verb.lower()
                    ca = cmd.args
                    if cv == "circle":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["r"]), float(ca["cy"]))
                        rad_f = max(2.0, abs(rx_f - cx_f))
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = [(cx_f + rad_f * math.cos(2.0 * math.pi * i / segs), cy_f + rad_f * math.sin(2.0 * math.pi * i / segs)) for i in range(segs + 1)]
                        draw.line(pts, fill=(252, 199, 46), width=5)
                    elif cv == "ellipse":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["rx"]), float(ca["cy"]))
                        _, ry_f = _map_xy(float(ca["cx"]), float(ca["cy"]) + float(ca["ry"]))
                        rx_v, ry_v = max(2.0, abs(rx_f - cx_f)), max(2.0, abs(ry_f - cy_f))
                        ang = math.radians(float(ca.get("angle", 0.0)))
                        cs, sn = math.cos(ang), math.sin(ang)
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = []
                        for i in range(segs + 1):
                            th = 2.0 * math.pi * i / segs
                            lx, ly = rx_v * math.cos(th), ry_v * math.sin(th)
                            pts.append((cx_f + lx * cs - ly * sn, cy_f + lx * sn + ly * cs))
                        col = (46, 209, 122) if (cy_f > h * 0.56 and max(rx_v, ry_v) < min(w, h) * 0.11) else (245, 76, 138)
                        draw.line(pts, fill=col, width=5)
                    elif cv == "stroke":
                        raw_pts = [_map_xy(float(p[0]), float(p[1])) for p in (ca.get("points") or []) if len(p) >= 2]
                        smooth = _catmull_rom_smooth(raw_pts)
                        if len(smooth) >= 2:
                            dx = abs(raw_pts[-1][0] - raw_pts[0][0])
                            dy = raw_pts[-1][1] - raw_pts[0][1]
                            col = (46, 209, 122) if dy > max(40.0, dx * 1.1) else (56, 189, 248)
                            draw.line(smooth, fill=col, width=5)

                if pt is not None:
                    cx_i, cy_i = int(round(_map_xy(pt[0], pt[1])[0])), int(round(_map_xy(pt[0], pt[1])[1]))
                    rad = 14
                    draw.ellipse((cx_i - rad - 1, cy_i - rad - 1, cx_i + rad + 1, cy_i + rad + 1), outline=(255, 255, 255), width=2)
                    draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(255, 32, 32), width=3)
                    draw.line((cx_i - rad - 7, cy_i, cx_i + rad + 7, cy_i), fill=(255, 32, 32), width=2)
                    draw.line((cx_i, cy_i - rad - 7, cx_i, cy_i + rad + 7), fill=(255, 32, 32), width=2)
                    draw.ellipse((cx_i - 3, cy_i - 3, cx_i + 3, cy_i + 3), fill=(255, 32, 32))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=65)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=w,
                    height=h,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                    display_bounds=frame.display_bounds,
                    display_id=frame.display_id,
                ), pt
        except Exception:
            return frame, pt

    @staticmethod
    def _downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        if max_edge <= 0 or max(frame.width, frame.height) <= max_edge:
            return frame
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) <= max_edge:
                    return frame
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=im.width,
                    height=im.height,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                    display_bounds=frame.display_bounds,
                    display_id=frame.display_id,
                )
        except Exception:
            return frame

    # ----------------------------------------------------------------- events
    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        ev = EngineEvent(kind, data)  # type: ignore[arg-type]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            r = cb(ev)
            if asyncio.iscoroutine(r):
                await r

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "uptime_s": round(time.time() - self._started_at, 1),
            "session_id": self.history.session_id,
            "history_file": str(self.history.history_path),
            "current_goal": self._current_goal,
            "tasks_processed": self._tasks_processed,
            "has_frame": self._latest_frame is not None,
            "frame_seq": self._frame_seq,
            "dialect": self.cfg.llm.dialect,
            "model": self.cfg.llm.model,
            "llm_base_url": self.cfg.llm.base_url,
            "vad_backend": self.vad.backend_name,
            "asr_mode": self.cfg.asr.mode,
            "asr_endpoint": self.cfg.asr.endpoint,
            "asr_model": self.cfg.asr.model,
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "device_target": normalize_device_target(self.cfg.agent.device_target),
            "executor": type(self.executor).__name__,
            "permissions": self._check_permissions(),
            "context": self.memory.stats(),
            "task_memory": self.task_memory.stats(),
            "speculative": dict(self._partial_stats),
            "trajectory": self.trajectory.stats(),
            "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
        }

    def _resolved_target(self) -> str:
        return normalize_device_target(self.cfg.agent.device_target)

    def sync_target_prompt(self) -> bool:
        """Keep Message 0 aligned with the active resolved device target."""
        return self.memory.set_system_prompt(build_system_prompt(self._resolved_target(), coord_space=self.cfg.agent.coord_space))

    def _build_default_executor(self) -> ActionExecutor:
        if self.cfg.agent.dry_run:
            return DryRunExecutor()
        target = self._resolved_target()
        if target == "macos":
            return MacOSExecutor(
                coord_space=self.cfg.agent.coord_space,
                display_target=self.cfg.agent.display_target,
            )
        return make_platform_executor(
            target=target,
            dry_run=False,
            coord_space=self.cfg.agent.coord_space,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
            display_target=self.cfg.agent.display_target,
        )

    def _check_permissions(self) -> dict[str, Any]:
        target = self._resolved_target()
        if target == "macos":
            return check_macos_permissions()
        return check_platform_permissions(
            target=target,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _capture_native_screen(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(
                max_edge=max_edge,
                jpeg_quality=jpeg_quality,
                seq=seq,
                display_target=self.cfg.agent.display_target,
            )
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
            display_target=self.cfg.agent.display_target,
        )

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    def set_mode(self, *, dry_run: bool | None = None, auto_capture_screen: bool | None = None) -> dict[str, Any]:
        if dry_run is not None:
            self.cfg.agent.dry_run = bool(dry_run)
            if not self._custom_executor:
                self.executor = self._build_default_executor()
        if auto_capture_screen is not None:
            self.cfg.agent.auto_capture_screen = bool(auto_capture_screen)
        return {
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "executor": type(self.executor).__name__,
        }

    def capture_now(self, label: str = "manual_capture") -> ScreenFrame:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
        else:
            self._frame_seq += 1
            f = self._capture_native_screen(
                max_edge=self.cfg.agent.watch_max_edge,
                jpeg_quality=self.cfg.agent.jpeg_quality,
                seq=self._frame_seq,
            )
        saved = self.history.save_frame(f, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _notify_frame_sync(self, frame: ScreenFrame, label: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._emit(
                    "frame.captured",
                    seq=frame.seq,
                    width=frame.width,
                    height=frame.height,
                    label=label,
                    saved_path=frame.saved_path,
                )
            )
        except RuntimeError:
            pass

    def update_frame(
        self,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        *,
        mime_type: str = "image/jpeg",
        label: str = "screen",
    ) -> ScreenFrame:
        self._frame_seq += 1
        raw_frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            seq=self._frame_seq,
            mime_type=mime_type,
        )
        saved = self.history.save_frame(raw_frame, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _capture_if_enabled(self, label: str) -> ScreenFrame | None:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
            saved = self.history.save_frame(f, label=label)
            self._latest_frame = saved
            self._notify_frame_sync(saved, label)
            return saved
        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = self._capture_native_screen(
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved
            except Exception:
                return self._latest_frame
        return self._latest_frame

    def _store_captured_frame(self, frame: ScreenFrame, label: str) -> ScreenFrame:
        """Sequence, archive, and publish a frame obtained from a pull/fresh capture source."""
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=frame.jpeg_bytes,
            width=frame.width,
            height=frame.height,
            seq=self._frame_seq,
            ts=frame.ts,
            mime_type=frame.mime_type,
            display_bounds=frame.display_bounds,
            display_id=frame.display_id,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    async def _capture_post_action_frame(
        self,
        label: str,
        *,
        fresh_after: float,
    ) -> tuple[ScreenFrame | None, bool]:
        """Obtain a post-action confirmation frame that is guaranteed to postdate `fresh_after`.

        The streaming ScreenCaptureKit path can lag behind an action by up to ~2s (emission throttle,
        change-gated emit, heartbeat), and cached "latest frame" providers keep returning pre-action
        bytes/seq. Pulling a fresh frame (on-demand app capture, or waiting for a frame with a newer
        timestamp) prevents the model from verifying a toggle action against an old screenshot.
        Returns `(frame, is_fresh)` where `is_fresh=False` marks a timeout fallback.
        """
        if self._fresh_frame_provider is not None:
            try:
                cand = self._fresh_frame_provider(self._frame_seq + 1)
                if inspect.isawaitable(cand):
                    cand = await cand
                if cand is not None and cand.ts > fresh_after:
                    return self._store_captured_frame(cand, label), True
            except Exception as exc:
                print(f"[SCREEN] Fresh post-action capture failed ({label}): {exc}", flush=True)

        if self._frame_provider is not None:
            timeout_s = max(0.0, self.cfg.agent.post_action_fresh_timeout_ms / 1000.0)
            deadline = time.monotonic() + timeout_s
            last: ScreenFrame | None = None
            while True:
                try:
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                except Exception:
                    cand = None
                if cand is not None:
                    last = cand
                    if cand.ts > fresh_after:
                        return self._store_captured_frame(cand, label), True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.04, remaining))
            if last is not None:
                return self._store_captured_frame(last, label), False

        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = await asyncio.to_thread(
                    self._capture_native_screen,
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved, True
            except Exception:
                return self._latest_frame, False
        return self._latest_frame, True

    # ----------------------------------------------------------------- intake
    async def feed_audio_pcm(self, pcm16: bytes, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.feed(pcm16):
            if ev.kind == "speech_start":
                await self._emit("vad.speech_start", duration_ms=round(ev.duration_ms, 1), prob=ev.speech_prob)
            elif ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    async def flush_audio(self, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.flush():
            if ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    def set_soft_pause(self, paused: bool) -> None:
        """Pause/resume action dispatch immediately when user starts speaking (barge-in) without losing KV cache."""
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    async def barge_in_pause(self, reason: str = "vad_speech_start") -> dict[str, Any]:
        """VAD speech_start: immediately pause action dispatch AND stop in-flight engine decode.

        On the WS transport this sends an in-band cancel (engine stops at the next window,
        ~70ms over WAN) without waiting for ASR partial text. If the speech turns out to be
        noise/filler, `resume_after_false_trigger()` resumes the interrupted reasoning.
        """
        task = self._active_task
        if task is None or task.done():
            return {"paused": False, "reason": "no_active_task"}
        ctx = self._turn_ctx or {}
        if self._barge_paused:
            perf.perf_event(
                "barge_in.pause", reason=reason, already=True, state=self._state,
                target_trace_id=ctx.get("trace_id"), target_turn_id=ctx.get("turn_id"),
            )
            return {"paused": True, "already": True}
        self._barge_paused = True
        self._barge_resume_ev = asyncio.Event()
        self.set_soft_pause(True)
        llm_busy = bool(getattr(self.llm, "_queues", None)) or bool(getattr(self.llm, "_active", None))
        if llm_busy:
            self._barge_epoch += 1
        t0 = time.monotonic()
        rids: list[str] = []
        cancel_fn = getattr(self.llm, "cancel_active", None)
        if cancel_fn is not None:
            try:
                rids = list(await cancel_fn(reason) or [])
            except Exception as exc:  # noqa: BLE001
                perf.perf_event("barge_in.cancel_error", reason=reason, error=type(exc).__name__)
        send_ms = round((time.monotonic() - t0) * 1000.0, 1)
        perf.perf_event(
            "barge_in.pause",
            reason=reason,
            state=self._state,
            cancelled_requests=len(rids),
            cancel_send_ms=send_ms,
            target_trace_id=ctx.get("trace_id"),
            target_turn_id=ctx.get("turn_id"),
        )
        return {"paused": True, "rids": rids, "cancel_send_ms": send_ms}

    def resume_after_false_trigger(self, reason: str = "asr_false_trigger") -> bool:
        """ASR decided the barge-in was noise/filler: resume the paused reasoning."""
        if not self._barge_paused:
            return False
        self._barge_paused = False
        self.set_soft_pause(False)
        ev = self._barge_resume_ev
        if ev is not None:
            ev.set()
        ctx = self._turn_ctx or {}
        perf.perf_event(
            "barge_in.resume", reason=reason, state=self._state,
            target_trace_id=ctx.get("trace_id"), target_turn_id=ctx.get("turn_id"),
        )
        return True

    async def _await_barge_resume(self, context: str = "") -> bool:
        """Wait for the pause decision (called by cancelled LLM consumers before retrying)."""
        ev = self._barge_resume_ev
        if ev is None:
            return False
        perf.perf_event("barge_in.wait", context=context, state=self._state)
        await ev.wait()
        if self._barge_resume_ev is ev:
            self._barge_resume_ev = None
        perf.perf_event("barge_in.resumed", context=context)
        return True

    def _drop_queued_partial(self) -> None:
        """Forget a queued partial and cancel its re-submission if that has not started a run yet."""
        self._pending_partial_text = None
        task = self._partial_requeue_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> None:
        t_stop = time.monotonic()
        had_task = bool(self._active_task is not None and not self._active_task.done())
        self._barge_paused = False
        self._barge_resume_ev = None
        self._cancel_event.set()
        self._resume_event.set()  # unblock any paused worker so cancellation finishes immediately
        self._drop_queued_partial()
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._active_task = None
        self._current_goal = None
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self._active_watch_items.clear()
        self._state = "idle"
        self._cancel_event.clear()
        self.last_action_finished_at = time.monotonic()
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self.memory.append_user(
                f"[USER STOPPED TASK ({reason})] The user explicitly cancelled the previous task. Do NOT resume, retry, or repeat it.",
                frame=None,
                tag="user_cancelled_notice",
            )
            self.memory.append_assistant("Understood — stopped and will not resume the cancelled task.", tag="user_cancelled_ack")
        await self._emit("task.stopped", reason=reason)
        perf.perf_event(
            "interrupt.stop_current",
            reason=reason,
            had_active_task=had_task,
            stop_ms=round((time.monotonic() - t_stop) * 1000.0, 1),
        )

    async def submit_text(
        self,
        text: str,
        *,
        source: str = "text",
        wait: bool = True,
        context_note: str = "",
    ) -> dict[str, Any]:
        goal = text.strip()
        if not goal:
            raise ValueError("empty input text")

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_new_input")
        elif self.cfg.agent.fresh_context_per_task:
            # 新任务（上一任务已结束/空闲）：清空活跃上下文，避免历史 token 堆积。
            # 系统提示与磁盘归档（recall_history）保留；改口（上一任务运行中）走上面分支不清。
            self.memory.clear()

        self._cancel_event.clear()
        self._resume_event.set()
        self._last_partial_key = None
        self._drop_queued_partial()
        self._early_instant_history.clear()
        self._live_stream_notes.clear()
        self._live_stream_frames.clear()
        self._live_stream_event.clear()
        self._live_speech_event.clear()
        self._current_goal = goal
        self._state = "running"
        self.history.log_user_input(goal, source=source)
        await self._emit("input.accepted", source=source, text=goal)
        self._active_task = asyncio.create_task(
            self._run_goal(goal, source=source, context_note=context_note)
        )
        if wait:
            return await self._active_task
        return {"status": "started", "goal": goal, "source": source}

    async def interject_active(
        self,
        text: str,
        kind: str,
        *,
        source: str = "voice",
        wait: bool = False,
    ) -> dict[str, Any]:
        """Mid-task supplement/correction: cancel the current turn but preserve its progress and context.

        Unlike `stop_current('superseded_by_new_input')` this does NOT write the `USER STOPPED TASK`
        notice; instead the next turn is primed with the previous goal/plan/task-memory digest so the
        model continues from the current screen instead of restarting from scratch.
        """
        goal = (text or "").strip()
        if not goal:
            raise ValueError("empty interjection text")
        prev_goal = str(self._current_goal or "")
        if not prev_goal:
            try:
                active_task = self.task_memory.active_task()
                if isinstance(active_task, dict):
                    prev_goal = str(active_task.get("goal") or "")
            except Exception:
                prev_goal = ""
        prev_plan = str(self._active_plan or "")
        if not prev_plan and self._last_reflection is not None:
            prev_plan = str(getattr(self._last_reflection, "next_action_plan", "") or "")
        try:
            digest = self.task_memory.digest(max_chars=500)
        except Exception:
            digest = ""
        note = build_continuation_note(kind, prev_goal=prev_goal, prev_plan=prev_plan, digest=digest, text=goal)
        perf.perf_event(
            "interjection.apply",
            interjection_kind=kind,
            source=source,
            prev_goal_chars=len(prev_goal),
            has_plan=bool(prev_plan),
            text_chars=len(goal),
        )
        try:
            self.trajectory.record(
                "interjection",
                interjection_kind=kind,
                source=source,
                text=goal[:200],
                prev_goal=prev_goal[:200],
                prev_plan=prev_plan[:300],
                turn_id=(self._turn_ctx or {}).get("turn_id"),
            )
        except Exception:
            pass
        await self.stop_current(reason=f"interjection_{kind}")
        return await self.submit_text(goal, source=source, wait=wait, context_note=note)

    async def route_utterance(self, text: str, *, source: str = "text", wait: bool = True) -> dict[str, Any]:
        """HTTP/API entry: route a new utterance as cancel / false trigger / supplement / correction / new task."""
        goal = (text or "").strip()
        if not goal:
            raise ValueError("empty input text")
        active_task = self._active_task
        active = self._state != "idle" or (active_task is not None and not active_task.done())
        if active and bool(getattr(self.cfg.agent, "interjection_enabled", True)):
            dec = classify_interjection(goal, active_goal=str(self._current_goal or ""), active=True)
            perf.perf_event(
                "interjection.classified",
                interjection_kind=dec.kind,
                confidence=dec.confidence,
                reason=dec.reason,
                source=source,
                chars=len(goal),
            )
            try:
                self.trajectory.record(
                    "interjection.classified",
                    interjection_kind=dec.kind,
                    confidence=dec.confidence,
                    reason=dec.reason,
                    source=source,
                    text=goal[:200],
                )
            except Exception:
                pass
            if dec.kind == INTERJECT_FALSE_TRIGGER:
                self.set_soft_pause(False)
                self.resume_after_false_trigger("interjection_false_trigger")
                return {"status": "ignored", "reason": "false_trigger", "goal": goal}
            if dec.kind == INTERJECT_CANCEL:
                await self.stop_current(reason="user_cancel")
                return {"status": "cancelled", "goal": goal}
            if dec.kind in (INTERJECT_SUPPLEMENT, INTERJECT_CORRECTION):
                return await self.interject_active(goal, dec.kind, source=source, wait=wait)
        return await self.submit_text(goal, source=source, wait=wait)

    async def submit_partial_speech(
        self,
        partial_text: str,
        *,
        wait: bool = False,
        allow_instant_match: bool = True,
    ) -> dict[str, Any]:
        """Speculatively run 1 safe preparatory action while the user is still speaking.

        1) Zero-LLM instant fast-path for unambiguous overlay clears and app/site opens.
        2) Otherwise runs a fast LLM speculative step (reusing fresh cached frame to avoid re-upload).
        3) If an earlier LLM partial is still running, queues the newest partial instead of dropping it.
        """
        text = partial_text.strip()
        if not self.cfg.agent.early_action_on_partial or not text:
            return {"status": "skipped", "reason": "disabled_or_empty"}

        prediction = predict_intent(text, target=self._resolved_target())

        # 1. Immediate overlay clear or app/site open.
        instant_cmd = (
            (prediction.command if prediction.command is not None else match_instant_partial_prep(text, target=self._resolved_target()))
            if allow_instant_match
            else None
        )
        if instant_cmd is not None:
            sig = instant_cmd.raw.lower()
            if sig in self._early_instant_history:
                reason = "already_cleared" if instant_cmd.verb == "clear" else "already_opened"
                return {"status": "early_noop", "partial": text, "reason": reason}
            self._early_instant_history.add(sig)
            self._partial_stats["instant"] += 1
            self._pending_partial_text = None
            if self._active_task is not None and not self._active_task.done() and self._state == "early_acting":
                await self.stop_current(reason="superseded_by_instant_partial")
            self.history.log_user_input(text, source="voice_partial")
            await self._emit("action.emit", step=1, raw=instant_cmd.raw, verb=instant_cmd.verb, args=instant_cmd.args)
            res = await self.executor.execute(instant_cmd, self._latest_frame)
            await self._emit("action.result", step=1, **res.to_dict())
            self.history.log_actions(1, instant_cmd.raw, [res])
            evicted = self.memory.append_user(
                f"[MODE: FAST_ACTION]\nTrigger: partial_speech (instant action)\n"
                f"Partial user speech: {text}",
                frame=None,
                tag="fast_partial_instant",
            )
            if evicted:
                st = self.memory.stats()
                self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
            self.memory.append_assistant(instant_cmd.raw, tag="fast_partial_instant_reply")
            self.last_action_finished_at = time.monotonic()
            print(f"[EARLY INSTANT] {res.elapsed_ms:.1f}ms -> {instant_cmd.raw}", flush=True)
            return {"status": "early_acted", "partial": text, "instant": True, "actions": [res.to_dict()]}

        # 2. Speculative execution optimization: irreversible/side-effecting partials wait for final ASR
        #    instead of wasting a fast-LLM roundtrip that the guardrail would block anyway.
        if not prediction.safe_to_speculate:
            self._partial_stats["skipped"] += 1
            perf.perf_event("speculative.skip", reason="destructive_partial", chars=len(text), intent=prediction.kind)
            return {"status": "early_noop", "partial": text, "reason": "destructive_partial"}

        # 3. Deduplicate ASR partial revisions that only differ by punctuation/whitespace.
        norm = normalize_partial_key(text)
        now_mono = time.monotonic()
        if norm and self._last_partial_key is not None:
            last_norm, last_mono = self._last_partial_key
            if norm == last_norm and (now_mono - last_mono) <= 5.0:
                self._partial_stats["deduped"] += 1
                perf.perf_event("speculative.skip", reason="duplicate_partial", chars=len(text), intent=prediction.kind)
                return {"status": "early_noop", "partial": text, "reason": "duplicate_partial"}
        self._last_partial_key = (norm, now_mono)

        # 4. If an earlier LLM partial is still in-flight, queue the newest partial so it fires right after
        if self._state == "early_acting" and self._active_task is not None and not self._active_task.done():
            self._pending_partial_text = text
            self._partial_stats["queued"] += 1
            perf.perf_event("speculative.queued", chars=len(text), intent=prediction.kind)
            return {"status": "queued", "partial": text}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_partial_speech")

        self._cancel_event.clear()
        self._resume_event.set()
        self._pending_partial_text = None
        self._current_goal = f"[partial] {text}"
        self._state = "early_acting"
        self._partial_stats["started"] += 1
        perf.perf_event("speculative.start", chars=len(text), intent=prediction.kind, confidence=prediction.confidence)
        self.history.log_user_input(text, source="voice_partial")
        self._active_task = asyncio.create_task(
            self._run_goal(text, source="voice_partial", early_partial=True)
        )
        if wait:
            return await self._active_task
        return {"status": "early_started", "partial": text}

    def _ingest_live_frame(self, frame: ScreenFrame, *, label: str) -> ScreenFrame:
        """Downscale, deduplicate, sequence, and archive a live stream frame consistently."""
        compact = self._downscale_frame(frame, self.cfg.agent.watch_max_edge)
        if self._latest_frame is not None and compact.jpeg_bytes == self._latest_frame.jpeg_bytes:
            return self._latest_frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
            display_bounds=compact.display_bounds,
            display_id=compact.display_id,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        return saved

    def _drain_live_frames(self, *, label: str, min_ts: float | None = None) -> list[ScreenFrame]:
        """Archive and return all distinct queued live frames in chronological order."""
        if not self._live_stream_frames:
            return []
        raw_list = list(self._live_stream_frames)
        self._live_stream_frames.clear()
        if min_ts is not None:
            raw_list = [raw for raw in raw_list if raw.ts >= min_ts]
        archived: list[ScreenFrame] = []
        for raw in raw_list:
            prev_seq = self._frame_seq
            saved = self._ingest_live_frame(raw, label=label)
            if saved.seq != prev_seq or not archived:
                if not archived or saved.seq != archived[-1].seq:
                    archived.append(saved)
        return archived

    @classmethod
    def _sample_motion_frames(
        cls,
        frames: list[ScreenFrame],
        max_frames: int = 5,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
        """Select up to `max_frames` chronological frames (`primary`, `extras`) for temporal motion grounding.

        Intermediate trajectory frames are compacted to 768px max-edge to minimize token overhead while
        keeping the final live frame at full resolution for exact pixel coordinate grounding.
        """
        if not frames:
            return None, []
        if len(frames) == 1 or max_frames <= 1:
            return frames[-1], []
        if len(frames) <= max_frames:
            picked = list(frames)
        else:
            indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
            seen: set[int] = set()
            picked = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    picked.append(frames[idx])
        # Compact intermediate trajectory frames to 640px max-edge (~4x fewer tokens & bytes)
        # while keeping the final live frame at full resolution for exact pixel coordinate grounding.
        compacted: list[ScreenFrame] = []
        for fr in picked[:-1]:
            c = cls._downscale_frame(fr, 640, jpeg_quality=50)
            compacted.append(
                ScreenFrame(
                    jpeg_bytes=c.jpeg_bytes,
                    width=c.width,
                    height=c.height,
                    seq=fr.seq,
                    ts=fr.ts,
                    mime_type=c.mime_type,
                    saved_path=fr.saved_path,
                    display_bounds=fr.display_bounds,
                    display_id=fr.display_id,
                )
            )
        compacted.append(picked[-1])
        return compacted[0], compacted[1:]

    def _select_keyframes(
        self,
        frames: list[ScreenFrame],
        last_attached: ScreenFrame | None,
        *,
        max_frames: int = 5,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame], list[ScreenFrame]]:
        """Dynamic keyframe visual history (winning strategy from the visual-history A/B eval).

        Attach only frames that visibly changed (>= dynamic_keyframe_min_diff) vs the last attached
        keyframe, skipping visually duplicate screenshots (the model keeps the previously attached
        frame). Returns (primary, extras, skipped_frames); appended text notes reference skipped seqs
        so the prompt stays append-only (KV prefix stable).
        """
        if not frames:
            return None, [], []
        if not self.cfg.agent.dynamic_keyframes:
            primary, extras = self._sample_motion_frames(frames, max_frames=max_frames)
            return primary, extras, []
        thr = float(self.cfg.agent.dynamic_keyframe_min_diff)
        changed: list[ScreenFrame] = []
        skipped: list[ScreenFrame] = []
        ref = last_attached
        for fr in frames:
            if ref is None:
                if not changed or changed[-1].seq != fr.seq:
                    changed.append(fr)
                ref = changed[-1]
                continue
            if fr.seq == ref.seq and fr.jpeg_bytes == ref.jpeg_bytes:
                skipped.append(fr)
                continue
            try:
                diff = self._visual_diff_ratio(ref.jpeg_bytes, fr.jpeg_bytes)
            except Exception:
                diff = 1.0
            if diff >= thr:
                changed.append(fr)
                ref = fr
            else:
                skipped.append(fr)
        if not changed:
            return None, [], skipped
        primary, extras = self._sample_motion_frames(changed, max_frames=max_frames)
        shown_seqs = {f.seq for f in ([primary] if primary else []) + extras}
        skipped.extend(f for f in changed if f.seq not in shown_seqs)
        return primary, extras, skipped

    def push_live_stream_update(
        self,
        *,
        speech: str | None = None,
        frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
    ) -> None:
        """Feed live incremental speech or visual screen changes directly into an active inference loop."""
        updated = False
        if speech and speech.strip():
            self._live_stream_notes.append(f"Live partial speech: {speech.strip()}")
            self._live_speech_event.set()
            updated = True
        if frame is not None:
            if not self._live_stream_frames or frame.jpeg_bytes != self._live_stream_frames[-1].jpeg_bytes:
                self._live_stream_frames.append(frame)
                if len(self._live_stream_frames) > 24:
                    self._live_stream_frames = self._live_stream_frames[-24:]
            if change_ratio > 0:
                self._live_stream_notes.append(f"Live screen changed ({change_ratio * 100:.1f}%, seq={frame.seq})")
            updated = True
        if len(self._live_stream_notes) > 8:
            self._live_stream_notes = self._live_stream_notes[-8:]
        if updated:
            self._live_stream_event.set()

    async def submit_screen_watch(
        self,
        frame: ScreenFrame,
        *,
        change_ratio: float = 0.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Proactively inspect a significant screen change ONLY when idle and user is silent."""
        if not self.is_idle or self.vad.in_speech:
            return {"status": "skipped", "reason": "busy_or_speaking"}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None

        self._cancel_event.clear()
        self._resume_event.set()
        self._current_goal = "[proactive screen watch]"
        self._state = "watching"
        self._active_task = asyncio.create_task(
            self._run_goal(
                "Observe screen change and assist proactively only if needed",
                source="screen_watch",
                proactive_watch=True,
                watch_frame=frame,
                change_ratio=change_ratio,
            )
        )
        if wait:
            return await self._active_task
        return {"status": "watching", "change_ratio": round(change_ratio, 4)}

    def _schedule_background_prefill(self) -> None:
        """After model output finishes & window rolled over, warm-prefill the new compacted prefix in background."""
        if not self.cfg.context.prefill_on_rollover or not self.memory.needs_prefill:
            return
        if not hasattr(self.llm, "prefill_cache"):
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            return

        async def _run_prefill() -> None:
            try:
                msgs = self.memory.messages()
                elapsed_ms = await self.llm.prefill_cache(msgs)  # type: ignore[attr-defined]
                self.memory.mark_prefilled(elapsed_ms)
                st = self.memory.stats()
                print(
                    f"[PREFILL] Warmed rolled-over prefix ({st['estimated_tokens']} est tokens, "
                    f"epoch={st['prefix_epoch']}) in {elapsed_ms:.1f}ms",
                    flush=True,
                )
                await self._emit("context.prefilled", elapsed_ms=round(elapsed_ms, 1), **st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[PREFILL WARN] {exc}", flush=True)

        self._prefill_task = asyncio.create_task(_run_prefill())

    @staticmethod
    def _visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
        """True changed-tile fraction (0.0..1.0) masking macOS menu bar & bottom Floating Bar."""
        if prev_jpg is None:
            return 1.0
        if prev_jpg == curr_jpg:
            return 0.0
        try:
            import numpy as np
            with Image.open(io.BytesIO(prev_jpg)) as im_a, Image.open(io.BytesIO(curr_jpg)) as im_b:
                a = np.asarray(im_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
                b = np.asarray(im_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
            diff = np.abs(a - b)
            diff[0, :] = 0  # mask menu-bar clock / network meter
            diff[int(36 * 0.76):, int(64 * 0.22):int(64 * 0.78)] = 0  # mask floating bar
            return float(np.count_nonzero(diff >= 15)) / float(35 * 64)
        except Exception:
            return 1.0

    # ------------------------------------------------------------ core loop
    async def _run_goal(
        self,
        goal: str,
        *,
        source: str,
        proactive_watch: bool = False,
        watch_frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        early_partial: bool = False,
        context_note: str = "",
    ) -> dict[str, Any]:
        # Short utterances often reach final ASR without an intermediate partial.
        # Use the same clear grammar without needing a frame or model request.
        ctx = perf.current_trace()
        self._turn_ctx = perf.set_trace_ctx(
            session_id=self.session_id,
            trace_id=ctx.get("trace_id") or perf.new_trace_id("tr"),
            turn_id=perf.new_turn_id(),
        )
        self._turn_mono = time.monotonic()
        self._turn_first_action_logged = False
        self._barge_paused = False
        self._barge_resume_ev = None
        self._active_plan = ""
        turn_ctx_now = self._turn_ctx or {}
        traj_turn_id = turn_ctx_now.get("turn_id")
        traj_trace_id = turn_ctx_now.get("trace_id")
        perf.perf_event(
            "turn.start",
            source=source,
            early_partial=bool(early_partial),
            proactive_watch=bool(proactive_watch),
            goal_chars=len(goal or ""),
        )
        try:
            self.trajectory.record(
                "turn.start",
                turn_id=traj_turn_id,
                trace_id=traj_trace_id,
                session_id=self.session_id,
                source=source,
                goal=goal[:600],
                early_partial=bool(early_partial),
                proactive_watch=bool(proactive_watch),
                has_context_note=bool(context_note),
            )
        except Exception:
            pass
        instant_clear = None if proactive_watch or early_partial else match_instant_clear(goal)
        if not instant_clear and not self._server_len_checked:
            self._server_len_checked = True
            if hasattr(self.llm, "detect_max_model_len"):
                srv_len = await self.llm.detect_max_model_len()  # type: ignore[attr-defined]
                eff = self.memory.set_server_max_model_len(srv_len)
                if srv_len is not None:
                    print(
                        f"[CONTEXT] Configured={self.cfg.context.max_tokens}, "
                        f"server_max_model_len={srv_len} -> effective_window={eff}",
                        flush=True,
                    )

        if not proactive_watch and not early_partial:
            self._tasks_processed += 1
            self._user_request_count += 1
            try:
                self.task_memory.begin_task(goal, source=source)
            except Exception:
                pass
            await self._emit("task.started", goal=goal, source=source)

        # Capture/prepare initial screenshot for this turn
        if instant_clear:
            initial_frame = None
        elif proactive_watch and watch_frame is not None:
            compact = self._downscale_frame(watch_frame, self.cfg.agent.watch_max_edge)
            self._frame_seq += 1
            compact = ScreenFrame(
                jpeg_bytes=compact.jpeg_bytes,
                width=compact.width,
                height=compact.height,
                seq=self._frame_seq,
                ts=compact.ts,
                mime_type=compact.mime_type,
                display_bounds=compact.display_bounds,
                display_id=compact.display_id,
            )
            initial_frame = self.history.save_frame(compact, label="watch")
            self._latest_frame = initial_frame
        elif early_partial:
            # Reuse the fresh cached frame (< 3.0s old) for zero synchronous capture latency and 100% KV-cache hit!
            # Only refresh when no frame exists yet or the cached frame is stale.
            fresh_needed = (
                self._latest_frame is None
                or (time.time() - self._latest_frame.ts) >= 3.0
            )
            initial_frame = self._latest_frame if not fresh_needed else await asyncio.to_thread(self._capture_if_enabled, "initial")
        elif self._frame_provider is not None or self.cfg.agent.auto_capture_screen or self._latest_frame is None:
            # If the user just had a fresh frame recorded (< 2.0s ago, e.g. from partial speech or live stream)
            # and the screen has NOT visually changed, reuse it to hit 100% KV cache without re-uploading a 200KB JPEG.
            if (
                source == "voice"
                and self._latest_frame is not None
                and self._last_visual_seq_seen == self._latest_frame.seq
                and (time.time() - self._latest_frame.ts) < 2.0
                and self._frame_provider is not None
            ):
                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                if cand is not None and self._visual_diff_ratio(self._latest_frame.jpeg_bytes, cand.jpeg_bytes) < 0.015:
                    initial_frame = self._latest_frame
                else:
                    initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
            else:
                initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
        else:
            initial_frame = self._latest_frame

        step = 0
        burst_steps = 0
        all_steps: list[dict[str, Any]] = []
        burst_action_results: list[ActionResult] = []
        any_gui_executed_in_task = False
        any_overlay_executed_in_task = False
        active_plan = ""
        recalled_history = ""
        pending_fast_frame: ScreenFrame | None = None
        pending_fast_summary = ""
        post_action_stale_note = ""
        last_attached_frame: ScreenFrame | None = None
        recent_signatures: list[str] = []
        last_reflect_plan = ""
        plan_repeat_streak = 0
        burst_confirmed_evidence = False
        consecutive_waits = 0
        no_progress_streak = 0
        last_gui_changed = False
        last_gui_fresh = True
        last_gui_diff: float | None = None
        from_reflect = False
        post_think_frames: list[ScreenFrame] = []
        final_status = "max_steps"
        acted_any = (not proactive_watch) and (not early_partial)
        task_mem_scope = (not proactive_watch) and (not early_partial)
        last_outcome_text = ""

        def _detect_cycle(sigs: list[str]) -> int:
            """Return cycle length (1, 2, or 3) if recent actions are repeating/oscillating, else 0."""
            for k in (1, 2, 3):
                if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
                    return k
            return 0

        try:
            while step < self.cfg.agent.max_steps_per_task:
                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break
                step += 1
                burst_steps += 1

                # ============================================================
                # (a) FAST NO-COT ACTION PHASE (Closed Loop):
                #     Appends a user turn onto the shared append-only 128K memory
                #     -> 100% KV-cache prefix hit in the `chat` tree.
                #     Streams tokens & executes actions line-by-line immediately,
                #     then receives the updated screenshot directly until it
                #     stops outputting actions (`done`/`noop`/empty) or hits
                #     `fast_burst_max_steps`!
                # ============================================================
                attach_frame: ScreenFrame | None = None
                attach_extra_frames: list[ScreenFrame] = []
                had_live_motion = False
                pin_turn = False
                keyframe_note = ""
                keyframe_ref_frame: ScreenFrame | None = None

                def _res_note(fr: ScreenFrame | None) -> str:
                    if fr is None:
                        return ""
                    if self.cfg.agent.coord_space == "pixel":
                        return f"Screenshot resolution: {fr.width}x{fr.height} pixels (X in 0..{fr.width}, Y in 0..{fr.height}).\n"
                    return "Coordinates: normalized 0..1000.\n"

                if step == 1 and instant_clear:
                    fast_user_text = f"[MODE: FAST_ACTION]\nUser request ({source}): {goal}"
                elif step == 1 and early_partial:
                    attach_frame = initial_frame
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: partial_speech (live streaming audio + screen — user is still speaking)\n"
                        f"Partial utterance so far: {goal}\n"
                        f"{_res_note(attach_frame)}"
                        "Evaluate the live partial speech together with the current screen and ongoing conversation. "
                        "If an immediate response is warranted right now, emit ONE safe action (`say \"...\"` for a timely reply, "
                        "or a reversible prep action like `open_app`, `open_url`, `scroll`, `click`). "
                        "Emit `noop` if still incomplete, nothing needs action yet, or the intent is destructive/irreversible."
                    )
                elif step == 1 and proactive_watch:
                    attach_frame = initial_frame
                    pin_turn = False
                    active_watch_block = (
                        "Active pending watches/tasks (keep monitoring these; do NOT repeat already-resolved alerts):\n"
                        + "\n".join(f"- {item}" for item in self._active_watch_items)
                        + "\n"
                        if self._active_watch_items
                        else ""
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: proactive_screen_change (changed_area={change_ratio * 100:.1f}%)\n"
                        f"{_res_note(attach_frame)}"
                        f"{active_watch_block}"
                        "The screen visually changed while you are observing live. Compare this new screenshot against the previous screenshot(s) in the conversation.\n"
                        "If the user asked you to monitor, watch, or report/narrate screen changes (or if an active interaction/condition calls for a response), immediately report what changed via `say \"...\"` (plus `done`) or take ONE action; output `noop` ONLY when no watch/narration is active and no proactive assistance is needed."
                    )
                elif step == 1 and not self._initial_frame_recorded:
                    attach_frame = initial_frame
                    pin_turn = True
                    self._initial_frame_recorded = True
                    frame_info = (
                        f"Initial screenshot seq={attach_frame.seq} captured at {attach_frame.ts_str} "
                        f"(archived in {self.history.history_path})."
                        if attach_frame is not None
                        else f"History archived in {self.history.history_path}."
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"User request ({source}): {goal}\n"
                        f"{frame_info}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif step == 1:
                    attach_frame = initial_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"New user request ({source}): {goal}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif not from_reflect:
                    # Fast closed-loop continuation: feed the freshly captured post-action screenshot
                    # AND any chronological motion frames + live audio updates that arrived AFTER it!
                    live_frames = self._drain_live_frames(
                        label=f"live_step_{step}",
                        min_ts=pending_fast_frame.ts if pending_fast_frame is not None else None,
                    )
                    if pending_fast_frame is not None:
                        live_frames = [fr for fr in live_frames if fr.seq != pending_fast_frame.seq]
                        live_frames.append(pending_fast_frame)
                        live_frames.sort(key=lambda fr: (fr.ts, fr.seq))
                    pending_fast_frame = None
                    motion_note = ""
                    skipped_frames: list[ScreenFrame] = []
                    if len(live_frames) >= 2:
                        had_live_motion = True
                        attach_frame, attach_extra_frames, skipped_frames = self._select_keyframes(
                            live_frames, last_attached_frame, max_frames=5
                        )
                        shown_frames = ([attach_frame] if attach_frame else []) + attach_extra_frames
                        if shown_frames:
                            seq_desc = " -> ".join(f"seq={f.seq}@{f.ts_str}" for f in shown_frames)
                            skipped_desc = (
                                f"; {len(skipped_frames)} unchanged/extra frame(s) skipped: "
                                + ",".join(f"seq={f.seq}" for f in skipped_frames[:6])
                                if skipped_frames
                                else ""
                            )
                            motion_note = (
                                f"Motion sequence attached ({len(shown_frames)} chronological frames: {seq_desc}{skipped_desc}; "
                                "the last attached image is the current live screen).\n"
                            )
                    elif len(live_frames) == 1:
                        attach_frame, attach_extra_frames, skipped_frames = self._select_keyframes(
                            live_frames, last_attached_frame, max_frames=5
                        )
                    else:
                        attach_frame = None
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    plan_line = f"Active plan from planner: {active_plan}\n" if active_plan else ""
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    if res_frame is None and skipped_frames:
                        keyframe_ref_frame = last_attached_frame or skipped_frames[0]
                        res_frame = keyframe_ref_frame
                        keyframe_note = (
                            f"Screen unchanged since previously attached screenshot seq={keyframe_ref_frame.seq} "
                            f"(new capture seq={skipped_frames[-1].seq} archived in {self.history.history_path}); "
                            "use the previously attached screenshot for coordinates.\n"
                        )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task} (fast {burst_steps}/{self.cfg.agent.fast_burst_max_steps})\n"
                        f"Previous action: {pending_fast_summary}\n"
                        f"{motion_note}"
                        f"{keyframe_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"{plan_line}"
                        "Inspect the latest screenshot and stream updates. If complete, emit `done \"brief summary\"`. "
                        + _FAST_OUTPUT
                    )
                    pending_fast_summary = ""
                else:
                    # Previous reflect turn already appended the pre-think screenshot & JSON plan.
                    # If the screen kept changing in real time while planning, attach up to 3 chronological
                    # post-think frames ending with the freshest live frame!
                    from_reflect = False
                    for fresh in self._drain_live_frames(label=f"after_think_{step}"):
                        if not post_think_frames or fresh.seq != post_think_frames[-1].seq:
                            post_think_frames.append(fresh)
                    think_update_note = ""
                    if post_think_frames:
                        had_live_motion = len(post_think_frames) >= 2
                        attach_frame, attach_extra_frames, skipped_think = self._select_keyframes(
                            post_think_frames, last_attached_frame, max_frames=5
                        )
                        if attach_frame is not None or attach_extra_frames:
                            seq_span = (
                                f"seq={post_think_frames[0].seq}..{post_think_frames[-1].seq}"
                                if len(post_think_frames) > 1
                                else f"seq={post_think_frames[-1].seq}"
                            )
                            think_update_note = (
                                f"Live screen updated while planning ({len(post_think_frames)} frame(s) archived: {seq_span}). "
                                "Verify the latest live screenshot below before acting (re-ground coordinates or adapt if the scene moved).\n"
                            )
                        elif skipped_think:
                            keyframe_ref_frame = last_attached_frame or skipped_think[0]
                            think_update_note = (
                                f"Screen unchanged since previously attached screenshot seq={keyframe_ref_frame.seq} "
                                f"(new capture seq={skipped_think[-1].seq} archived in {self.history.history_path}); "
                                "use the previously attached screenshot for coordinates.\n"
                            )
                        post_think_frames = []
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates during planning:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    recall_block = (
                        f"\nRecalled excerpts from {self.history.history_path}:\n{recalled_history}\n"
                        if recalled_history
                        else "\n"
                    )
                    res_frame = (attach_extra_frames[-1] if attach_extra_frames else attach_frame) or keyframe_ref_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        f"{think_update_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"Execute the planner's next_action_plan: {active_plan}"
                        f"{recall_block}"
                        + _FAST_OUTPUT
                    )
                    recalled_history = ""

                if step == 1 and context_note:
                    fast_user_text += f"\n{context_note}\n"
                    context_note = ""
                latest_attached = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                if latest_attached is not None:
                    self._last_visual_seq_seen = latest_attached.seq
                    last_attached_frame = latest_attached
                post_action_stale_note = ""
                ephemeral_probe = step == 1 and (proactive_watch or early_partial)
                t_asm = time.monotonic()

                def _commit_ephemeral_user() -> None:
                    if self.memory.append_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None, tag=f"fast_prompt_step_{step}"
                    ):
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                if ephemeral_probe:
                    action_messages = self.memory.messages_with_ephemeral_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None
                    )
                else:
                    evicted_fast = self.memory.append_user(
                        fast_user_text,
                        frame=attach_frame,
                        extra_frames=attach_extra_frames or None,
                        tag="initial_fast_action" if pin_turn else f"fast_prompt_step_{step}",
                        pinned=pin_turn,
                    )
                    if evicted_fast:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                    action_messages = self.memory.messages()
                try:
                    _mst = self.memory.stats()
                    perf.perf_event(
                        "prompt.assembled",
                        step=step,
                        assemble_ms=round((time.monotonic() - t_asm) * 1000.0, 2),
                        messages=len(action_messages),
                        step_images=(1 if attach_frame is not None else 0) + len(attach_extra_frames),
                        attached_images=_mst.get("attached_images"),
                        kept_turns=_mst.get("kept_turns"),
                        est_tokens=_mst.get("estimated_tokens"),
                        ephemeral=bool(ephemeral_probe),
                    )
                except Exception:
                    pass

                parser = LineActionParser()
                raw_chunks: list[str] = []
                step_results: list[ActionResult] = []
                cmd_queue: asyncio.Queue[ActionCommand | None] = asyncio.Queue()
                ax_state: dict[str, Any] = {"before": None}
                pre_ax_task: asyncio.Task[Any] | None = None
                if (
                    bool(getattr(self.cfg.agent, "effect_ax_probe", True))
                    and not early_partial
                    and not proactive_watch
                    and not (step == 1 and instant_clear)
                ):
                    # Runs in a worker thread concurrently with model streaming -> no added latency.
                    pre_ax_task = asyncio.create_task(asyncio.to_thread(ax_probe.focus_snapshot))

                async def executor_worker() -> None:
                    while True:
                        cmd = await cmd_queue.get()
                        if cmd is None:
                            return
                        epoch = self._barge_epoch
                        if not self._resume_event.is_set():
                            try:
                                await asyncio.wait_for(self._resume_event.wait(), timeout=6.0)
                            except TimeoutError:
                                self._resume_event.set()
                        if self._cancel_event.is_set():
                            continue
                        if epoch != self._barge_epoch:
                            # stale action from a generation that a barge-in cancel interrupted: drop it
                            perf.perf_event("barge_in.drop_action", step=step, verb=cmd.verb)
                            continue
                        if early_partial and cmd.verb.lower() not in _EARLY_PARTIAL_SAFE_VERBS:
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                error="deferred_until_final_speech",
                                elapsed_ms=0.0,
                                simulated=True,
                            )
                            step_results.append(res)
                            continue
                        await self._emit("action.emit", step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if not getattr(self, "_turn_first_action_logged", True):
                            self._turn_first_action_logged = True
                            perf.perf_event(
                                "action.first",
                                step=step,
                                verb=cmd.verb,
                                latency_ms=round((time.monotonic() - getattr(self, "_turn_mono", time.monotonic())) * 1000.0, 1),
                            )
                        if cmd.verb == "wait":
                            # Event-driven interruptible wait:
                            # - Wakes immediately (<1ms) when live speech arrives.
                            # - For visual animations, collects a compact multi-frame motion burst rather than aborting on 1 frame.
                            t_w0 = time.perf_counter()
                            wait_ms = max(50, min(int(cmd.args.get("ms", 500)), 2500))
                            if not self._live_speech_event.is_set() and not self._cancel_event.is_set():
                                if not self._live_stream_frames and not self._live_stream_notes:
                                    self._live_stream_event.clear()
                                    try:
                                        await asyncio.wait_for(self._live_stream_event.wait(), timeout=wait_ms / 1000.0)
                                    except TimeoutError:
                                        pass
                                    # If woken by visual motion (not speech), allow up to 180ms coalesce to capture trajectory frames
                                    rem_s = (wait_ms / 1000.0) - (time.perf_counter() - t_w0)
                                    if not self._live_speech_event.is_set() and self._live_stream_frames and rem_s > 0.04:
                                        try:
                                            await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(0.18, rem_s))
                                        except TimeoutError:
                                            pass
                                elif self._live_stream_frames:
                                    # Ongoing continuous animation: observe up to min(wait_ms, 550ms), waking instantly on speech
                                    try:
                                        await asyncio.wait_for(self._live_speech_event.wait(), timeout=min(wait_ms, 550) / 1000.0)
                                    except TimeoutError:
                                        pass
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                elapsed_ms=(time.perf_counter() - t_w0) * 1000.0,
                            )
                        else:
                            if (
                                pre_ax_task is not None
                                and ax_state["before"] is None
                                and cmd.verb.lower() not in LOCAL_CONFIRMED_VERBS
                                and cmd.verb.lower() not in NON_ACTION_VERBS
                            ):
                                try:
                                    ax_state["before"] = await pre_ax_task
                                except Exception:
                                    ax_state["before"] = None
                            res = await self.executor.execute(cmd, self._latest_frame)
                        step_results.append(res)
                        await self._emit("action.result", step=step, **res.to_dict())
                        perf.perf_event(
                            "action.result",
                            step=step,
                            verb=cmd.verb,
                            ok=bool(res.ok),
                            elapsed_ms=round(float(res.elapsed_ms or 0.0), 1),
                            has_error=bool(res.error),
                        )
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=step, source="fast", text=str(cmd.args["text"]).strip())

                worker = asyncio.create_task(executor_worker())
                try:
                    barge_interrupted_step = False
                    if step == 1 and instant_clear:
                        raw_chunks.append(instant_clear.raw)
                        cmd_queue.put_nowait(instant_clear)
                    else:
                        while True:
                            try:
                                async for delta in self.llm.stream_fast_action(action_messages):
                                    if self._cancel_event.is_set():
                                        break
                                    raw_chunks.append(delta)
                                    for cmd in parser.feed(delta):
                                        cmd_queue.put_nowait(cmd)
                                break
                            except LLMRequestCancelled:
                                if self._barge_resume_ev is None:
                                    raise
                                # VAD barge-in paused the engine: discard the unfinished generation
                                while True:
                                    try:
                                        cmd_queue.get_nowait()
                                    except asyncio.QueueEmpty:
                                        break
                                raw_chunks.clear()
                                parser = LineActionParser()
                                await self._await_barge_resume(context="fast_stream")
                                if step_results:
                                    # actions already executed before the pause: never regenerate them (no duplicates)
                                    barge_interrupted_step = True
                                    exec_lines = [r.command.raw for r in step_results if r.command.verb != "noop"]
                                    raw_chunks.append(
                                        ("\n".join(exec_lines) + "\n# interrupted by barge-in") if exec_lines else "# interrupted by barge-in"
                                    )
                                    break
                                perf.perf_event("barge_in.retry_request", step=step)
                                continue
                        if not self._cancel_event.is_set() and not barge_interrupted_step:
                            for cmd in parser.flush():
                                cmd_queue.put_nowait(cmd)
                    cmd_queue.put_nowait(None)
                    await worker
                except BaseException:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    # Lossless interrupt commit: record already-executed lines so KV cache & action state stay intact!
                    executed_lines = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    partial_reply = (
                        "\n".join(executed_lines) + "\n# interrupted by user"
                        if executed_lines
                        else "# interrupted by user before any action executed"
                    )
                    self.history.log_actions(step, partial_reply, step_results, ttft_ms=self.llm.last_ttft_ms)
                    if not ephemeral_probe or executed_lines:
                        if ephemeral_probe:
                            _commit_ephemeral_user()
                        self.memory.append_assistant(partial_reply, tag=f"fast_interrupted_step_{step}")
                    raise

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                fast_usage = {} if instant_clear and step == 1 else dict(self.llm.last_usage)
                ttft_ms = 0.0 if instant_clear and step == 1 else self.llm.last_ttft_ms
                self.memory.record_usage(fast_usage)
                raw_action_text = "".join(raw_chunks).strip() or "noop"
                self.history.log_actions(step, raw_action_text, step_results, ttft_ms=ttft_ms)
                if task_mem_scope:
                    try:
                        self.task_memory.record_step(
                            raw_action_text, ok=all(r.ok for r in step_results)
                        )
                    except Exception:
                        pass

                # Early partial-speech speculative step: execute at most 1 safe prep action,
                # capture the updated post-action frame, and return immediately without slow reflection.
                if early_partial:
                    executed_safe = [
                        r for r in step_results
                        if r.command.verb.lower() in _EARLY_PARTIAL_SAFE_VERBS
                        and r.command.verb.lower() != "noop"
                        and not r.error
                    ]
                    if executed_safe:
                        _commit_ephemeral_user()
                        self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")
                        acted_any = True
                        if any(r.command.verb not in _OVERLAY_VERBS for r in executed_safe):
                            if self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                                await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)
                            if all(r.command.verb == "wait" for r in executed_safe):
                                self._capture_if_enabled("after_early_action")
                            else:
                                await self._capture_post_action_frame(
                                    "after_early_action",
                                    fresh_after=time.time(),
                                )
                        app_running_early: dict[str, bool] = {}
                        for r in step_results:
                            if r.command.verb.lower() == "open_app":
                                nm = str(r.command.args.get("text", "") or "").strip()
                                if nm:
                                    try:
                                        app_running_early[nm] = await asyncio.to_thread(ax_probe.is_app_running, nm)
                                    except Exception:
                                        app_running_early[nm] = False
                        step_results = assess_step_results(
                            step_results,
                            visual_diff=None,
                            fresh=True,
                            ax_before=None,
                            ax_after=None,
                            app_running=app_running_early if app_running_early else None,
                            min_visible_diff=float(getattr(self.cfg.agent, "effect_min_visible_diff", 0.004)),
                        )
                        final_status = "early_acted"
                    else:
                        final_status = "early_noop"
                    self._partial_stats["acted" if executed_safe else "noop"] += 1
                    perf.perf_event(
                        "speculative.end",
                        status=final_status,
                        safe_actions=len(executed_safe),
                        total_actions=len(step_results),
                    )
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                # Proactive screen watch returning `noop` keeps rolling memory 100% unpolluted (Design 3):
                # frame is still archived on disk in HistoryStore, while KV-cache prefix stays untouched!
                has_real_action = any(r.command.verb != "noop" for r in step_results)
                if proactive_watch and step == 1 and not has_real_action:
                    final_status = "noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                if ephemeral_probe:
                    _commit_ephemeral_user()
                self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")

                if proactive_watch and step == 1 and has_real_action:
                    acted_any = True
                    self._state = "running"
                    self._tasks_processed += 1
                    first_summary = next((r.command.raw for r in step_results if r.command.verb != "noop"), "Proactive assist")
                    await self._emit("task.started", goal=f"[Proactive] {first_summary[:80]}", source="screen_watch")

                had_gui_action = any(
                    r.command.verb not in ("say", "done", "noop", "escalate", *_OVERLAY_VERBS) for r in step_results
                )
                had_overlay = any(r.command.verb in _OVERLAY_VERBS for r in step_results)
                any_overlay_executed_in_task |= had_overlay
                is_pure_wait = bool(step_results) and all(r.command.verb == "wait" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                if had_gui_action:
                    any_gui_executed_in_task = True
                if had_gui_action and not is_pure_wait and self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                    await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)

                post_frame: ScreenFrame | None = None
                post_frame_fresh = True
                if had_gui_action and not (is_pure_wait and self._live_stream_frames):
                    if is_pure_wait:
                        post_frame = self._capture_if_enabled(f"after_step_{step}")
                    else:
                        post_frame, post_frame_fresh = await self._capture_post_action_frame(
                            f"after_step_{step}",
                            fresh_after=time.time(),
                        )
                if had_gui_action and not is_pure_wait and not post_frame_fresh:
                    post_action_stale_note = (
                        "IMPORTANT: the post-action screenshot above could NOT be confirmed as fresh "
                        "(screen stream lagged behind your last action). Do NOT blindly repeat a toggle action "
                        "such as pressing space or clicking play/pause; emit `wait 600` and re-check first.\n"
                    )
                if had_gui_action:
                    # Track the latest GUI action's fresh post-action screen change for the ordinary-operation
                    # deterministic completion check (computed before the pointer marker annotation).
                    diff_base = attach_frame or last_attached_frame
                    if diff_base is not None and post_frame is not None and post_frame_fresh:
                        try:
                            last_gui_diff = self._visual_diff_ratio(diff_base.jpeg_bytes, post_frame.jpeg_bytes)
                        except Exception:
                            last_gui_diff = None
                    else:
                        last_gui_diff = None
                    last_gui_fresh = bool(post_frame_fresh)
                    last_gui_changed = bool(
                        last_gui_fresh
                        and last_gui_diff is not None
                        and last_gui_diff >= float(self.cfg.agent.reflect_fast_accept_min_diff)
                    )

                # --- Phase 1 strict effect + evidence classification (post-action observation) ---
                ax_after: dict[str, Any] | None = None
                step_effect_diff = last_gui_diff if had_gui_action else None
                if (
                    bool(getattr(self.cfg.agent, "effect_ax_probe", True))
                    and had_gui_action
                    and not is_pure_wait
                ):
                    try:
                        ax_after = await asyncio.to_thread(ax_probe.focus_snapshot)
                    except Exception:
                        ax_after = None
                app_running: dict[str, bool] = {}
                for r in step_results:
                    if r.command.verb.lower() == "open_app":
                        nm = str(r.command.args.get("text", "") or "").strip()
                        if nm:
                            try:
                                app_running[nm] = await asyncio.to_thread(ax_probe.is_app_running, nm)
                            except Exception:
                                app_running[nm] = False
                if step_results:
                    step_results = assess_step_results(
                        step_results,
                        visual_diff=step_effect_diff,
                        fresh=(last_gui_fresh if had_gui_action else True),
                        ax_before=ax_state.get("before"),
                        ax_after=ax_after,
                        app_running=app_running if app_running else None,
                        min_visible_diff=float(getattr(self.cfg.agent, "effect_min_visible_diff", 0.004)),
                    )
                    for r in step_results:
                        try:
                            perf.perf_event(
                                "action.effect",
                                step=step,
                                verb=r.command.verb,
                                ok=bool(r.ok),
                                effect=r.effect,
                                visual_diff=(r.evidence or {}).get("visual_diff"),
                                readback=(r.evidence or {}).get("readback"),
                            )
                        except Exception:
                            pass
                    try:
                        effect_counts: dict[str, int] = {}
                        for rr in step_results:
                            effect_counts[rr.effect] = effect_counts.get(rr.effect, 0) + 1
                        self.trajectory.record(
                            "step.actions",
                            turn_id=traj_turn_id,
                            trace_id=traj_trace_id,
                            step=step,
                            signature=step_signature(step_results),
                            actions=[r.to_dict() for r in step_results],
                            fast_ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
                            fast_usage=fast_usage,
                            visual_diff=round(float(step_effect_diff), 4) if step_effect_diff is not None else None,
                            fresh=bool(last_gui_fresh) if had_gui_action else True,
                            effect_counts=effect_counts,
                        )
                    except Exception:
                        pass
                marker_pt: tuple[int, int] | None = None
                if post_frame is not None and had_gui_action and not is_pure_wait:
                    post_frame, marker_pt = self._annotate_pointer_marker(
                        post_frame,
                        step_results,
                        coord_space=self.cfg.agent.coord_space,
                    )
                # P0-6/P2: when the post-action screenshot did not visibly change vs the last attached
                # frame, do not append a duplicate image to the reflect prompt; reference the existing seq.
                reflect_frame = post_frame
                reflect_frame_warning = post_action_stale_note
                if (
                    self.cfg.agent.reflect_reuse_unchanged_frame
                    and had_gui_action
                    and not is_pure_wait
                    and post_frame is not None
                    and post_frame_fresh
                    and diff_base is not None
                    and last_gui_diff is not None
                    and last_gui_diff <= float(self.cfg.agent.reflect_unchanged_diff)
                ):
                    reflect_frame = None
                    unchanged_note = (
                        f"Screen unchanged since previously attached screenshot seq={diff_base.seq} "
                        f"(new capture seq={post_frame.seq} archived in {self.history.history_path}); "
                        "use the previously attached screenshot for verification.\n"
                    )
                    reflect_frame_warning = (
                        f"{reflect_frame_warning}\n" if reflect_frame_warning else ""
                    ) + unchanged_note
                    perf.perf_event(
                        "reflect.image_skipped",
                        step=step,
                        seq=post_frame.seq,
                        ref_seq=diff_base.seq,
                        diff_ratio=round(float(last_gui_diff), 4),
                    )
                burst_action_results.extend(step_results)

                step_sig = step_signature(step_results)
                no_progress_hit = False
                if is_pure_wait:
                    # Consecutive `wait` steps are normal when observing live motion; allow extended fast observation
                    # while frames are actively changing so slow reflection never interrupts mid-animation.
                    consecutive_waits += 1
                    cycle_len = 0
                    active_motion_now = had_live_motion or bool(self._live_stream_frames) or (attach_frame is not None and step > 1)
                    wait_cap = 16 if (had_live_motion or bool(self._live_stream_frames)) else 8
                    repeated_same_action = consecutive_waits >= wait_cap
                    if active_motion_now and burst_steps >= self.cfg.agent.fast_burst_max_steps - 1 and consecutive_waits < wait_cap:
                        burst_steps = max(1, self.cfg.agent.fast_burst_max_steps - 2)
                else:
                    consecutive_waits = 0
                    if had_gui_action and step_sig:
                        recent_signatures.append(step_sig)
                        if len(recent_signatures) > 8:
                            recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    if had_gui_action:
                        step_made_progress = any(
                            r.effect in (EFFECT_CONFIRMED, EFFECT_VISIBLE_CHANGE) for r in step_results
                        ) or had_live_motion
                        if step_made_progress:
                            no_progress_streak = 0
                        else:
                            no_progress_streak += 1
                    no_progress_hit = no_progress_streak >= max(
                        1, int(getattr(self.cfg.agent, "no_progress_streak_limit", 3))
                    )
                    repeated_same_action = cycle_len > 0

                fast_emitted_done = any(r.command.verb == "done" for r in step_results)
                fast_stopped = (
                    (not step_results)
                    or fast_emitted_done
                    or fast_escalated
                    or (not had_gui_action)
                    or repeated_same_action
                    or no_progress_hit
                    or barge_interrupted_step
                    or (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps))
                    or (step >= self.cfg.agent.max_steps_per_task)
                )

                if not fast_stopped:
                    # Keep running in the ultra-fast no-CoT closed loop until Fast finishes, loops, or hits burst cap!
                    pending_fast_frame = post_frame
                    summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else f'ERR({r.error})'} [{r.effect}]" for r in step_results
                    )
                    if marker_pt is not None:
                        summary += f" (red crosshair marks exact landing point {marker_pt[0]}, {marker_pt[1]})"
                    pending_fast_summary = summary
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                # Smart reflection policy:
                #   - A successful overlay-only turn is complete even in always-reflect mode.
                #   - For ANY task that executed GUI actions (or had errors/loops/empty stop), ALWAYS call
                #     the Slow Planner/Verifier once the fast loop stops so complex tasks never end prematurely!
                had_error = any(not r.ok for r in burst_action_results)
                hit_burst_cap = (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps)) and not fast_emitted_done
                empty_stop = not step_results
                fast_gave_up_noop = (not has_real_action) and (not proactive_watch)
                # Phase 1: a `say`-only turn WITHOUT `done` is an incomplete fast protocol reply
                # (e.g. the model narrates "正在创建文件..." without acting). Never treat it as a
                # finished answer: route to the slow verifier unless the plan came from a prior reflection.
                say_only_unconfirmed = (
                    (not any_gui_executed_in_task)
                    and not fast_emitted_done
                    and not fast_escalated
                    and not from_reflect
                    and not proactive_watch
                    and not had_error
                    and not repeated_same_action
                    and not no_progress_hit
                    and not hit_burst_cap
                    and not empty_stop
                )
                needs_reflect = (
                    self.cfg.agent.reflect_mode.lower() == "always"
                    or any_gui_executed_in_task
                    or fast_escalated
                    or fast_gave_up_noop
                    or had_error
                    or repeated_same_action
                    or no_progress_hit
                    or hit_burst_cap
                    or empty_stop
                    or say_only_unconfirmed
                )

                # ScreenCaptureKit excludes our HUD, so the reflector cannot verify it visually.
                if (
                    any_overlay_executed_in_task
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                    and (fast_emitted_done or (not had_gui_action and had_overlay))
                ):
                    needs_reflect = False

                # Proactive screen-watch pure commentary/alert (`say` without GUI clicks/errors/escalate):
                # `say "..."` already streamed immediately to the user (0ms added alert latency).
                # Design 2: when the user has prior active requests in this session, run low-think System 2
                # state cleanup right after speaking to remove ONLY the fulfilled alert while preserving
                # every unfinished outer/nested watch task verbatim!
                if (
                    proactive_watch
                    and has_real_action
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                ):
                    spoken_lines = [
                        str(r.command.args.get("text", "")).strip()
                        for r in step_results
                        if r.command.verb == "say" and str(r.command.args.get("text", "")).strip()
                    ]
                    if spoken_lines and self._user_request_count > 0 and not self._cancel_event.is_set():
                        cleanup = await self.reflector.cleanup_proactive_state(
                            spoken_summary="\n".join(spoken_lines),
                            current_watches=list(self._active_watch_items),
                            memory=self.memory,
                            step=step,
                        )
                        self._active_watch_items = (
                            list(cleanup.remaining_active_watches) if cleanup.should_keep_watching else []
                        )
                        await self._emit(
                            "reflection.state_cleanup",
                            step=step,
                            resolved_items=cleanup.resolved_items,
                            remaining_active_watches=list(self._active_watch_items),
                            should_keep_watching=cleanup.should_keep_watching,
                            elapsed_ms=round(cleanup.elapsed_ms, 1),
                        )
                    needs_reflect = False

                # P0-7 ordinary-operation lightweight completion check: when the fast model explicitly emits
                # `done`, every action succeeded (ordinary verbs, no escalate), and the fresh post-action
                # screenshot visibly changed (expected screen change), deterministic checks pass and the
                # slow LLM reflect is skipped (near-zero reflect blocking). Failures, loops, no visible screen
                # change, uncertain/noop, burst cap, or disabled config keep lightweight/full LLM reflect.
                fast_accept_diff = last_gui_diff
                fast_accepted = False
                if needs_reflect and self.cfg.agent.reflect_fast_accept:
                    ordinary_verbs = frozenset({
                        "click", "double_click", "right_click", "move", "scroll", "type", "press",
                        "hotkey", "wait", "open_app", "open_url", "say", "done", "noop",
                    })
                    # Phase 1: screenshot change alone can NEVER approve completion. When
                    # `fast_accept_requires_confirmed` is on, every GUI action must carry read-back
                    # confirmed evidence (AX value/focus/app running); otherwise run the LLM reflect.
                    if bool(getattr(self.cfg.agent, "fast_accept_requires_confirmed", True)):
                        completion_evidence_ok = has_confirmed_gui_evidence(burst_action_results)
                    else:
                        completion_evidence_ok = bool(last_gui_changed and fast_accept_diff is not None)
                    fast_accepted = bool(
                        fast_emitted_done
                        and not had_error
                        and consecutive_waits < 6
                        and not fast_escalated
                        and not fast_gave_up_noop
                        and not repeated_same_action
                        and not no_progress_hit
                        and not hit_burst_cap
                        and not empty_stop
                        and bool(burst_action_results)
                        and all(r.ok and not r.error for r in burst_action_results)
                        and all(r.command.verb.lower() in ordinary_verbs for r in burst_action_results)
                        and any(r.command.verb not in ("say", "done", "noop", *_OVERLAY_VERBS) for r in burst_action_results)
                        and completion_evidence_ok
                    )
                    if fast_accepted:
                        perf.perf_event(
                            "reflect.fast_accept", step=step,
                            diff_ratio=round(float(fast_accept_diff or 0.0), 4),
                            actions=len(burst_action_results),
                            evidence="confirmed",
                        )
                        needs_reflect = False

                if not needs_reflect:
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    final_status = "completed"
                    break

                # ============================================================
                # (b) POST-BURST LOW-THINK PLANNER & VERIFIER PHASE:
                #     Verifies completion quality and produces an ordered
                #     milestone plan that persists across the next fast burst!
                #     Records changed live frames in background while thinking
                #     so real-time dynamic apps/games have ZERO visual blind spots.
                # ============================================================
                if cycle_len > 0:
                    loop_note = (
                        f"Fast executor entered a {cycle_len}-step repeating loop ({' -> '.join(recent_signatures[-cycle_len:])}). "
                        "Abandon this failing sequence and choose a completely different strategy toward the main goal."
                    )
                elif plan_repeat_streak >= 1:
                    loop_note = (
                        f"The previous reflection plan was re-issued verbatim {plan_repeat_streak + 1} times without any "
                        "confirmed action effect (oscillating toggle / blind retry). Do NOT repeat that plan: inspect the "
                        "fresh screenshot, verify the actual widget state, and either choose a different strategy or "
                        "report the failure honestly via say + done. Never claim success without verified evidence."
                    )
                elif no_progress_hit:
                    loop_note = (
                        f"Fast executor performed {no_progress_streak} consecutive GUI steps with NO visible screen change "
                        f"and NO confirmed effect (latest: {recent_signatures[-1] if recent_signatures else 'n/a'}). "
                        "Do NOT repeat the same click/type/scroll; inspect the screen, reconsider coordinates/targets, or switch strategy."
                    )
                elif consecutive_waits >= 6:
                    loop_note = (
                        f"Fast executor waited {consecutive_waits} consecutive steps without acting. "
                        "Check the latest screen state and decide whether to act now or conclude."
                    )
                elif fast_gave_up_noop:
                    loop_note = (
                        "Fast executor emitted `noop` without answering or acting on the user's direct request. "
                        "Do not leave a user request unanswered: set task_completed=false, should_continue=true, and instruct the fast executor to reply via `say \"...\"` + `done` or perform the requested action."
                    )
                else:
                    loop_note = ""

                if post_frame is None and self._live_stream_frames:
                    drained_pre_reflect = self._drain_live_frames(label=f"pre_reflect_{step}")
                    if drained_pre_reflect:
                        post_frame = drained_pre_reflect[-1]

                think_captured_frames: list[ScreenFrame] = []
                think_stop = asyncio.Event()

                async def _record_frames_during_think() -> None:
                    interval_s = max(0.18, self.cfg.agent.think_frame_interval_ms / 1000.0)
                    last_raw_bytes: bytes | None = self._latest_frame.jpeg_bytes if self._latest_frame is not None else None
                    while not think_stop.is_set() and not self._cancel_event.is_set():
                        if not self._live_stream_frames:
                            self._live_stream_event.clear()
                            try:
                                await asyncio.wait_for(self._live_stream_event.wait(), timeout=interval_s)
                            except TimeoutError:
                                pass
                        if think_stop.is_set() or self._cancel_event.is_set():
                            break
                        candidates: list[ScreenFrame] = []
                        if self._live_stream_frames:
                            candidates.extend(self._live_stream_frames)
                            self._live_stream_frames.clear()
                        elif self._frame_provider is not None:
                            try:
                                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                                if cand is not None:
                                    candidates.append(cand)
                            except Exception:
                                pass
                        for cand in candidates:
                            if cand.jpeg_bytes == last_raw_bytes:
                                continue
                            ratio = await asyncio.to_thread(self._visual_diff_ratio, last_raw_bytes, cand.jpeg_bytes)
                            if ratio < 0.015:
                                continue
                            last_raw_bytes = cand.jpeg_bytes
                            prev_seq = self._frame_seq
                            saved = self._ingest_live_frame(cand, label="during_think")
                            if saved.seq != prev_seq:
                                think_captured_frames.append(saved)

                think_recorder = asyncio.create_task(_record_frames_during_think())
                try:
                    # P0-7/P0-6: ordinary successful steps use prefix-sharing lightweight reflect; any failure,
                    # loop, forced stop, uncertainty or non-lightweight config keeps the full thinking reflect.
                    full_reflect = bool(
                        not self.cfg.agent.reflect_lightweight
                        or had_error
                        or loop_note
                        or plan_repeat_streak >= 1
                        or fast_escalated
                        or fast_gave_up_noop
                        or repeated_same_action
                        or no_progress_hit
                        or hit_burst_cap
                        or empty_stop
                        or any(
                            (not r.ok) or bool(r.error) or r.command.verb == "escalate"
                            for r in burst_action_results
                        )
                    )
                    await self._emit("reflection.started", step=step)
                    t_ref = time.monotonic()
                    perf.perf_event(
                        "reflect.start", step=step, images=(1 if reflect_frame is not None else 0),
                        reflect_mode="full" if full_reflect else "lightweight",
                        image_skipped=bool(reflect_frame is None and post_frame is not None),
                    )
                    report = await self.reflector.evaluate(
                        coord_space=self.cfg.agent.coord_space,
                        goal=goal,
                        step=step,
                        action_results=burst_action_results,
                        memory=self.memory,
                        post_action_frame=reflect_frame,
                        history_path=str(self.history.history_path),
                        loop_note=loop_note,
                        frame_warning=reflect_frame_warning,
                        history_bounds=self.history.time_bounds(),
                        session_index=self.history.session_index(),
                        lightweight=not full_reflect,
                    )
                    try:
                        _ru = report.usage if isinstance(getattr(report, "usage", None), dict) else {}
                        _rd = _ru.get("prompt_tokens_details") if isinstance(_ru.get("prompt_tokens_details"), dict) else {}
                        perf.perf_event(
                            "reflect.end",
                            step=step,
                            reflect_mode="full" if full_reflect else "lightweight",
                            elapsed_ms=round((time.monotonic() - t_ref) * 1000.0, 1),
                            model_elapsed_ms=round(float(getattr(report, "elapsed_ms", 0.0) or 0.0), 1),
                            should_continue=bool(report.decision.should_continue),
                            task_completed=bool(report.decision.task_completed),
                            prompt_tokens=_ru.get("prompt_tokens"),
                            cached_tokens=_rd.get("cached_tokens"),
                            completion_tokens=_ru.get("completion_tokens"),
                        )
                    except Exception:
                        pass
                    burst_confirmed_evidence = has_confirmed_gui_evidence(burst_action_results)
                    burst_action_results = []
                    burst_steps = 0
                    # Keep action signatures across bursts within the turn: oscillation cycles that
                    # span a reflect boundary (hover -> click -> say loops) must stay detectable.
                    # The list is bounded to the last 8 signatures at append time.
                    consecutive_waits = 0
                    no_progress_streak = 0
                    from_reflect = True
                    try:
                        self.trajectory.record(
                            "reflection",
                            turn_id=traj_turn_id,
                            trace_id=traj_trace_id,
                            step=step,
                            mode="full" if full_reflect else "lightweight",
                            elapsed_ms=round(float(getattr(report, "elapsed_ms", 0.0) or 0.0), 1),
                            decision=report.decision.model_dump(),
                            usage=report.usage,
                            loop_note=loop_note[:300] if loop_note else None,
                        )
                    except Exception:
                        pass
                    if report.evicted_before_call:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                    decision = report.decision
                    self._last_reflection = decision
                    self.history.log_reflection(
                        step,
                        decision,
                        elapsed_ms=report.elapsed_ms,
                        reasoning_preview=report.reasoning_content,
                    )
                    if task_mem_scope:
                        try:
                            plan_txt = (decision.next_action_plan or "").strip()
                            reason_txt = str(getattr(decision, "reason", "") or "").strip()
                            self.task_memory.record_facts(
                                f"{reason_txt}\n{plan_txt}", source="reflection"
                            )
                            if plan_txt:
                                last_outcome_text = plan_txt[:200]
                        except Exception:
                            pass

                    # Slow-model tool loop: supports BOTH interval history recall (actions + screenshots)
                    # AND controlled local bash execution (`run_bash ...`), strictly Append-Only for 100% KV hit.
                    tool_rounds = 0
                    max_tool_rounds = max(1, int(self.cfg.agent.slow_max_tool_rounds))
                    while decision.should_continue and tool_rounds < max_tool_rounds:
                        recall_req = parse_recall_directive(decision.next_action_plan)
                        bash_cmd = (
                            parse_bash_directive(decision.next_action_plan)
                            if (recall_req is None and self.cfg.agent.allow_slow_bash)
                            else None
                        )
                        if recall_req is None and bash_cmd is None:
                            break
                        tool_rounds += 1
                        if recall_req is not None:
                            await self._emit("history.recalling", step=step, request=decision.next_action_plan[:80])
                            recalled = self.history.recall_window(
                                recall_req["start"],
                                recall_req["end"],
                                last_seconds=recall_req["last_seconds"],
                                keyword=recall_req["keyword"],
                                range_kind=recall_req.get("range_kind"),
                                range_start=recall_req.get("range_start"),
                                range_end=recall_req.get("range_end"),
                            )
                            self.history.log_recall(recalled)
                            await self._emit(
                                "history.recalled",
                                step=step,
                                range=recalled.range_desc or f"{recalled.start_ts_str}..{recalled.end_ts_str}",
                                keyword=recalled.keyword,
                                matched_lines=recalled.total_matched_lines,
                                attached_frames=len(recalled.frames),
                            )
                            report = await self.reflector.evaluate_with_recall(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                recalled=recalled,
                                history_path=str(self.history.history_path),
                                recall_index=tool_rounds,
                            )
                        else:
                            assert bash_cmd is not None
                            await self._emit("bash.started", step=step, command=bash_cmd)
                            safety = classify_bash_command(bash_cmd)
                            try:
                                perf.perf_event("safety.bash", step=step, command=bash_cmd[:200], **safety.to_dict())
                            except Exception:
                                pass
                            if safety.outcome == "allow":
                                bash_res = await run_safe_bash(
                                    bash_cmd,
                                    cwd=self.history.session_dir,
                                    timeout_s=self.cfg.agent.slow_bash_timeout_s,
                                )
                            else:
                                reason_txt = f"{safety.outcome}: {safety.reason}"
                                bash_res = BashExecResult(
                                    command=bash_cmd,
                                    exit_code=-1,
                                    stdout="",
                                    stderr=reason_txt,
                                    elapsed_ms=0.0,
                                    blocked=True,
                                    block_reason=reason_txt,
                                )
                            self.history.log_bash(
                                bash_res.command,
                                exit_code=bash_res.exit_code,
                                elapsed_ms=bash_res.elapsed_ms,
                                stdout=bash_res.stdout,
                                stderr=bash_res.stderr,
                                blocked=bash_res.blocked,
                            )
                            await self._emit(
                                "bash.result",
                                step=step,
                                command=bash_res.command,
                                exit_code=bash_res.exit_code,
                                blocked=bash_res.blocked,
                                timed_out=bash_res.timed_out,
                                elapsed_ms=round(bash_res.elapsed_ms, 1),
                            )
                            try:
                                self.trajectory.record(
                                    "bash.result",
                                    turn_id=traj_turn_id,
                                    trace_id=traj_trace_id,
                                    step=step,
                                    command=bash_res.command[:300],
                                    exit_code=bash_res.exit_code,
                                    blocked=bool(bash_res.blocked),
                                    timed_out=bool(bash_res.timed_out),
                                    elapsed_ms=round(bash_res.elapsed_ms, 1),
                                    effect="confirmed" if (bash_res.exit_code == 0 and not bash_res.blocked) else "error",
                                )
                            except Exception:
                                pass
                            report = await self.reflector.evaluate_with_bash(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                bash_result=bash_res,
                                tool_index=tool_rounds,
                            )
                        if report.evicted_before_call:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        decision = report.decision
                        self._last_reflection = decision
                        self.history.log_reflection(
                            step,
                            decision,
                            elapsed_ms=report.elapsed_ms,
                            reasoning_preview=report.reasoning_content,
                        )
                finally:
                    think_stop.set()
                    think_recorder.cancel()
                    await asyncio.gather(think_recorder, return_exceptions=True)

                # Grab any final post-think frames if the screen actually changed meaningfully while thinking
                if self._live_stream_frames:
                    for saved_end in self._drain_live_frames(label="during_think"):
                        if not think_captured_frames or saved_end.seq != think_captured_frames[-1].seq:
                            think_captured_frames.append(saved_end)
                elif self._frame_provider is not None and not decision.task_completed and decision.should_continue:
                    try:
                        end_cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    except Exception:
                        end_cand = None
                    if end_cand is not None:
                        prev_b = (think_captured_frames[-1] if think_captured_frames else self._latest_frame)
                        ratio = await asyncio.to_thread(
                            self._visual_diff_ratio,
                            prev_b.jpeg_bytes if prev_b is not None else None,
                            end_cand.jpeg_bytes,
                        )
                        if ratio >= 0.015:
                            prev_seq = self._frame_seq
                            saved_end = self._ingest_live_frame(end_cand, label="during_think")
                            if saved_end.seq != prev_seq:
                                think_captured_frames.append(saved_end)
                post_think_frames = think_captured_frames

                ctx_stats = self.memory.stats()
                await self._emit(
                    "reflection.json",
                    step=step,
                    decision=decision.model_dump(),
                    elapsed_ms=round(report.elapsed_ms, 1),
                    usage=report.usage,
                    has_reasoning=bool(report.reasoning_content),
                )
                await self._emit("context.stats", **ctx_stats)

                all_steps.append({
                    "step": step,
                    "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "fast_usage": fast_usage,
                    "actions": [r.to_dict() for r in step_results],
                    "reflection": decision.model_dump(),
                    "reflection_elapsed_ms": round(report.elapsed_ms, 1),
                    "reflection_usage": report.usage,
                })

                if decision.task_completed:
                    # If the slow model returned `task_completed=true` WITH a user-facing `say "..."` in
                    # `next_action_plan` (e.g. right after `run_bash` or `recall_history`), deliver that
                    # bubble directly to the user so the answer is never silently dropped!
                    plan_txt = (decision.next_action_plan or "").strip()
                    if plan_txt:
                        say_cmd = parse_action_line(plan_txt.splitlines()[0])
                        if say_cmd is not None and say_cmd.verb == "say" and say_cmd.args.get("text"):
                            say_text = str(say_cmd.args["text"])
                            await self._emit("assistant.reply", step=step, text=say_text)
                            await self._emit("action.emit", step=step, raw=say_cmd.raw, verb=say_cmd.verb, args=say_cmd.args)
                            say_res = await self.executor.execute(say_cmd, post_frame or initial_frame)
                            await self._emit("action.result", step=step, **say_res.to_dict())
                            self.history.log_actions(step, say_cmd.raw, [say_res])
                            if task_mem_scope:
                                try:
                                    self.task_memory.record_step(say_cmd.raw, ok=say_res.ok)
                                    last_outcome_text = say_text[:200]
                                except Exception:
                                    pass
                    final_status = "completed"
                    break
                if not decision.should_continue:
                    final_status = "paused"
                    break
                new_plan_norm = str(decision.next_action_plan or "").strip()
                if new_plan_norm and new_plan_norm == last_reflect_plan and not burst_confirmed_evidence:
                    plan_repeat_streak += 1
                else:
                    plan_repeat_streak = 0
                last_reflect_plan = new_plan_norm
                active_plan = decision.next_action_plan
                self._active_plan = str(active_plan or "")

            # Once model output stops, proactively rollover if >= idle watermark & warm-prefill KV cache!
            if final_status != "stopped":
                if (
                    self._should_prune_old_images()
                    and not early_partial
                    and not proactive_watch
                    and self.memory.stats()["attached_images"] > 6
                ):
                    self.memory.prune_old_images(keep_recent_frames=3)
                if self.memory.should_idle_rollover():
                    if self.memory.rollover_for_prefill():
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                self._schedule_background_prefill()

            result = {
                "status": final_status,
                "goal": goal,
                "total_steps": step,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
                "context": self.memory.stats(),
            }
            if acted_any:
                await self._emit("task.completed", status=final_status, goal=goal, total_steps=step)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            final_status = "error"
            await self._emit("error", message=str(exc), goal=goal, step=step)
            if acted_any:
                await self._emit("task.completed", status="error", goal=goal, total_steps=step)
            return {
                "status": "error",
                "goal": goal,
                "total_steps": step,
                "error": str(exc),
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "context": self.memory.stats(),
            }
        finally:
            if task_mem_scope:
                try:
                    self.task_memory.finish_task(final_status, outcome=last_outcome_text)
                except Exception:
                    pass
            self._barge_paused = False
            self._barge_resume_ev = None
            self._turn_ctx = {}
            try:
                turn_elapsed_ms = round((time.monotonic() - getattr(self, "_turn_mono", time.monotonic())) * 1000.0, 1)
                perf.perf_event(
                    "turn.end",
                    elapsed_ms=turn_elapsed_ms,
                    cancelled=bool(self._cancel_event.is_set()),
                )
                self.trajectory.record(
                    "turn.end",
                    turn_id=traj_turn_id,
                    trace_id=traj_trace_id,
                    session_id=self.session_id,
                    status=final_status,
                    total_steps=step,
                    elapsed_ms=turn_elapsed_ms,
                    cancelled=bool(self._cancel_event.is_set()),
                )
            except Exception:
                pass
            self._active_plan = ""
            if acted_any:
                self.last_action_finished_at = time.monotonic()
            self._state = "idle"
            self._current_goal = None
            queued = self._pending_partial_text
            if early_partial and queued and not self._cancel_event.is_set():
                self._pending_partial_text = None
                self._partial_requeue_task = asyncio.create_task(self.submit_partial_speech(queued, wait=False))

    async def aclose(self) -> None:
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        await self.stop_current(reason="shutdown")
        if self._owns_llm:
            if hasattr(self.llm, "aclose"):
                await self.llm.aclose()
        elif hasattr(self.llm, "release_remote_session"):
            await self.llm.release_remote_session()  # type: ignore[attr-defined]
        if self._owns_asr and hasattr(self.asr, "aclose"):
            await self.asr.aclose()  # type: ignore[attr-defined]
        try:
            self.trajectory.close()
        except Exception:
            pass
