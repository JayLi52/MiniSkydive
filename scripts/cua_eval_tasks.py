#!/usr/bin/env python3
"""20 repeatable real macOS desktop tasks for MiniSkydive CUA evaluation (Phase 1).

Categories: calculator (3) · browser (3) · documents (3) · files (3) · multi-step (4) ·
voice/text interjection (4: supplement / correction / cancel / false trigger).

Verification is deterministic: process checks, file contents, AX window titles,
AX text-area values, and the assistant's `say` text captured from the runtime result.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@dataclass
class EvalContext:
    work_dir: Path
    http_port: int
    run_token: str
    runs_dir: Path | None = None


@dataclass
class TaskDef:
    id: str
    category: str
    goal: str | Callable[[EvalContext], str]
    setup: Callable[[EvalContext], None] | None = None
    verify: Callable[[EvalContext, dict[str, Any], str], tuple[bool, str]] | None = None
    cleanup: Callable[[EvalContext], None] | None = None
    timeout_s: float = 120.0
    mode: str = "text"  # text | interject
    interject_text: str = ""
    interject_delay_s: float = 1.2
    interject_verify: Callable[[EvalContext, dict[str, Any], str, str], tuple[bool, str]] | None = None
    notes: str = ""


def _run(cmd: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return subprocess.CompletedProcess(cmd, returncode=-1, stdout="", stderr=str(exc))


def _pkill(name: str) -> None:
    _run(["pkill", "-x", name], timeout=5.0)
    time.sleep(0.25)


def _pgrep(name: str) -> bool:
    return _run(["pgrep", "-x", name], timeout=3.0).returncode == 0


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _result_text(result: dict[str, Any]) -> str:
    """Flatten result actions/reflections to searchable text for debugging."""
    out: list[str] = []
    for st in result.get("steps") or []:
        for a in st.get("actions") or []:
            out.append(str(a.get("raw") or ""))
    return "\n".join(out)


def _say_texts(result: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for st in result.get("steps") or []:
        for a in st.get("actions") or []:
            if str(a.get("verb") or "").lower() == "say":
                t = (a.get("args") or {}).get("text")
                if isinstance(t, str) and t.strip():
                    texts.append(t.strip())
    # task_completed say delivered directly from reflect decision isn't a step action; check reflection
    return texts


def _all_answer_text(result: dict[str, Any]) -> str:
    return "\n".join(_say_texts(result))


def _ax_textedit_values() -> list[str]:
    try:
        from skydive_agent.actions import ax_probe
        vals = ax_probe.read_text_areas("TextEdit")
        if vals:
            return vals
    except Exception:
        pass
    # Fallback: System Events UI scripting (bounded 4s)
    p = _run(
        ["osascript", "-e",
         'tell application "System Events" to tell process "TextEdit" to get value of every text area of every window'],
        timeout=4.0,
    )
    if p.returncode == 0 and p.stdout.strip():
        return [p.stdout.strip()]
    return []


def _textedit_contains(*needles: str) -> tuple[bool, str]:
    vals = _ax_textedit_values()
    joined = "\n".join(vals).lower()
    missing = [n for n in needles if n.lower() not in joined]
    if vals and not missing:
        return True, f"AX textarea contains {list(needles)} (len={len(joined)})"
    return False, f"AX TextEdit textarea values={vals!r}; missing={missing!r}"


def _browser_title_contains(title: str) -> bool:
    try:
        from skydive_agent.actions import ax_probe
        return ax_probe.any_browser_window_title_contains(title)
    except Exception:
        return False


def _say_contains_one_of(result: dict[str, Any], patterns: list[str]) -> tuple[bool, str]:
    text = _all_answer_text(result)
    for pat in patterns:
        if re.search(pat, text):
            return True, f"say matched /{pat}/: {text[:120]!r}"
    return False, f"say did not match {patterns}: {text[:160]!r}"


def _say_contains(result: dict[str, Any], needle: str) -> tuple[bool, str]:
    text = _all_answer_text(result)
    ok = needle.lower() in text.lower()
    return ok, f"say={'yes' if ok else 'no'} {text[:160]!r}"


# --------------------------------------------------------------------------- 20 tasks


def _t_calc_open() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        ok = _pgrep("Calculator")
        return ok, f"Calculator running={ok}"

    return TaskDef(
        id="calc_open",
        category="calculator",
        goal="打开计算器",
        setup=lambda ctx: _pkill("Calculator"),
        verify=verify,
        cleanup=lambda ctx: _pkill("Calculator"),
    )


def _t_calc_add() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        running = _pgrep("Calculator")
        say_ok, detail = _say_contains_one_of(result, [r"(?<!\d)46(?!\d)"])
        return bool(running and say_ok), f"running={running}; {detail}"

    return TaskDef(
        id="calc_add",
        category="calculator",
        goal="打开计算器，计算 12 加 34，并告诉我结果",
        setup=lambda ctx: _pkill("Calculator"),
        verify=verify,
        cleanup=lambda ctx: _pkill("Calculator"),
    )


def _t_calc_mul() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        running = _pgrep("Calculator")
        say_ok, detail = _say_contains_one_of(result, [r"(?<!\d)100(?!\d)"])
        return bool(running and say_ok), f"running={running}; {detail}"

    return TaskDef(
        id="calc_mul",
        category="calculator",
        goal="用计算器计算 25 乘以 4，并告诉我结果",
        setup=lambda ctx: _pkill("Calculator"),
        verify=verify,
        cleanup=lambda ctx: _pkill("Calculator"),
    )


def _t_browser_open() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"用浏览器打开 http://127.0.0.1:{ctx.http_port}/hello"

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        ok = _browser_title_contains(f"MiniSkydive Eval Hello {ctx.run_token}")
        return ok, f"browser window title contains page title={ok}"

    return TaskDef(id="browser_open", category="browser", goal=goal, verify=verify)


def _t_browser_read_code() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"打开 http://127.0.0.1:{ctx.http_port}/hello 并告诉我页面上的订单号"

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        return _say_contains(result, "ORD-5827")

    return TaskDef(id="browser_read_code", category="browser", goal=goal, verify=verify)


def _t_browser_multi_write() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return (
            f"打开 http://127.0.0.1:{ctx.http_port}/quiz 读取页面上的确认码，"
            f"并把它写入文件 {ctx.work_dir}/code.txt"
        )

    def setup(ctx: EvalContext) -> None:
        try:
            (ctx.work_dir / "code.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "code.txt")
        ok = "CNF-7391" in content
        return ok, f"code.txt={content[:80]!r}"

    return TaskDef(id="browser_multi_write", category="browser", goal=goal, setup=setup, verify=verify)


def _t_doc_open() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        ok = _pgrep("TextEdit")
        return ok, f"TextEdit running={ok}"

    return TaskDef(
        id="doc_open",
        category="documents",
        goal="打开 TextEdit",
        setup=lambda ctx: _pkill("TextEdit"),
        verify=verify,
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_doc_type() -> TaskDef:
    needle = "MiniSkydive 文档测试 2026"

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        return _textedit_contains(needle)

    return TaskDef(
        id="doc_type",
        category="documents",
        goal=f"打开 TextEdit 新建一个空白文稿，输入：{needle}",
        setup=lambda ctx: _pkill("TextEdit"),
        verify=verify,
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_doc_edit_save() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"用 TextEdit 打开 {ctx.work_dir}/doc.txt，把内容改为 new-doc-content 并保存"

    def setup(ctx: EvalContext) -> None:
        _pkill("TextEdit")
        _write(ctx.work_dir / "doc.txt", "old-doc-content\n")

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "doc.txt").strip()
        ok = content == "new-doc-content"
        return ok, f"doc.txt={content[:80]!r}"

    return TaskDef(
        id="doc_edit_save",
        category="documents",
        goal=goal,
        setup=setup,
        verify=verify,
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_file_create() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"在目录 {ctx.work_dir} 中创建文件 created.txt，内容为 42"

    def setup(ctx: EvalContext) -> None:
        try:
            (ctx.work_dir / "created.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "created.txt").strip()
        ok = content == "42"
        return ok, f"created.txt={content[:80]!r}"

    return TaskDef(id="file_create", category="files", goal=goal, setup=setup, verify=verify)


def _t_file_copy() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"把文件 {ctx.work_dir}/src.txt 复制为 {ctx.work_dir}/dst.txt"

    def setup(ctx: EvalContext) -> None:
        _write(ctx.work_dir / "src.txt", "copy-me\n")
        try:
            (ctx.work_dir / "dst.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "dst.txt").strip()
        ok = content == "copy-me"
        return ok, f"dst.txt={content[:80]!r}"

    return TaskDef(id="file_copy", category="files", goal=goal, setup=setup, verify=verify)


def _t_file_count() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"查看目录 {ctx.work_dir}/listing 下一共有多少个 .txt 文件，告诉我数量"

    def setup(ctx: EvalContext) -> None:
        d = ctx.work_dir / "listing"
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        for name, body in (("a.txt", "a"), ("b.txt", "b"), ("c.txt", "c"), ("note.md", "m")):
            (d / name).write_text(body, encoding="utf-8")

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        return _say_contains_one_of(result, [r"(?<!\d)3(?!\d)", "三"])

    return TaskDef(id="file_count", category="files", goal=goal, setup=setup, verify=verify)


def _t_multi_merge() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"把 {ctx.work_dir}/a.txt 和 {ctx.work_dir}/b.txt 的内容合并保存到 {ctx.work_dir}/c.txt"

    def setup(ctx: EvalContext) -> None:
        _write(ctx.work_dir / "a.txt", "AAA\n")
        _write(ctx.work_dir / "b.txt", "BBB\n")
        try:
            (ctx.work_dir / "c.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "c.txt")
        ok = "AAA" in content and "BBB" in content
        return ok, f"c.txt={content[:120]!r}"

    return TaskDef(id="multi_merge", category="multistep", goal=goal, setup=setup, verify=verify)


def _t_multi_calc_write() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return f"打开计算器计算 17 加 28，并把结果写入文件 {ctx.work_dir}/result.txt"

    def setup(ctx: EvalContext) -> None:
        _pkill("Calculator")
        try:
            (ctx.work_dir / "result.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "result.txt").strip()
        ok = content == "45"
        return ok, f"result.txt={content[:80]!r}"

    return TaskDef(
        id="multi_calc_write",
        category="multistep",
        goal=goal,
        setup=setup,
        verify=verify,
        cleanup=lambda ctx: _pkill("Calculator"),
    )


def _t_multi_order_write() -> TaskDef:
    def goal(ctx: EvalContext) -> str:
        return (
            f"打开 http://127.0.0.1:{ctx.http_port}/order 读取订单号，"
            f"并把订单号写入 {ctx.work_dir}/order.txt"
        )

    def setup(ctx: EvalContext) -> None:
        try:
            (ctx.work_dir / "order.txt").unlink()
        except OSError:
            pass

    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        content = _read(ctx.work_dir / "order.txt")
        ok = "ORD-9042" in content
        return ok, f"order.txt={content[:80]!r}"

    return TaskDef(id="multi_order_write", category="multistep", goal=goal, setup=setup, verify=verify)


def _t_multi_calc_to_textedit() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        return _textedit_contains("13")

    def setup(ctx: EvalContext) -> None:
        _pkill("Calculator")
        _pkill("TextEdit")

    return TaskDef(
        id="multi_calc_to_textedit",
        category="multistep",
        goal="打开计算器计算 6 加 7，然后用 TextEdit 新建文稿并输入计算结果",
        setup=setup,
        verify=verify,
        cleanup=lambda ctx: (_pkill("Calculator"), _pkill("TextEdit")),
    )


def _t_voice_supplement() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        # If the main task already finished before the interjection landed: verify same endpoint below.
        return _textedit_contains("hello", "world")

    return TaskDef(
        id="voice_supplement",
        category="voice",
        mode="interject",
        goal="打开 TextEdit 新建文稿并输入 hello",
        interject_text="还有，再输入 world",
        interject_delay_s=1.2,
        setup=lambda ctx: _pkill("TextEdit"),
        verify=verify,
        interject_verify=lambda ctx, res, prev, hist: verify(ctx, res, hist),
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_voice_correction() -> TaskDef:
    def verify(ctx: EvalContext, result: dict[str, Any], history: str) -> tuple[bool, str]:
        vals = _ax_textedit_values()
        joined = "\n".join(vals).lower()
        ok = "blue" in joined and "red" not in joined
        return ok, f"AX TextEdit values={joined[:160]!r}"

    return TaskDef(
        id="voice_correction",
        category="voice",
        mode="interject",
        goal="打开 TextEdit 新建文稿并输入 red",
        interject_text="不对，把内容改成 blue",
        interject_delay_s=1.2,
        setup=lambda ctx: _pkill("TextEdit"),
        verify=verify,
        interject_verify=lambda ctx, res, prev, hist: verify(ctx, res, hist),
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_voice_cancel() -> TaskDef:
    return TaskDef(
        id="voice_cancel",
        category="voice",
        mode="interject",
        goal="打开 TextEdit 新建文稿，并输入一段大约两百字的风景介绍",
        interject_text="取消",
        interject_delay_s=1.0,
        setup=lambda ctx: _pkill("TextEdit"),
        verify=lambda ctx, res, hist: (False, "cancel verifier not used"),
        interject_verify=lambda ctx, res, prev, hist: (
            res.get("status") == "cancelled",
            f"interjection response status={res.get('status')!r}",
        ),
        cleanup=lambda ctx: _pkill("TextEdit"),
    )


def _t_voice_false_trigger() -> TaskDef:
    def verify_after(ctx: EvalContext, res: dict[str, Any], prev: dict[str, Any], history: str) -> tuple[bool, str]:
        # after ignored, poll was done by runner; check history/say for 13
        ok_say = bool(re.search(r"(?<!\d)13(?!\d)", history))
        return ok_say, f"history contains 13={ok_say}"

    return TaskDef(
        id="voice_false_trigger",
        category="voice",
        mode="interject",
        goal="打开计算器计算 6 加 7，并告诉我结果",
        interject_text="嗯",
        interject_delay_s=1.0,
        setup=lambda ctx: _pkill("Calculator"),
        verify=lambda ctx, res, hist: (False, "false-trigger verifier not used"),
        interject_verify=verify_after,
        cleanup=lambda ctx: _pkill("Calculator"),
    )


def build_tasks() -> list[TaskDef]:
    tasks = [
        _t_calc_open(),
        _t_calc_add(),
        _t_calc_mul(),
        _t_browser_open(),
        _t_browser_read_code(),
        _t_browser_multi_write(),
        _t_doc_open(),
        _t_doc_type(),
        _t_doc_edit_save(),
        _t_file_create(),
        _t_file_copy(),
        _t_file_count(),
        _t_multi_merge(),
        _t_multi_calc_write(),
        _t_multi_order_write(),
        _t_multi_calc_to_textedit(),
        _t_voice_supplement(),
        _t_voice_correction(),
        _t_voice_cancel(),
        _t_voice_false_trigger(),
    ]
    assert len(tasks) == 20
    assert len({t.id for t in tasks}) == 20
    return tasks


# Local HTTP lab pages (served by the eval runner on 127.0.0.1)
def build_lab_pages(run_token: str) -> dict[str, str]:
    hello_title = f"MiniSkydive Eval Hello {run_token}"
    return {
        "/hello": (
            f"<html><head><title>{hello_title}</title></head><body>"
            "<h1>Hello from the MiniSkydive eval lab</h1>"
            "<p>订单号：ORD-5827</p>"
            "</body></html>"
        ),
        "/quiz": (
            "<html><head><title>MiniSkydive Eval Quiz</title></head><body>"
            "<h1>Quiz</h1><p>确认码：CNF-7391</p>"
            "</body></html>"
        ),
        "/order": (
            "<html><head><title>MiniSkydive Eval Order</title></head><body>"
            "<h1>Order</h1><p>订单号 ORD-9042</p>"
            "</body></html>"
        ),
    }
