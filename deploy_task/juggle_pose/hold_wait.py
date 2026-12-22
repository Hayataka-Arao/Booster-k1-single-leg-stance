"""保持の姿勢で待つタスクの「戻る合図」を，キー入力から推論のプロセスへ届ける.

待つ判断そのもの（時刻を止める，時間の上限）は k1pose/waiting.py にある．ここは機器とプロセスに触る部分だけを持つ．

合図は multiprocessing.Event 1 つで，出す側が 3 つある．受ける側（JugglePosePolicy）は Event だけを見る．

    実機             端末の 'r' キー（CapsLock や Shift で 'R' になっても同じ）．
                     booster_deploy のキー入力（RemoteControlService）は親のプロセスで動き，
                     タスクは booster_deploy が fork した推論のプロセスで動く．Event はこのモジュールを読み込んだとき
                     （fork の前）に作るので，両方のプロセスから同じものが見える
    MuJoCo の画面    画面の 'R' キー（hook_viewer_key）
    画面なしの検証   sim_check.py が，決めた時刻に request() を呼ぶ

booster_deploy（7bb1462）はタスクにキー入力を渡す口を持たないので，exit_mode.py と同じく，タスクの読み込み時に
RemoteControlService._handle_keyboard_press を包む．元の処理（'r' は RL の開始の合図，など）はそのまま呼ぶ．
リモコンのボタンでは戻らない（キーボードだけ）．

合図が届かなくても戻れるように，待つ時間には上限がある（default_timeout）．上限をなくせるのは，
合図を出せる口（キー入力か MuJoCo の画面）があるときだけにする（JugglePosePolicy が起動時に確かめる）．
booster_deploy のキー入力は，標準入力が端末でないと何も読まずに終わる．そのため，キー入力を包めていても，
端末から起動していなければ「口がある」とは数えない（keyboard_available）．
端末かどうかは，包むとき（親のプロセス）に見て覚えておく．multiprocessing は子のプロセスの標準入力を
/dev/null に付け替えるので，タスクが動く推論のプロセスで見ると，いつも「端末でない」になる．

booster_deploy の公開されていない名前（_handle_keyboard_press，_on_mujoco_key）に頼っている．
booster_deploy の版を上げるときは，このファイルを見直す．名前がなくなっていたら，読み込み時に例外で止まる．
"""
from __future__ import annotations

import functools
import importlib
import importlib.util
import multiprocessing
import os
import sys
from typing import Any

from k1pose import waiting

RETURN_KEY = "r"                 # 端末で押すキー．大文字（'R'）でも受け取る
VIEWER_RETURN_KEYCODE = ord("R")  # MuJoCo の画面のキーコード（GLFW は英字を大文字のコードで渡す）
DEFAULT_TIMEOUT_S = 10.0         # 待つ時間の上限の既定値 [s]．仮の値．根拠は DESIGN.md 16.3 節
TIMEOUT_ENV = "K1LAB_WAIT_TIMEOUT_S"  # 上限 [s] を変える．0 で上限なし

_REMOTE_MODULE = "booster_deploy.utils.remote_control_service"
_KEY_METHOD = "_handle_keyboard_press"
_VIEWER_KEY_METHOD = "_on_mujoco_key"
_WRAPPED_MARK = "_k1lab_return_key"

# 読み込み時（fork の前）に作る．fork した推論のプロセスは，同じ Event を引き継ぐ
_return_requested = multiprocessing.Event()
# キー入力を包んだとき（親のプロセス）の標準入力が端末だったか．fork した推論のプロセスは，この値を引き継ぐ
_started_from_terminal = False


def _stdin_is_terminal() -> bool:
    """このプロセスの標準入力が端末なら True（booster_deploy のキー入力が，キーを読むかどうかを決めるのと同じ見方）."""
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):  # 標準入力が閉じている，など
        return False


def request() -> None:
    """戻る合図を出す."""
    _return_requested.set()


def clear() -> None:
    """合図を捨てる．待ち始めるときに呼び，それより前に押されたキーで戻らないようにする."""
    _return_requested.clear()


def requested() -> bool:
    return _return_requested.is_set()


def install_keyboard(service_cls: type) -> None:
    """service_cls._handle_keyboard_press を包み，RETURN_KEY で合図を出すようにする．2 度呼んでも 1 度だけ包む.

    キー入力が動くプロセス（親）で，推論のプロセスを fork する前に呼ぶ．このときの標準入力が端末かどうかも覚える．
    """
    global _started_from_terminal
    original = getattr(service_cls, _KEY_METHOD, None)
    if not callable(original):
        raise RuntimeError(f"{service_cls.__name__} に {_KEY_METHOD} がない．booster_deploy の版を確かめる（hold_wait.py）")
    _started_from_terminal = _stdin_is_terminal()
    if getattr(original, _WRAPPED_MARK, False):
        return

    @functools.wraps(original)
    def handle_keyboard_press(self: Any, key: str) -> Any:
        # 待っている間に急いで戻すキーなので，CapsLock や Shift で大文字になっていても受け取る．
        # 合図は待っている間しか使われないので，受け取るキーを広げても，動いている途中に戻ることはない
        if isinstance(key, str) and key.lower() == RETURN_KEY:
            request()  # 元の処理で例外が出ても合図は残るよう，先に出す
        return original(self, key)

    setattr(handle_keyboard_press, _WRAPPED_MARK, True)
    setattr(service_cls, _KEY_METHOD, handle_keyboard_press)


def install_if_available() -> bool:
    """実機用のキー入力（ROS 2 が要る）を読み込める環境なら包む．包んだら True.

    ROS 2 のない環境（PC の MuJoCo，テスト）では何もしない．
    """
    if importlib.util.find_spec("rclpy") is None:
        return False
    try:
        module = importlib.import_module(_REMOTE_MODULE)
    except ImportError as exc:
        print(f"[juggle_pose] 実機用のキー入力を読み込めないので，'{RETURN_KEY}' キーで戻る機能は使いません: {exc}")
        return False
    install_keyboard(module.RemoteControlService)
    return True


def keyboard_installed() -> bool:
    """読み込まれている実機用のキー入力が，RETURN_KEY で合図を出す状態なら True."""
    service_cls = getattr(sys.modules.get(_REMOTE_MODULE), "RemoteControlService", None)
    return bool(getattr(getattr(service_cls, _KEY_METHOD, None), _WRAPPED_MARK, False))


def keyboard_available() -> bool:
    """端末の RETURN_KEY が合図になる状態なら True．キー入力を包めていて，包んだときの標準入力が端末だったとき.

    booster_deploy の RemoteControlService._keyboard_listener は，標準入力が端末でなければ何も読まずに終わる
    （リダイレクトやサービスからの起動）．そのときは，包めていてもキーは届かない．
    推論のプロセス（タスク）から呼んでも，親のプロセスで包んだときの値で答える．
    """
    return keyboard_installed() and _started_from_terminal


def hook_viewer_key(controller: Any) -> bool:
    """controller が MuJoCo のコントローラなら，画面の 'R' キーで合図を出すようにする．できたら True.

    MujocoController.run() は画面を開くときに self._on_mujoco_key を読むので，その前（タスクを作るとき）に差し替える．
    実機のコントローラには _on_mujoco_key がないので，何もしない．
    """
    original = getattr(controller, _VIEWER_KEY_METHOD, None)
    if not callable(original):
        return False
    if getattr(original, _WRAPPED_MARK, False):
        return True

    def on_mujoco_key(keycode: int) -> None:
        if keycode == VIEWER_RETURN_KEYCODE:
            request()
        original(keycode)

    setattr(on_mujoco_key, _WRAPPED_MARK, True)
    setattr(controller, _VIEWER_KEY_METHOD, on_mujoco_key)
    return True


def default_timeout() -> float:
    """待つ時間の上限の既定値 [s]．K1LAB_WAIT_TIMEOUT_S があればその値（0 で上限なし）.

    数として読めない値，負の値は例外で止める．打ち間違いを見逃して既定の上限のまま（または上限なしで）
    機体を動かさないよう，タスクを読み込んだ時点（機体を動かす前）で止まる．
    """
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_S
    try:
        return waiting.timeout_value(raw)
    except ValueError as exc:
        raise ValueError(f"{TIMEOUT_ENV}={raw!r} は使えない．0 以上の秒数を指定する（0 で上限なし）") from exc
