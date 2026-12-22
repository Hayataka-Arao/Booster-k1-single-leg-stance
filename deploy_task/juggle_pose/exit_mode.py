"""CUSTOM モードを終えるときの移行先を prepare（PREP，立位の保持）にする.

booster_deploy（7bb1462）が終了時に選べるのは damping と walking だけで，prepare は出していない
（SDK の RobotMode.kPrepare = 1 はある）．booster_deploy のコードを書き換えずに済むよう，
タスクの読み込み時に BoosterRobotPortal._change_robot_mode を包み，"prepare" を受け付けるようにする．

**既定は prepare**（包めているとき）．人が取っ手で支えて試すので，予告なく damping に入って
関節の力が抜けると受け止められない．Ctrl+C でも，途中のエラー（推論が止まった，など）でも prepare へ移る．
これまでどおり damping で終えるには，K1LAB_EXIT_MODE=damping か --exit-mode damping を付けて起動する．

"prepare" が指定されたときの動作（DESIGN.md 13 章）:

1. 終了時の胴体の傾き（タスクの安全停止と同じ求め方）が，安全停止の値から SAFETY_TILT_MARGIN_DEG を引いた値以上なら，
   damping へ切り替える（タスクの安全停止で終わったとき，すでに倒れているとき．これまでと同じ）
2. それ以外は，姿勢や動きによらず prepare へ切り替える（動作の途中，推論が止まった，状態を読めない，を含む）
3. SWITCH_TIMEOUT_S の間に prepare へ切り替わったことを確認できなければ，damping へ切り替える
   （機体を CUSTOM モードのまま残さないため）

終了の処理の間に Ctrl+C がもう 1 度押されても，処理は中断されない．booster_deploy は SIGINT のハンドラを
入れたままにしていて，ハンドラは終了の合図を立てるだけで KeyboardInterrupt を出さないためである．

"prepare" 以外（custom，damping，walking）は，元の処理をそのまま呼ぶ．

booster_deploy の公開されていない名前（_change_robot_mode，_call_booster_rpc，_LOC_API_*）に頼っている．
booster_deploy の版を上げるときは，このファイルを見直す．名前がなくなっていたら，読み込み時に例外で止まる．
"""
from __future__ import annotations

import functools
import importlib
import importlib.util
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from k1pose import joints, standing

PREPARE = "prepare"
DAMPING = "damping"
ROBOT_MODE_PREPARE = 1  # SDK の RobotMode.kPrepare

SWITCH_TIMEOUT_S = 3.0  # prepare への切り替えを試し続ける時間．過ぎたら damping にする
SWITCH_RETRY_S = 0.2    # 試す間隔
# 終了時の傾きが，タスクの安全停止の値（max_tilt_deg）から SAFETY_TILT_MARGIN_DEG を引いた値以上なら damping にする．
# 傾きの求め方はタスクと同じ．引く分は，安全停止が出てから状態の更新が止まるまでの，傾きの変化の余裕
DEFAULT_SAFETY_TILT_DEG = 25.0  # タスクが安全停止を切っているとき（max_tilt_deg が 0 以下か，数でない）に使う値
SAFETY_TILT_MARGIN_DEG = 2.0
EXIT_MODE_ENV = "K1LAB_EXIT_MODE"  # damping にすると，終了時はいつも damping（これまでの動作）．prepare か damping だけ

_CONTROLLER_MODULE = "booster_deploy.controllers.booster_robot_controller"
_PORTAL_METHODS = ("_change_robot_mode", "_call_booster_rpc")
_WRAPPED_MARK = "_k1lab_prepare_exit"

ChangeMode = Callable[[Any, str], bool]


@dataclass(frozen=True)
class LocoApi:
    """booster_deploy が使っている RPC の番号（SDK の LocoApiId）."""

    change_mode: int
    get_status: int


def _say(message: str) -> None:
    print(f"[juggle_pose] 終了: {message}")


@dataclass(frozen=True)
class SwitchResult:
    """prepare への切り替えの結果．表示に使う."""

    switched: bool
    attempts: int       # prepare を頼んだ回数．RPC のサービスが見つからなければ 0
    elapsed_s: float    # かかった時間
    last_error: str     # 最後に出た例外．なければ空


def read_tilt_deg(portal: Any) -> float | None:
    """最後に受け取った状態の，胴体の傾き [deg]（タスクの安全停止と同じ求め方）．分からなければ None.

    移行先の判断に使うので，表示用の関節角とは別に読む（関節角を読めなくても，傾きは判断できるように）．
    """
    if not portal.low_state_received_event.is_set():
        return None  # /low_state を 1 度も受け取っていない（状態は 0 のまま）
    rpy = portal.synced_state.read()[0]["root_rpy_w"]
    tilt = standing.tilt_deg(float(rpy[0]), float(rpy[1]))
    return tilt if math.isfinite(tilt) else None


def describe_legs(portal: Any) -> str:
    """最後に受け取った状態の，脚の関節の立った姿勢からのずれ（表示用）．移行先の判断には使わない."""
    try:
        robot_cfg = portal.cfg.robot
        if not portal.low_state_received_event.is_set() or tuple(robot_cfg.joint_names) != joints.JOINT_NAMES:
            return "脚の関節は分からない"
        state = portal.synced_state.read()[0]
        joint_pos = [float(value) for value in state["joint_pos"]]
        posture = standing.measure(joint_pos, 0.0, 0.0, list(robot_cfg.prepare_state.joint_pos))
    except Exception as exc:  # 表示用なので，読めなくても先へ進む
        return f"脚の関節は読めない（{exc!r}）"
    return f"脚の関節のずれ 最大 {posture.joint_error:.3f} rad（{posture.worst_joint}）"


def safety_tilt_deg(portal: Any) -> float:
    """終了時の傾きがこの値以上なら damping にする，という値 [deg]．タスクの安全停止の値から決める."""
    try:
        max_tilt = float(getattr(getattr(portal.cfg, "policy", None), "max_tilt_deg", 0.0))
    except (TypeError, ValueError):
        max_tilt = 0.0
    base = max_tilt if math.isfinite(max_tilt) and max_tilt > 0.0 else DEFAULT_SAFETY_TILT_DEG
    return base - SAFETY_TILT_MARGIN_DEG


def _prepare_confirmed(portal: Any, api: LocoApi) -> bool:
    """prepare を 1 回頼み，状態の問い合わせで current_mode が prepare になったことを確かめる.

    手順は booster_deploy の _change_robot_mode と同じ．
    """
    requested, _ = portal._call_booster_rpc(api.change_mode, {"mode": ROBOT_MODE_PREPARE})
    if not requested:
        return False
    answered, status = portal._call_booster_rpc(api.get_status)
    if not answered or status is None:
        return False
    try:
        return int(status.get("current_mode", -1)) == ROBOT_MODE_PREPARE
    except (AttributeError, TypeError, ValueError):
        return False  # 答えの形が違う．切り替わったとは言えない


def switch_to_prepare(portal: Any, api: LocoApi) -> SwitchResult:
    """SWITCH_TIMEOUT_S の間，SWITCH_RETRY_S おきに prepare への切り替えを試す.

    1 回の試行で例外が出ても，期限まで試し続ける．期限の時点でもう 1 回だけ試して終わる．
    1 回の RPC に答えが返らないときは，booster_deploy の _call_booster_rpc の中で待ち続ける（期限を渡せない）．
    これは damping への切り替えでも同じである（DESIGN.md 13.4 節）．
    """
    start = time.monotonic()
    deadline = start + SWITCH_TIMEOUT_S
    attempts, last_error = 0, ""

    def result(switched: bool) -> SwitchResult:
        return SwitchResult(switched, attempts, time.monotonic() - start, last_error)

    try:
        available = bool(portal.rpc_service_client.wait_for_service(timeout_sec=SWITCH_TIMEOUT_S))
    except Exception as exc:  # 終了時なので，原因によらず damping へ進めるようにする
        available, last_error = False, repr(exc)
    if not available:
        return result(False)
    while True:
        attempts += 1
        try:
            if _prepare_confirmed(portal, api):
                return result(True)
        except Exception as exc:  # 同上．期限までは試し続ける
            last_error = repr(exc)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return result(False)
        if attempts == 1:
            _say(f"prepare をまだ確認できません．{SWITCH_TIMEOUT_S:.0f} 秒まで試します（Ctrl+C を押し直す必要はありません）")
        time.sleep(min(SWITCH_RETRY_S, remaining))


def exit_to_prepare_or_damping(portal: Any, change_mode: ChangeMode, api: LocoApi) -> bool:
    """prepare へ切り替える．安全停止の傾きまで傾いているときだけ damping にする．どちらかへ切り替わったら True.

    change_mode は booster_deploy の元の _change_robot_mode．damping への切り替えはこれに任せる．
    Ctrl+C で終えたときも，途中のエラーで終えたときも（推論が止まった，状態を読めない，など）prepare へ進む．
    予告なく damping に入ると，支える人が受け止められないためである．
    機体を CUSTOM モードのまま残さないよう，prepare に切り替わったことを確認できなければ damping へ進む．
    表示の「切り替えます」は要求する前の表示．切り替わったかは，続く表示（booster_deploy のものを含む）で分かる．
    """
    try:
        tilt = read_tilt_deg(portal)
    except Exception as exc:  # 終了時なので，原因によらず先へ進む（傾きが分からないときは prepare）
        _say(f"胴体の傾きを読めませんでした（{exc!r}）")
        tilt = None
    measured = describe_legs(portal) + ("，傾きは分からない" if tilt is None else f"，傾き {tilt:.1f} deg")
    limit = safety_tilt_deg(portal)
    if tilt is not None and tilt >= limit:
        _say(f"胴体が {limit:.0f} deg 以上傾いているので（安全停止，または倒れたあと），damping へ切り替えます（{measured}）")
        return change_mode(portal, DAMPING)
    # booster_deploy は推論のプロセスが途中で止まったとき，is_running を False にする（Ctrl+C では True のまま）
    if not getattr(portal, "is_running", True):
        measured += "．タスクの推論は途中で止まっていた"

    _say(f"prepare へ切り替えます（{measured}）")
    outcome = switch_to_prepare(portal, api)
    if outcome.switched:
        _say("prepare に切り替わりました")
        return True
    if outcome.attempts == 0:
        tried = f"RPC のサービスが {outcome.elapsed_s:.1f} 秒待っても見つからず，prepare を頼めませんでした"
    else:
        tried = f"{outcome.elapsed_s:.1f} 秒の間に {outcome.attempts} 回頼みましたが，prepare に切り替わったことを確認できません"
    if outcome.last_error:
        tried += f"（最後の例外: {outcome.last_error}）"
    _say(f"{tried}．damping へ切り替えます．機体を支えてください")
    return change_mode(portal, DAMPING)


def install(portal_cls: type, api: LocoApi) -> None:
    """portal_cls._change_robot_mode を包み，"prepare" を受け付けるようにする．2 度呼んでも 1 度だけ包む.

    BoosterRobotPortal を作る前（タスクの読み込み時）に呼ぶ．
    """
    missing = [name for name in _PORTAL_METHODS if not callable(getattr(portal_cls, name, None))]
    if missing:
        raise RuntimeError(f"{portal_cls.__name__} に {missing} がない．booster_deploy の版を確かめる（exit_mode.py）")
    original = portal_cls._change_robot_mode
    if getattr(original, _WRAPPED_MARK, False):
        return

    @functools.wraps(original)
    def change_robot_mode(self: Any, mode_name: str) -> bool:
        if mode_name.strip().lower() != PREPARE:
            return original(self, mode_name)
        return exit_to_prepare_or_damping(self, original, api)

    setattr(change_robot_mode, _WRAPPED_MARK, True)
    portal_cls._change_robot_mode = change_robot_mode


def install_if_available() -> bool:
    """実機用のコントローラ（ROS 2 が要る）を読み込める環境なら包む．包んだら True.

    ROS 2 のない環境（PC の MuJoCo，テスト）では何もしない．終了時のモードは実機用のコントローラしか使わない．
    """
    if importlib.util.find_spec("rclpy") is None:
        return False
    try:
        module = importlib.import_module(_CONTROLLER_MODULE)
    except ImportError as exc:
        # 実機で動かすなら，このあと scripts/deploy.py が同じ import で止まる．--mujoco はそのまま動く
        print(f"[juggle_pose] 実機用のコントローラを読み込めないので，終了時の prepare は使いません: {exc}")
        return False
    try:
        api = LocoApi(change_mode=int(module._LOC_API_CHANGE_MODE), get_status=int(module._LOC_API_GET_STATUS))
    except AttributeError as exc:
        raise RuntimeError(f"booster_deploy に RPC の番号がない．版を確かめる（exit_mode.py）: {exc}") from exc
    install(module.BoosterRobotPortal, api)
    return True


def prepare_exit_installed() -> bool:
    """読み込まれている実機用のコントローラが "prepare" を受け付ける状態なら True."""
    module = sys.modules.get(_CONTROLLER_MODULE)
    portal_cls = getattr(module, "BoosterRobotPortal", None)
    return bool(getattr(getattr(portal_cls, "_change_robot_mode", None), _WRAPPED_MARK, False))


def default_exit_mode() -> str:
    """タスクの既定の終了時のモード．包めていれば prepare．K1LAB_EXIT_MODE=damping のときは damping.

    K1LAB_EXIT_MODE が prepare でも damping でもないときは，例外で止める．damping へ戻すつもりの打ち間違いを
    見逃して prepare のまま機体を動かさないよう，タスクを読み込んだ時点（機体を動かす前）で止まる．
    包めていない状態で "prepare" を渡すと，booster_deploy はモードを切り替えずに終わり，機体が CUSTOM のまま残る．
    それを避けるため，包めていないとき（ROS 2 のない PC など）は damping を返す．
    """
    requested = os.environ.get(EXIT_MODE_ENV, "").strip().lower()
    if requested == DAMPING:
        return DAMPING
    if requested not in ("", PREPARE):
        raise ValueError(f"{EXIT_MODE_ENV}={requested!r} は使えない．prepare か damping を指定する（付けなければ prepare）")
    if not prepare_exit_installed():
        if requested == PREPARE:
            print(f"[juggle_pose] {EXIT_MODE_ENV}=prepare だが，実機用のコントローラを包めていない．終了時は damping にします")
        return DAMPING
    return PREPARE
