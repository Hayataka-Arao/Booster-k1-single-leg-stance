"""終了時の機体の姿勢（脚の関節の立った姿勢からのずれ，胴体の傾き）を，計測値から求める．ファイルは読まない.

CUSTOM モードを終えるとき，胴体が安全停止の傾きまで傾いていれば damping へ，そうでなければ prepare へ移す
（deploy_task/juggle_pose/exit_mode.py）．その判断に使う傾きと，表示に使う関節のずれを求める．

使うのは，脚の 12 関節の角度と，IMU の roll，pitch だけ．
足裏の力は実機で取れないので使わない（DESIGN.md 12.1 節）．床に足が着いているかは分からない．
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from k1pose import balance, joints

LEG_INDICES: tuple[int, ...] = tuple(
    joints.index(joints.leg_joint(side, joint)) for side in joints.SIDES for joint in joints.LEG_JOINTS
)


@dataclass(frozen=True)
class Posture:
    """終了時の姿勢．傾きは移行先の判断に，関節のずれは表示に使う."""

    joint_error: float  # 脚の関節の，立った姿勢からのずれの最大 [rad]
    worst_joint: str    # ずれが最大の関節
    tilt_deg: float     # 胴体の傾き [deg]．タスクの安全停止と同じ求め方


def tilt_deg(roll: float, pitch: float) -> float:
    """IMU の roll，pitch [rad] から，タスクの安全停止と同じ求め方の傾き [deg] を返す．yaw にはよらない.

    booster_deploy は IMU の roll，pitch，yaw を quat_from_euler_xyz で四元数にし，タスクはそれを
    balance.tilt_from_quat に渡して，roll と pitch の成分を合成した値を安全停止の値と比べる（task.py）．
    ここでも同じ計算をする（yaw は結果に効かないので 0 にする）．値が数でないときは無限大を返す．
    """
    if not (math.isfinite(roll) and math.isfinite(pitch)):
        return math.inf
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    quat_wxyz = (cr * cp, sr * cp, cr * sp, -sr * sp)  # quat_from_euler_xyz(roll, pitch, 0)
    return math.degrees(math.hypot(*balance.tilt_from_quat(quat_wxyz)))


def _worst_leg_joint(values: Sequence[float], reference: Sequence[float]) -> tuple[float, str]:
    """脚の 12 関節のうち，|値 − 基準| が最大のものの大きさと名前．数でない値は無限大にする."""
    worst_index, worst = LEG_INDICES[0], -1.0
    for i in LEG_INDICES:
        size = abs(float(values[i]) - float(reference[i]))
        if not math.isfinite(size):
            size = math.inf
        if size > worst:
            worst_index, worst = i, size
    return worst, joints.JOINT_NAMES[worst_index]


def measure(
    joint_pos: Sequence[float],
    roll: float,
    pitch: float,
    standing_pose: Sequence[float] = joints.PREPARE_POSE,
) -> Posture:
    """関節角（K1 の 22 関節の並び）と IMU の roll，pitch [rad] から，終了時の姿勢を求める.

    値が数でない（nan，inf）ときは，ずれや傾きを無限大にする．
    """
    if len(joint_pos) != joints.NUM_JOINTS or len(standing_pose) != joints.NUM_JOINTS:
        raise ValueError(f"関節角は {joints.NUM_JOINTS} 要素: {len(joint_pos)}，{len(standing_pose)}")
    worst_error, worst_joint = _worst_leg_joint(joint_pos, standing_pose)
    return Posture(joint_error=worst_error, worst_joint=worst_joint, tilt_deg=tilt_deg(float(roll), float(pitch)))
