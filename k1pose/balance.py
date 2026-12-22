"""IMU を使った支持脚の足首の補正（足首戦略）．ファイルは読まない．

キーフレームは「胴体が鉛直で，全身の重心が支持足の中心の真上」になるように解いてある．
実機ではモデルの誤差で胴体が傾くので，その傾きを支持脚の足首で打ち消す．

足裏が床に着いたまま足首の角度を Δ 増やすと，体は足首まわりに -Δ 回る．
そこで，傾き e と角速度 ω に対して足首の目標を Δ = kp·e + kd·ω だけ足し，
max_correction で切る．符号は MuJoCo で押して確かめた（tests と README）．
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from k1pose import joints


@dataclass(frozen=True)
class AnkleGains:
    kp_roll: float = 1.0
    kd_roll: float = 0.05
    kp_pitch: float = 1.0
    kd_pitch: float = 0.05
    max_correction: float = 0.08  # [rad]

    def __post_init__(self) -> None:
        if self.max_correction < 0:
            raise ValueError("max_correction は 0 以上")


def tilt_from_quat(quat_wxyz: Sequence[float]) -> tuple[float, float]:
    """胴体の姿勢（w, x, y, z）から，胴体座標での鉛直に対する傾き (roll, pitch) [rad] を返す.

    回転行列の第 3 行（世界の +z を胴体座標で見たベクトル R^T e_z）を使うため，
    傾いた状態でも yaw に対して不変であり，ang_vel_b と同じ胴体座標で扱う．
    roll 正は右（-y）へ，pitch 正は前（+x）へ倒れる向き．
    """
    w, x, y, z = quat_wxyz
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        raise ValueError("姿勢の四元数がゼロです")
    w, x, y, z = w / n, x / n, y / n, z / n
    # 回転行列の第 3 行（世界の +z を胴体座標で見たもの = R^T e_z）
    ux = 2.0 * (x * z - w * y)
    uy = 2.0 * (y * z + w * x)
    uz = 1.0 - 2.0 * (x * x + y * y)
    return math.atan2(uy, uz), math.atan2(-ux, uz)


def ankle_correction(
    tilt: tuple[float, float],
    ang_vel_b: Sequence[float],
    gains: AnkleGains,
) -> tuple[float, float]:
    """傾きと胴体の角速度（x, y, z）[rad/s] から，足首の (roll, pitch) の補正量を返す."""
    roll, pitch = tilt
    d_roll = gains.kp_roll * roll + gains.kd_roll * ang_vel_b[0]
    d_pitch = gains.kp_pitch * pitch + gains.kd_pitch * ang_vel_b[1]
    c = gains.max_correction
    return (min(max(d_roll, -c), c), min(max(d_pitch, -c), c))


def apply_ankle_correction(
    q: Sequence[float],
    support: str,
    correction: tuple[float, float],
    weight: float,
    roll_limit: float | None = None,
) -> list[float]:
    """目標角 q の支持脚の足首に，補正を weight 倍して足す．可動域で切る.

    roll_limit [rad] を渡すと，足首 roll を ±roll_limit でも切る（実機で止まる角度より先を指令しない）．
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight は 0〜1: {weight}")
    if roll_limit is not None and roll_limit <= 0.0:
        raise ValueError(f"roll_limit は正: {roll_limit}")
    out = list(q)
    for joint, delta in (("ankle_roll", correction[0]), ("ankle_pitch", correction[1])):
        name = joints.leg_joint(support, joint)
        i = joints.index(name)
        lo, hi = joints.JOINT_LIMITS[name]
        if joint == "ankle_roll" and roll_limit is not None:
            lo, hi = max(lo, -roll_limit), min(hi, roll_limit)
        out[i] = min(max(out[i] + weight * delta, lo), hi)
    return out
