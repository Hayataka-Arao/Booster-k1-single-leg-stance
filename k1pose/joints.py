"""K1 の関節名と並び．ファイルは読まない．

並びは実機の LowState / joint_ctrl と booster_deploy の K1_CFG.joint_names に合わせる．
MJCF（booster_assets の K1_22dof.xml）の関節順も同じ．

角度の向き（MJCF の回転軸から確認したもの）:
- hip_pitch: 負で腿が前に上がる
- knee_pitch: 正で膝が曲がる（0〜2.32）
- ankle_pitch: 正でつま先が下がる
- hip_roll: 左脚は正で外へ開く，右脚は負で外へ開く
- aahead_pitch: 正で下を向く
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

JOINT_NAMES: tuple[str, ...] = (
    "aahead_yaw_joint", "aahead_pitch_joint",
    "aaleft_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "aaright_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
NUM_JOINTS = len(JOINT_NAMES)

# URDF / MJCF の可動域 [rad]．実機の安全制限はこれより狭い関節がある（README 参照）
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "aahead_yaw_joint": (-1.012, 1.012),
    "aahead_pitch_joint": (-0.314, 0.794),
    "aaleft_shoulder_pitch_joint": (-2.932, 1.196),
    "left_shoulder_roll_joint": (-1.642, 1.629),
    "left_elbow_pitch_joint": (-1.885, 1.885),
    "left_elbow_yaw_joint": (-2.242, 0.816),
    "aaright_shoulder_pitch_joint": (-2.932, 1.196),
    "right_shoulder_roll_joint": (-1.642, 1.629),
    "right_elbow_pitch_joint": (-1.885, 1.885),
    "right_elbow_yaw_joint": (-0.816, 2.242),
    "left_hip_pitch_joint": (-2.958, 2.226),
    "left_hip_roll_joint": (-0.375, 1.536),
    "left_hip_yaw_joint": (-1.012, 1.012),
    "left_knee_pitch_joint": (0.0, 2.321),
    "left_ankle_pitch_joint": (-0.870, 0.345),
    "left_ankle_roll_joint": (-0.345, 0.345),
    "right_hip_pitch_joint": (-2.958, 2.226),
    "right_hip_roll_joint": (-1.536, 0.375),
    "right_hip_yaw_joint": (-1.012, 1.012),
    "right_knee_pitch_joint": (0.0, 2.321),
    "right_ankle_pitch_joint": (-0.870, 0.345),
    "right_ankle_roll_joint": (-0.345, 0.345),
}

# 頭を下に向ける指令の上限 [rad]（DESIGN.md 17 章）．実機の頭の pitch の安全制限は 0.7505 rad で，URDF の可動域（0.794）より狭い
# （実機の /opt/booster/configs/robot_config.yaml．制限に当たったときの機体の動きは未確認）．
# 指令の上限は，そこから頭の重さによる垂れ（シミュレーションで 0.012〜0.016 rad）と余裕を引いた値にする
REAL_HEAD_PITCH_LIMIT = 0.7505
HEAD_PITCH_DOWN_MAX = 0.72

# booster_deploy の K1_CFG.prepare_state.joint_pos（"standing" で X を押したあとの姿勢）
PREPARE_POSE: tuple[float, ...] = (
    0.0, 0.0, 0.0, -1.3, 0.0, 0.0, 0.0, 1.3, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.105, -0.10, 0.0, 0.0, 0.0, 0.0, 0.105, -0.10, 0.0,
)

SIDES = ("left", "right")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")


def index(name: str) -> int:
    """関節名から並びの番号を返す．知らない名前は例外."""
    try:
        return JOINT_NAMES.index(name)
    except ValueError:
        raise KeyError(f"K1 にない関節名です: {name}") from None


def leg_joint(side: str, joint: str) -> str:
    """('left', 'knee_pitch') -> 'left_knee_pitch_joint'."""
    if side not in SIDES:
        raise ValueError(f"side は left か right: {side}")
    if joint not in LEG_JOINTS:
        raise ValueError(f"脚の関節名ではありません: {joint}")
    return f"{side}_{joint}_joint"


def other_side(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side は left か right: {side}")
    return "right" if side == "left" else "left"


def to_vector(values: Mapping[str, float]) -> list[float]:
    """{関節名: 角度} を 22 要素の並びにする．過不足があれば例外."""
    unknown = set(values) - set(JOINT_NAMES)
    if unknown:
        raise KeyError(f"K1 にない関節名です: {sorted(unknown)}")
    missing = [n for n in JOINT_NAMES if n not in values]
    if missing:
        raise KeyError(f"角度が書かれていない関節があります: {missing}")
    return [float(values[n]) for n in JOINT_NAMES]


def to_mapping(q: Sequence[float]) -> dict[str, float]:
    if len(q) != NUM_JOINTS:
        raise ValueError(f"関節角は {NUM_JOINTS} 要素: {len(q)}")
    return {n: float(v) for n, v in zip(JOINT_NAMES, q)}


def out_of_limits(q: Sequence[float], margin: float = 0.0) -> list[str]:
    """可動域（両端から margin だけ内側）を外れている関節名の一覧."""
    bad = []
    for name, value in zip(JOINT_NAMES, q):
        lo, hi = JOINT_LIMITS[name]
        if not (lo + margin <= value <= hi - margin):
            bad.append(name)
    return bad


def mirror(q: Sequence[float]) -> list[float]:
    """左右を入れ替えた姿勢．roll と yaw は符号も反転する."""
    src = to_mapping(q)
    out = {}
    for name, value in src.items():
        if name.startswith("aaleft_"):
            partner = name.replace("aaleft_", "aaright_")
        elif name.startswith("aaright_"):
            partner = name.replace("aaright_", "aaleft_")
        elif name.startswith("left_"):
            partner = "right_" + name[len("left_"):]
        elif name.startswith("right_"):
            partner = "left_" + name[len("right_"):]
        else:
            partner = name
        flip = ("roll" in name) or ("yaw" in name)
        out[partner] = -value if flip else value
    return to_vector(out)
