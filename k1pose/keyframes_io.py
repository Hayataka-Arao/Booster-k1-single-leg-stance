"""キーフレームの YAML とのやりとり．

YAML は手で書き換えられるように，関節角を {関節名: 角度} で持つ．
読み込み時に，関節名の過不足と可動域，頭を下に向ける指令の上限（joints.HEAD_PITCH_DOWN_MAX）を確かめ，外れていれば止める．

    support: right            # 支持脚
    keyframes:
      - name: crouch
        duration: 2.0         # 前の姿勢からの遷移時間 [s]
        balance: 0.0          # 足首補正の重み（0〜1）
        trunk_roll: 0.0       # 狙う胴体の傾き [rad]（右へ倒れる向きが正，省略時 0）
        q: {aahead_yaw_joint: 0.0, ...}
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from k1pose import joints
from k1pose.trajectory import Keyframe

_REQUIRED_KEYS = ("name", "duration", "q")


@dataclass(frozen=True)
class PoseSequence:
    support: str
    keyframes: tuple[Keyframe, ...]


def from_dict(data: dict[str, Any]) -> PoseSequence:
    support = data.get("support")
    if support not in joints.SIDES:
        raise ValueError(f"support は left か right: {support}")
    raw = data.get("keyframes")
    if not raw:
        raise ValueError("keyframes が空です")
    keyframes = []
    for i, item in enumerate(raw):
        missing = [k for k in _REQUIRED_KEYS if k not in item]
        if missing:
            raise ValueError(f"keyframes[{i}] に {missing} がありません")
        name = str(item["name"])
        q = joints.to_vector(item["q"])
        bad = joints.out_of_limits(q)
        if bad:
            raise ValueError(f"{name}: 可動域の外です: {bad}")
        head_pitch = q[joints.index("aahead_pitch_joint")]
        if head_pitch > joints.HEAD_PITCH_DOWN_MAX:
            # URDF の可動域（0.794 rad）の内側でも，実機の安全制限（0.7505 rad）に近すぎる指令は出さない
            raise ValueError(f"{name}: 頭の pitch {head_pitch} rad が，下に向ける指令の上限 "
                             f"{joints.HEAD_PITCH_DOWN_MAX} rad を超えています")
        keyframes.append(Keyframe(
            name=name,
            duration=float(item["duration"]),
            q=tuple(q),
            balance=float(item.get("balance", 0.0)),
            trunk_roll=float(item.get("trunk_roll", 0.0)),
        ))
    return PoseSequence(support=support, keyframes=tuple(keyframes))


def to_dict(seq: PoseSequence, comment: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if comment:
        data["comment"] = comment
    data["support"] = seq.support
    data["keyframes"] = [
        {
            "name": kf.name,
            "duration": round(kf.duration, 3),
            "balance": round(kf.balance, 3),
            "trunk_roll": round(kf.trunk_roll, 4),
            "q": {n: round(v, 4) for n, v in joints.to_mapping(kf.q).items()},
        }
        for kf in seq.keyframes
    ]
    return data


def load(path: str | Path) -> PoseSequence:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))


def save(seq: PoseSequence, path: str | Path, comment: str | None = None) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(to_dict(seq, comment), f, allow_unicode=True, sort_keys=False)
