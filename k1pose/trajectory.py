"""キーフレーム列を時刻で引く．ファイルは読まない．

各キーフレームは「前の姿勢からこの姿勢へ duration 秒かけて移る」と読む．
最初のキーフレームの前の姿勢は，実行開始時に測った関節角（start）．
区間内は最小ジャーク補間（速度・加速度が両端で 0）で結ぶ．
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from k1pose.joints import NUM_JOINTS


@dataclass(frozen=True)
class Keyframe:
    """name: 表示用．duration: 前の姿勢からの遷移時間 [s]．
    q: 22 関節の目標角 [rad]（joints.JOINT_NAMES の順）．
    balance: この姿勢で IMU による足首の補正を効かせる重み（0〜1）．
    trunk_roll: この姿勢で狙う胴体の傾き [rad]（右へ倒れる向きが正）．足首補正はここからのずれを直す．
    """

    name: str
    duration: float
    q: tuple[float, ...]
    balance: float = 0.0
    trunk_roll: float = 0.0

    def __post_init__(self) -> None:
        if len(self.q) != NUM_JOINTS:
            raise ValueError(f"{self.name}: 関節角は {NUM_JOINTS} 要素: {len(self.q)}")
        if self.duration <= 0:
            raise ValueError(f"{self.name}: duration は正: {self.duration}")
        if not 0.0 <= self.balance <= 1.0:
            raise ValueError(f"{self.name}: balance は 0〜1: {self.balance}")


@dataclass(frozen=True)
class Sample:
    q: tuple[float, ...]
    balance: float
    trunk_roll: float
    segment: str  # 向かっているキーフレームの名前．終了後は最後の名前
    finished: bool


def min_jerk(s: float) -> float:
    """0〜1 の進み具合を最小ジャークの補間係数にする（範囲外は端に丸める）."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _lerp(a: Sequence[float], b: Sequence[float], w: float) -> tuple[float, ...]:
    return tuple(x + (y - x) * w for x, y in zip(a, b))


class Timeline:
    """開始姿勢とキーフレーム列から，任意の時刻の目標を返す."""

    def __init__(self, start: Sequence[float], keyframes: Sequence[Keyframe]) -> None:
        if len(start) != NUM_JOINTS:
            raise ValueError(f"開始姿勢は {NUM_JOINTS} 要素: {len(start)}")
        if not keyframes:
            raise ValueError("キーフレームが 1 つもありません")
        self._start = tuple(float(v) for v in start)
        self._keyframes = tuple(keyframes)
        ends, t = [], 0.0
        for kf in self._keyframes:
            t += kf.duration
            ends.append(t)
        self._ends = tuple(ends)

    @property
    def total_duration(self) -> float:
        return self._ends[-1]

    def sample(self, t: float) -> Sample:
        if t >= self.total_duration:
            last = self._keyframes[-1]
            return Sample(last.q, last.balance, last.trunk_roll, last.name, True)
        t = max(t, 0.0)
        i = bisect_right(self._ends, t)
        kf = self._keyframes[i]
        seg_start = self._ends[i] - kf.duration
        w = min_jerk((t - seg_start) / kf.duration)
        if i == 0:
            prev_q, prev_balance, prev_roll = self._start, 0.0, 0.0
        else:
            prev = self._keyframes[i - 1]
            prev_q, prev_balance, prev_roll = prev.q, prev.balance, prev.trunk_roll
        balance = prev_balance + (kf.balance - prev_balance) * w
        trunk_roll = prev_roll + (kf.trunk_roll - prev_roll) * w
        return Sample(_lerp(prev_q, kf.q, w), balance, trunk_roll, kf.name, False)
