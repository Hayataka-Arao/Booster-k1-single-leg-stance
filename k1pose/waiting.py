"""保持の姿勢（hold）に着いたら時刻を止め，戻る合図があるまで待つ．ファイルも機器も読まない.

Timeline は「時刻から目標を引く」だけなので変えない．このモジュールは，Timeline に渡す時刻を作る．

    着く前    時刻を dt ずつ進める
    待つ      保持の区間（WaitSpan）に入った周期の時刻で止める．目標は保持の姿勢のまま
    戻る      合図か時間の上限で，時刻を保持の区間の長さだけ先へ移し（残りの保持を飛ばす），また dt ずつ進める

保持のキーフレームは，前のキーフレームと同じ姿勢・同じ補正の重み・同じ狙いの傾きでなければならない
（find_span が確かめる）．同じなら，区間のどの時刻でも目標は同じなので，時刻を移しても指令は跳ばない．
待つ間も Timeline の balance と trunk_roll は保持のキーフレームの値のままなので，足首補正は動いている区間と同じに働く．

合図は，待っている間のものだけを使う（着く前の合図は呼ぶ側が捨てる）．
待った時間が n 周期なら，毎周期の目標は「保持の時間が n × dt のキーフレーム列」と同じになる（with_hold_duration）．
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, replace

from k1pose.keyframes_io import PoseSequence

WAIT_KEYFRAME = "hold"  # このキーフレームで待つ（full の保持，low の止まっている区間）
_TIME_TOL = 1e-9        # 周期を足し合わせた時刻の丸め誤差の分 [s]


class Phase(enum.Enum):
    BEFORE = "before"     # 保持の姿勢に着く前
    WAITING = "waiting"   # 保持の姿勢で待っている
    AFTER = "after"       # 戻り始めたあと


class Release(enum.Enum):
    KEY = "key"           # 戻る合図（キー）
    TIMEOUT = "timeout"   # 時間の上限


@dataclass(frozen=True)
class WaitSpan:
    """待つ区間（Timeline の時刻）．start: 保持の姿勢に着く時刻 [s]．end: 保持のキーフレームが終わる時刻 [s]."""

    start: float
    end: float


def find_span(sequence: PoseSequence, name: str = WAIT_KEYFRAME) -> WaitSpan:
    """name のキーフレームの区間を返す．待てない列なら ValueError.

    待てるのは，name が 1 つだけあり，前のキーフレームと同じ姿勢・補正の重み・狙いの傾きで，あとに戻りの区間があるとき．
    """
    indices = [i for i, kf in enumerate(sequence.keyframes) if kf.name == name]
    if not indices:
        raise ValueError(f"待つキーフレーム {name!r} がない（段階 shift では待てない）")
    if len(indices) > 1:
        raise ValueError(f"待つキーフレーム {name!r} が {len(indices)} 個ある（どこで待つか決まらない）")
    i = indices[0]
    if i == 0 or i == len(sequence.keyframes) - 1:
        raise ValueError(f"{name!r} の前の姿勢か，あとの戻りの区間がない")
    prev, hold = sequence.keyframes[i - 1], sequence.keyframes[i]
    if (prev.q, prev.balance, prev.trunk_roll) != (hold.q, hold.balance, hold.trunk_roll):
        raise ValueError(f"{name!r} が前のキーフレーム {prev.name!r} と同じ姿勢・補正の重み・狙いの傾きでない（時刻を移すと指令が跳ぶ）")
    start = sum(kf.duration for kf in sequence.keyframes[:i])
    return WaitSpan(start=start, end=start + hold.duration)


def timeout_value(value: float | str) -> float:
    """設定や環境変数の時間の上限 [s] を確かめて返す．0 は「上限なし」．負の値と，有限でない値は ValueError."""
    timeout = float(value)
    if not math.isfinite(timeout) or timeout < 0.0:
        raise ValueError(f"待つ時間の上限は 0 以上の有限の値（0 で上限なし）: {value}")
    return timeout


def with_hold_duration(sequence: PoseSequence, seconds: float, name: str = WAIT_KEYFRAME) -> PoseSequence:
    """name のキーフレームの時間を seconds にした列を返す．待った試行を，同じ時間だけ保持した列として解析するのに使う."""
    find_span(sequence, name)  # 待てる列であることを確かめる
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"保持の時間は正の有限の値: {seconds}")
    return PoseSequence(
        support=sequence.support,
        keyframes=tuple(replace(kf, duration=seconds) if kf.name == name else kf for kf in sequence.keyframes))


class WaitClock:
    """Timeline に渡す時刻を進める．span.start を過ぎたら，合図か時間の上限まで止める.

    timeout [s] は待つ時間の上限．0 なら上限なし（合図だけで戻る）．
    """

    def __init__(self, span: WaitSpan, timeout: float = 0.0) -> None:
        if not (math.isfinite(span.start) and math.isfinite(span.end) and 0.0 <= span.start < span.end):
            raise ValueError(f"待つ区間は有限で，0 <= start < end: {span}")
        self._span = span
        self._timeout = timeout_value(timeout)
        self._t = 0.0
        self._phase = Phase.BEFORE
        self._waited = 0.0
        self._released_by: Release | None = None

    @property
    def t(self) -> float:
        """Timeline に渡す時刻 [s]."""
        return self._t

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def waiting(self) -> bool:
        return self._phase is Phase.WAITING

    @property
    def waited(self) -> float:
        """保持の姿勢で待った時間 [s]．戻り始めたあとは，待ち終えた時点の値のまま."""
        return self._waited

    @property
    def released_by(self) -> Release | None:
        """戻り始めたきっかけ．まだ戻っていなければ None."""
        return self._released_by

    def advance(self, dt: float, release_requested: bool) -> float:
        """1 周期進め，Timeline に渡す時刻を返す．release_requested は，待っている間だけ見る."""
        if not (math.isfinite(dt) and dt > 0.0):  # NaN はどの大小比較も偽になるので，有限かどうかを先に見る
            raise ValueError(f"dt は正の有限の値: {dt}")
        if self._phase is Phase.BEFORE:
            self._t += dt
            if self._t >= self._span.start - _TIME_TOL:
                # 丸め誤差で区間の手前に残さない（Timeline が保持の区間として扱う時刻にする）
                self._t = max(self._t, self._span.start)
                self._phase = Phase.WAITING
        elif self._phase is Phase.WAITING:
            self._waited += dt
            timed_out = self._timeout > 0.0 and self._waited >= self._timeout - _TIME_TOL
            if release_requested or timed_out:
                self._released_by = Release.KEY if release_requested else Release.TIMEOUT
                self._t += self._span.end - self._span.start
                self._phase = Phase.AFTER
        else:
            self._t += dt
        return self._t
