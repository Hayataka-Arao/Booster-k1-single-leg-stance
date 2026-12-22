"""キーフレーム列から，途中までの動作だけを行う列を作る．ファイルは読まない.

実機で，全部の動作を通す前に手前の段階だけを試すためのもの．どの段階も，同じキーフレームの関節角を使う．

- shift: 重心を支持脚へ移し，足を上げずに止まってから，中央へ戻す
- low:   足を少しだけ浮かせ（clear の姿勢），止まってから，下ろして戻す
- full:  全部（そのまま）
"""
from __future__ import annotations

from dataclasses import replace

from k1pose.keyframes_io import PoseSequence
from k1pose.trajectory import Keyframe

STAGES = ("shift", "low", "full")
SHIFT_HOLD = 2.0  # shift で，重心を移した姿勢のまま止まる時間 [s]
LOW_HOLD = 2.0    # low で，足を浮かせた姿勢のまま止まる時間 [s]
_RETURN = ("settle", "unshift", "stand")  # 戻りの区間．settle はあるときだけ使う


def _by_name(sequence: PoseSequence, needed: tuple[str, ...]) -> dict[str, Keyframe]:
    found = {kf.name: kf for kf in sequence.keyframes}
    missing = [name for name in needed if name not in found]
    if missing:
        raise ValueError(f"この段階に必要なキーフレームがない: {missing}")
    return found


def select(sequence: PoseSequence, stage: str) -> PoseSequence:
    """stage の動作だけを行うキーフレーム列を返す．full なら元の列をそのまま返す.

    止まっている区間は，直前のキーフレームと同じ姿勢・同じ補正の重みのキーフレームを足して作る．
    low の止まっている区間は hold と名付ける（片脚支持の保持として，full の hold と同じ見方で確かめられるように）．
    """
    if stage not in STAGES:
        raise ValueError(f"stage は {STAGES} のどれか: {stage!r}")
    if stage == "full":
        return sequence
    kf = _by_name(sequence, ("ready", "shift", "clear", "touchdown", "unshift", "stand"))
    back = [kf[name] for name in _RETURN if name in kf]
    if stage == "shift":
        # 足を上げていないので，着地のあとの静止（settle）は要らない
        chosen = [kf["ready"], kf["shift"], replace(kf["shift"], name="shift_hold", duration=SHIFT_HOLD),
                  *(k for k in back if k.name != "settle")]
    else:
        chosen = [kf["ready"], kf["shift"], kf["clear"], replace(kf["clear"], name="hold", duration=LOW_HOLD),
                  kf["touchdown"], *back]
    return PoseSequence(support=sequence.support, keyframes=tuple(chosen))
