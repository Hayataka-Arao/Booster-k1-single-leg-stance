"""足首補正が狙う胴体の傾きに上限をかけたキーフレーム列を作る．ファイルは読まない.

キーフレームの trunk_roll は，片脚支持で胴体を支持脚の側へ傾ける量（既定 0.10 rad）で，足首補正はここからのずれを直す．
実機では，体重のかかった支持脚の hip roll が指令から 0.045 rad ほどずれ，胴体はこの傾きに届かない
（2026-12-19 の実機の記録．DESIGN.md 15 章）．届かない分を足首補正が押し続ける．
cap_trunk_roll() は，関節角と時間，補正の重みはそのままに，補正が狙う傾きだけを max_roll までにする．

設定やコマンドラインから受け取る上限は，「0 以下なら無効，正なら上限」という約束で渡される．
NaN や無限大は，大小比較がすべて偽になって「無効」と区別できないので，入口（roll_cap_value，apply_roll_cap）で止める．
"""
from __future__ import annotations

import math
from dataclasses import replace

from k1pose.keyframes_io import PoseSequence


def roll_cap_value(value: float | str) -> float:
    """設定やコマンドラインの上限 [rad] を確かめて返す．有限でなければ ValueError（argparse の type にも使える）.

    0 以下の有限の値は「無効」を表すので，そのまま返す．
    """
    cap = float(value)
    if not math.isfinite(cap):
        raise ValueError(f"狙う傾きの上限は有限の値（0 以下で無効）: {value}")
    return cap


def apply_roll_cap(sequence: PoseSequence, roll_cap: float) -> PoseSequence:
    """roll_cap [rad] が正なら上限をかけた列を，0 以下なら元の列をそのまま返す．有限でなければ ValueError."""
    cap = roll_cap_value(roll_cap)
    return cap_trunk_roll(sequence, cap) if cap > 0.0 else sequence


def cap_trunk_roll(sequence: PoseSequence, max_roll: float) -> PoseSequence:
    """trunk_roll の大きさを max_roll [rad] までにしたキーフレーム列を返す（向きは変えない）．ほかの値は変えない."""
    if not math.isfinite(max_roll) or max_roll <= 0.0:
        raise ValueError(f"max_roll は正の有限の値: {max_roll}")
    return PoseSequence(
        support=sequence.support,
        keyframes=tuple(
            replace(kf, trunk_roll=math.copysign(min(abs(kf.trunk_roll), max_roll), kf.trunk_roll))
            for kf in sequence.keyframes))
