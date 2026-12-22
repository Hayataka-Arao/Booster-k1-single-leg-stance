"""着地のあとも足首補正を残すキーフレーム列を作る．ファイルは読まない.

既定のキーフレームは，足を下ろす区間（touchdown）で補正の重みを 1 から 0 へ下げ，着地のあとは補正しない
（両足が着いていれば片方の足首を動かしても体は回らない，という前提．DESIGN.md 4 章）．
シミュレーションでは，着地のあとも荷重のほとんどが支持足にかかっていて，この前提が当てはまらなかった（DESIGN.md 12.6 節）．
keep_balance() は，関節角と時間はそのままに，touchdown と settle の重みだけを 1 にする．
重みは，そのあとの unshift の間に 1 から 0 へ下がる．
"""
from __future__ import annotations

from dataclasses import replace

from k1pose.keyframes_io import PoseSequence

# 補正を残すキーフレーム．settle はあるときだけ（2026-12-18 より前のキーフレームにはない）
LANDING_KEYFRAMES = ("touchdown", "settle")


def keep_balance(sequence: PoseSequence) -> PoseSequence:
    """touchdown と settle の補正の重みを 1 にしたキーフレーム列を返す．ほかの値は変えない."""
    names = [kf.name for kf in sequence.keyframes]
    if "touchdown" not in names:
        raise ValueError("着地のキーフレーム（touchdown）がない")
    return PoseSequence(
        support=sequence.support,
        keyframes=tuple(replace(kf, balance=1.0) if kf.name in LANDING_KEYFRAMES else kf for kf in sequence.keyframes))
