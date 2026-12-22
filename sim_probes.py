"""シミュレーション中の指令と姿勢を記録する（PC 専用．DESIGN.md 11.6 節）.

sim_check.run() が毎周期呼ぶ．タスク（実機で動くコード）には手を入れず，
タスクが返した指令と MuJoCo の状態を外から見るだけにする．

- CommandProbe: 足首補正の補正量が max_correction で切られた周期と，補正を足したあとの足首 roll の指令が
  ankle_roll_limit で切られた周期を，別々に数える
- PoseProbe: 支持脚の足首 roll の実際の角度，保持中の当てる面と支持脚の追従誤差，unshift を始めるときの両足の間隔
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from k1pose import balance, joints
from k1pose.pose_solver import (
    SINGLE_SUPPORT_PREFIXES,
    SOLE_CENTER,
    SOLE_THICKNESS,
    THIGH_SURFACE_OFFSET,
    BalanceReport,
    ContactReport,
    tilt_angles,
)

# タスクが返した指令（float32）と，ここで計算し直した指令が同じとみなす許容 [rad]
_SAME_COMMAND_TOL = 1e-5
# 切られたとみなす，切る前と後の差 [rad]
_CLIPPED_TOL = 1e-9


@dataclass
class ProbeResult:
    # 区間ごとの周期の数．balance_steps は足首補正が効いていた周期（重み > 0）
    balance_steps: Counter = field(default_factory=Counter)
    # そのうち，補正を足した足首 roll の指令が ankle_roll_limit（か可動域）で切られた周期
    roll_clipped_steps: Counter = field(default_factory=Counter)
    # そのうち，足首 roll か pitch の補正量が max_correction で切られた周期（指令が切られたかとは別に数える）．
    # 切る前の補正量が上限を超えた周期だけを数え，ちょうど上限に一致しただけの周期は数えない
    saturated_steps: Counter = field(default_factory=Counter)
    # 支持脚の足首 roll の実際の角度の絶対値の最大 [rad]（転倒を検出した周期まで）
    support_ankle_roll_max: float = 0.0
    # hold の区間での当てる面（contact_kind を渡したときだけ）．
    # hold_contact は高さと前後の平均，hold_contact_low / high は高さと前後それぞれの最小 / 最大．傾きはどれも最大
    hold_contact: ContactReport | None = None
    hold_contact_low: ContactReport | None = None
    hold_contact_high: ContactReport | None = None
    # unshift を始めた周期の，両足の足裏中心の左右の間隔 [m]
    unshift_foot_gap: float | None = None
    # hold の区間での支持脚の各関節の追従誤差（指令 − 実際の角度）の平均 [rad]．
    # PD 制御では，関節にかかる力 ÷ P ゲイン だけ指令からずれて釣り合う
    hold_tracking_error: dict[str, float] = field(default_factory=dict)
    # hold の区間で，当てる面か追従誤差の値が無効（NaN か無限大）だった周期の数．
    # 無効な値は平均・最小・最大に入れない（min / max は NaN を隠すことがある）．1 回でもあれば，その実行の記録は使わない
    hold_invalid_steps: int = 0

    def _rate(self, counts: Counter, prefixes: tuple[str, ...]) -> float | None:
        total = sum(n for seg, n in self.balance_steps.items() if seg.startswith(prefixes))
        if total == 0:
            return None
        return sum(n for seg, n in counts.items() if seg.startswith(prefixes)) / total

    def roll_clip_rate(self, prefixes: tuple[str, ...] = SINGLE_SUPPORT_PREFIXES) -> float | None:
        """補正が効いていた周期のうち，足首 roll の指令が上限で切られた割合（補正が効いた周期がなければ None）."""
        return self._rate(self.roll_clipped_steps, prefixes)

    def saturation_rate(self, prefixes: tuple[str, ...] = SINGLE_SUPPORT_PREFIXES) -> float | None:
        """補正が効いていた周期のうち，補正量が上限で切られた割合（補正が効いた周期がなければ None）."""
        return self._rate(self.saturated_steps, prefixes)


class CommandProbe:
    """タスクの足首補正を同じ状態から計算し直し，どの段階で切られたかを数える.

    タスク（JugglePosePolicy.inference）は，補正量を max_correction で切り（balance.ankle_correction），
    それをキーフレームの値に足してから ankle_roll_limit と可動域で切る（balance.apply_ankle_correction）．
    最後の指令だけを見ると 2 つを区別できないので，タスクと同じ関数で計算し直す．
    計算し直した指令がタスクの指令と合わなければ，タスクの処理が変わったとみなして止める．
    """

    def __init__(self, policy, result: ProbeResult) -> None:
        self.policy = policy
        self.result = result
        self._support = policy.sequence.support
        self._roll = joints.index(joints.leg_joint(self._support, "ankle_roll"))
        self._pitch = joints.index(joints.leg_joint(self._support, "ankle_pitch"))

    def update(self, t: float, target) -> None:
        """policy_step の直後（状態を更新する前）に呼ぶ.

        t はタスクの時刻（policy_step を呼んだ回数 × policy_dt）．target は policy_step の戻り値．
        """
        policy, cfg = self.policy, self.policy.cfg
        sample = policy.timeline.sample(t)
        if not cfg.balance or sample.balance <= 0.0:
            return
        state = policy.robot.data
        roll, pitch = balance.tilt_from_quat(state.root_quat_w.tolist())
        tilt0 = policy._tilt0  # 開始時の傾き（タスクが差し引いている値）
        tilt = (roll - tilt0[0] - sample.trunk_roll, pitch - tilt0[1])
        corr = balance.ankle_correction(tilt, state.root_ang_vel_b.tolist(), policy.gains)
        command = balance.apply_ankle_correction(
            list(sample.q), self._support, corr, sample.balance, roll_limit=cfg.ankle_roll_limit)
        for i in (self._roll, self._pitch):
            if abs(command[i] - float(target[i])) > _SAME_COMMAND_TOL:
                raise RuntimeError(
                    f"t={t:.2f} s: タスクの足首補正を再現できない（{joints.JOINT_NAMES[i]}: "
                    f"計算 {command[i]:.5f}，タスク {float(target[i]):.5f}）．sim_probes.CommandProbe を task.py に合わせる")
        seg = sample.segment
        self.result.balance_steps[seg] += 1
        before_clip = sample.q[self._roll] + sample.balance * corr[0]
        if abs(before_clip - command[self._roll]) > _CLIPPED_TOL:
            self.result.roll_clipped_steps[seg] += 1
        # 切る前の補正量は，上限を外した同じ関数で求める
        raw = balance.ankle_correction(tilt, state.root_ang_vel_b.tolist(),
                                       replace(policy.gains, max_correction=math.inf))
        if max(abs(raw[0]), abs(raw[1])) > policy.gains.max_correction + _CLIPPED_TOL:
            self.result.saturated_steps[seg] += 1


def sole_center(data, side: str) -> tuple[np.ndarray, np.ndarray]:
    """足裏の中心の位置と，足の向き（回転行列）."""
    body = data.body(f"{side}_ankle_roll_link")
    rot = body.xmat.reshape(3, 3)
    return body.xpos + rot @ SOLE_CENTER, rot


def _horizontal(v: np.ndarray) -> np.ndarray:
    h = np.array([v[0], v[1], 0.0])
    return h / np.linalg.norm(h)


def measure_contact(data, support: str, kind: str) -> ContactReport:
    """MuJoCo の状態から，遊脚の当てる面の高さ（床から）・前後（支持足の足裏中心から，支持足の向き）・傾きを求める.

    定義は PoseSolver.contact_report() と同じ．あちらは支持足が床に平らだと仮定した静的な値，
    こちらはシミュレーション中の実際の足の位置と向きを使う．
    """
    if kind not in ("instep", "thigh"):
        raise ValueError(f"kind は instep か thigh: {kind}")
    swing = joints.other_side(support)
    sup_sole, sup_rot = sole_center(data, support)
    forward = _horizontal(sup_rot[:, 0])
    if kind == "instep":
        sole, rot = sole_center(data, swing)
        top = sole + rot @ np.array([0.0, 0.0, SOLE_THICKNESS])
        tilt = math.acos(min(1.0, max(-1.0, float(rot[2, 2]))))
        return ContactReport(height=float(top[2]), forward=float((top - sup_sole) @ forward), tilt=tilt)
    hip = data.body(f"{swing}_hip_pitch_link").xpos
    knee = data.body(f"{swing}_knee_pitch_link").xpos
    mid, axis = 0.5 * (hip + knee), knee - hip
    return ContactReport(height=float(mid[2]) + THIGH_SURFACE_OFFSET, forward=float((mid - sup_sole) @ forward),
                         tilt=abs(math.asin(float(axis[2]) / float(np.linalg.norm(axis)))))


def _heading_frame(sup_rot: np.ndarray) -> np.ndarray:
    """支持足の向きに合わせた水平な座標（x は支持足の前，z は鉛直上）．列が各軸."""
    x = _horizontal(sup_rot[:, 0])
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack([x, np.cross(z, x), z])


def measure_balance(data, support: str) -> BalanceReport:
    """MuJoCo の状態から，重心の水平位置・胴体の傾き・遊脚の足裏の位置と傾きを求める.

    定義は PoseSolver.report() と同じ．あちらは支持足が床に平らだと仮定した静的な値，
    こちらはシミュレーション中の実際の位置と向きを使う．支持足が床に平らなら同じ値になる．
    遊脚の足裏の高さは床（z = 0）から測る．
    """
    sup_sole, sup_rot = sole_center(data, support)
    swing_sole, swing_rot = sole_center(data, joints.other_side(support))
    frame = _heading_frame(sup_rot)
    com = frame.T @ (data.subtree_com[1] - sup_sole)
    swing = frame.T @ (swing_sole - sup_sole)
    roll, pitch = tilt_angles(frame.T @ data.body("trunk").xmat.reshape(3, 3))
    return BalanceReport(
        com_offset=(float(com[0]), float(com[1])),
        trunk_roll=roll,
        trunk_pitch=pitch,
        swing_sole=(float(swing[0]), float(swing[1]), float(swing_sole[2])),
        swing_tilt=tilt_angles(frame.T @ swing_rot),
    )


def support_foot_tilt(data, support: str) -> tuple[float, float]:
    """支持足の足裏の，床に対する傾き (roll, pitch) [rad]．床に平らなら (0, 0)."""
    _, sup_rot = sole_center(data, support)
    return tilt_angles(_heading_frame(sup_rot).T @ sup_rot)


def foot_gap(data, support: str) -> float:
    """両足の足裏中心の，支持足の左右方向の間隔 [m]."""
    sup_sole, sup_rot = sole_center(data, support)
    other_sole, _ = sole_center(data, joints.other_side(support))
    return abs(float((other_sole - sup_sole) @ _horizontal(sup_rot[:, 1])))


class PoseProbe:
    """MuJoCo の状態から，実際の関節角と足の位置を記録する."""

    def __init__(self, data, support: str, result: ProbeResult, contact_kind: str | None = None) -> None:
        self.data = data
        self.support = support
        self.result = result
        self.contact_kind = contact_kind
        self._ankle_roll = 7 + joints.index(joints.leg_joint(support, "ankle_roll"))  # qpos は先頭 7 つが胴体
        self._contacts: list[ContactReport] = []
        self._prev_segment: str | None = None
        self._leg = [joints.index(joints.leg_joint(support, j)) for j in joints.LEG_JOINTS]
        self._errors: list[np.ndarray] = []

    def update(self, segment: str | None, target=None) -> None:
        """target は関節に実際に送った指令（遅れを入れたあとの値）．渡すと，hold の間の支持脚の追従誤差を記録する."""
        r = self.result
        invalid = False  # この周期に無効な値があったか．追従誤差と当てる面の両方が無効でも 1 周期として数える
        if segment == "hold" and target is not None:
            command = np.array([float(target[i]) for i in self._leg])
            error = command - self.data.qpos[[7 + i for i in self._leg]]
            if np.isfinite(error).all():
                self._errors.append(error)
            else:
                invalid = True
        r.support_ankle_roll_max = max(r.support_ankle_roll_max, abs(float(self.data.qpos[self._ankle_roll])))
        if segment == "hold" and self.contact_kind is not None:
            contact = measure_contact(self.data, self.support, self.contact_kind)
            if all(math.isfinite(v) for v in (contact.height, contact.forward, contact.tilt)):
                self._contacts.append(contact)
            else:
                invalid = True
        r.hold_invalid_steps += int(invalid)
        if segment == "unshift" and self._prev_segment != "unshift":
            r.unshift_foot_gap = foot_gap(self.data, self.support)
        self._prev_segment = segment

    def finish(self) -> None:
        """hold の間に記録した当てる面（平均と最小・最大）と追従誤差（平均）をまとめる."""
        if self._errors:
            mean = np.mean(self._errors, axis=0)
            self.result.hold_tracking_error = {
                joints.JOINT_NAMES[i]: float(e) for i, e in zip(self._leg, mean, strict=True)}
        if self._contacts:
            heights = [c.height for c in self._contacts]
            forwards = [c.forward for c in self._contacts]
            tilt = max(c.tilt for c in self._contacts)
            r = self.result
            r.hold_contact = ContactReport(float(np.mean(heights)), float(np.mean(forwards)), tilt)
            r.hold_contact_low = ContactReport(min(heights), min(forwards), tilt)
            r.hold_contact_high = ContactReport(max(heights), max(forwards), tilt)
