"""MuJoCo の順運動学で，重心が支持足の上に来る姿勢を解く（PC 専用，mujoco と scipy が必要）.

解き方:
- 支持足の足裏を床に平らに置いたとして，胴体の向きを足から逆算する．
- 支持脚の hip_pitch, hip_roll, ankle_pitch, ankle_roll の 4 つを動かし，
  「全身の重心の水平位置を目標に合わせる」「胴体を鉛直に保つ」を最小二乗で満たす．
- 両足支持のときは，両脚に同じ角度を入れる．こうすると両足とも平らで同じ高さに着く．
- 遊脚の足裏の位置も決めたいときは，遊脚の 5 関節も一緒に動かし，足裏を平らにしてその位置に置く．

ここで決まるのは決め打ちのキーフレームで，実行時には使わない（実機に mujoco は要らない）．
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise

import mujoco
import numpy as np
from scipy.optimize import least_squares

from k1pose import joints
from k1pose.joints import PREPARE_POSE
from k1pose.keyframes_io import PoseSequence
from k1pose.trajectory import Keyframe

# 足裏の接触箱（MJCF の ankle_roll_link の box: 中心 (0.026, 0, -0.02)，半幅 0.09 × 0.035 × 0.018）
SOLE_CENTER = np.array([0.026, 0.0, -0.038])
SOLE_HALF_LENGTH = 0.09
SOLE_HALF_WIDTH = 0.035
# 足裏の箱の厚さ．甲の上面は，足裏の中心から足の上向きにこの厚さだけ進んだ面とする（実機の甲の形とは違う）
SOLE_THICKNESS = 0.036
# 腿の上面の代わりの指標: 股関節と膝を結ぶ線の中点から，この高さだけ上の点．
# 値は MJCF の hip_yaw_link の接触円柱の半径を借りた．その円柱は股関節の近くにしかなく，
# 中点には接触形状がないので，実機の腿の厚さでも MuJoCo の接触面でもない
THIGH_SURFACE_OFFSET = 0.04
# 腿を水平にする遊脚の hip pitch（胴体が鉛直のとき）
THIGH_LEVEL_HIP_PITCH = -math.pi / 2

_SUPPORT_SOLVED = ("hip_pitch", "hip_roll", "ankle_pitch", "ankle_roll")
_SWING_SOLVED = ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "ankle_roll")

# 片脚支持のキーフレームの名前の先頭
SINGLE_SUPPORT_PREFIXES = ("clear", "lift", "hold", "lower", "reclear")
# 解いた姿勢を使ってよいかの許容（static_problems，contact_problems）
COM_MARGIN = 0.01  # 片脚支持で，重心が足裏の端からこれより内側にあること [m]
TRUNK_TILT_TOL = 0.05  # 胴体の傾きの，目標からのずれ [rad]
CONTACT_POS_TOL = 0.005  # 当てる面の高さ・前後の，目標からのずれ [m]
CONTACT_TILT_TOL = math.radians(2.0)  # 当てる面の水平からの傾き [rad]

# 最小二乗の重み（この量のずれを 1 とみなす）
_TOL_COM = 0.002     # [m]
_TOL_TILT = 0.05     # [rad]
_TOL_SOLE = 0.002    # [m]
_TOL_FLAT = 0.02     # [rad]


@dataclass(frozen=True)
class PoseTargets:
    """見た目を決める決め打ちの値．角度は rad．左右は support から決まる.

    swing_hip_roll は「体の外へ開く向き」を正とする．
    arm_roll は「水平（Tポーズ）から下げる角」を正とする
    （0.0 で水平，1.3 で体側，小さくするほど腕が広がり 0.7〜0.8 で斜め 45〜50° 程度になる）．
    """

    support: str = "right"
    support_knee: float = 0.35
    swing_hip_pitch: float = -1.45
    swing_knee: float = 1.15
    swing_ankle_pitch: float = 0.2
    swing_hip_roll: float = 0.0
    head_pitch: float = 0.5
    arm_roll: float = 1.0
    elbow_pitch: float = 0.0
    # 片脚支持で，重心を支持足の中心から内側（遊脚側）へずらす量 [m]．
    # 2026-12-16 の実機試験で，左足を浮かせた瞬間に遊脚側へ倒れたため 0 にした（初版は 0.015）
    com_inward: float = 0.0
    # 両足支持（shift）での重心の寄せ量 [m]．両足支持では胴体を傾けても足首 roll がほとんど減らないので，
    # 足首 roll が実機で止まった角度（−0.317 rad）に近づかないよう初版と同じ 0.015 にする
    shift_com_inward: float = 0.015
    # 片脚支持で胴体を支持脚側へ傾ける角度 [rad]．重心を支持足の上へ運ぶ量の一部を股関節に受け持たせ，
    # 支持脚の足首 roll を減らす（足首補正に使える余裕を残す）
    trunk_lean: float = 0.10
    # 足を離すとき・着くときに，元の位置の真上で止める高さ [m]
    clearance: float = 0.03


@dataclass(frozen=True)
class ContactSpec:
    """ボールに当てる部位の条件（DESIGN.md 11 章）.

    instep: 甲の上面を水平にし，床から height [m] の高さ，支持足の足裏中心より forward [m] 前に置く．
    thigh: 腿を水平にし（胴体は鉛直），遊脚の膝を swing_knee [rad] にする．高さと前後は姿勢で決まる．
    """

    kind: str
    height: float = 0.15
    forward: float = 0.08
    swing_knee: float = math.pi / 2

    def __post_init__(self) -> None:
        if self.kind not in ("instep", "thigh"):
            raise ValueError(f"kind は instep か thigh: {self.kind}")
        if self.kind == "instep" and self.height <= SOLE_THICKNESS:
            raise ValueError(f"甲の高さは足裏の厚さ {SOLE_THICKNESS} m より大きく: {self.height}")


@dataclass(frozen=True)
class ContactReport:
    """当てる面の位置と傾き．支持足の足裏中心から見た値（世界の x 前，z 上）."""

    height: float
    forward: float
    # 当てる面の水平からの傾き [rad]（0 で水平，向きによらず 0 以上）．
    # 甲は面の法線と鉛直のなす角（roll と pitch の両方を含む），腿は股関節と膝を結ぶ線と水平面のなす角
    tilt: float


@dataclass(frozen=True)
class Timing:
    ready: float = 2.0
    shift: float = 2.5
    unload: float = 1.5
    lift: float = 2.0
    hold: float = 5.0
    stand: float = 2.0
    # 着地（touchdown）のあと，重心を中央へ戻し始める（unshift）前に，着地した姿勢のまま両足で止まる時間 [s]．0 で入れない
    settle: float = 1.0
    # 重心を中央へ戻す（unshift）時間 [s]．0 なら shift と同じ
    unshift: float = 4.0


@dataclass(frozen=True)
class BalanceReport:
    com_offset: tuple[float, float]  # 支持足の足裏中心から見た重心の水平位置 [m]（世界の x 前，y 左）
    trunk_roll: float
    trunk_pitch: float
    swing_sole: tuple[float, float, float]  # 支持足の足裏中心から見た遊脚の足裏中心 [m]
    swing_tilt: tuple[float, float]  # 遊脚の足裏の傾き (roll, pitch) [rad]

    @property
    def swing_sole_height(self) -> float:
        return self.swing_sole[2]

    def inside_sole(self, margin: float = 0.0) -> bool:
        x, y = self.com_offset
        return abs(x) <= SOLE_HALF_LENGTH - margin and abs(y) <= SOLE_HALF_WIDTH - margin


def tilt_angles(rot: np.ndarray) -> tuple[float, float]:
    """回転行列の上向きの軸（第 3 列）から，傾き (roll, pitch) [rad] を求める．roll は右，pitch は前へ倒れる向きが正."""
    z = rot[:, 2]
    return float(np.arctan2(-z[1], z[2])), float(np.arctan2(z[0], z[2]))


def _limits(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([joints.JOINT_LIMITS[n][0] for n in names])
    hi = np.array([joints.JOINT_LIMITS[n][1] for n in names])
    return lo, hi


class PoseSolver:
    def __init__(self, mjcf_path: str) -> None:
        self.model = mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = mujoco.MjData(self.model)
        names = tuple(self.model.joint(i).name for i in range(1, self.model.njnt))
        if names != joints.JOINT_NAMES:
            raise ValueError("MJCF の関節順が joints.JOINT_NAMES と違います")

    # ---- 順運動学 ----
    def _forward(self, q: np.ndarray) -> None:
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        d.qpos[7:] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

    def _sole(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        body = self.data.body(f"{side}_ankle_roll_link")
        rot = body.xmat.reshape(3, 3).copy()
        return body.xpos + rot @ SOLE_CENTER, rot

    def report(self, q, support: str) -> BalanceReport:
        """支持足を床に平らに置いたときの重心位置・胴体の傾き・遊脚の足裏の位置."""
        self._forward(np.asarray(q, dtype=float))
        sup_sole, rot_trunk_sup = self._sole(support)
        swing_sole, rot_trunk_swing = self._sole(joints.other_side(support))
        rot_world_trunk = rot_trunk_sup.T  # 足裏が水平になる胴体の向き
        com = rot_world_trunk @ (self.data.subtree_com[1] - sup_sole)
        swing = rot_world_trunk @ (swing_sole - sup_sole)
        roll, pitch = tilt_angles(rot_world_trunk)
        return BalanceReport(
            com_offset=(float(com[0]), float(com[1])),
            trunk_roll=roll,
            trunk_pitch=pitch,
            swing_sole=(float(swing[0]), float(swing[1]), float(swing[2])),
            swing_tilt=tilt_angles(rot_world_trunk @ rot_trunk_swing),
        )

    def contact_report(self, q, support: str, kind: str) -> ContactReport:
        """遊脚の当てる面（甲の上面か腿の上面）の位置と傾き."""
        if kind not in ("instep", "thigh"):
            raise ValueError(f"kind は instep か thigh: {kind}")
        self._forward(np.asarray(q, dtype=float))
        sup_sole, rot_trunk_sup = self._sole(support)
        rot = rot_trunk_sup.T  # 支持足の足裏が水平になる向き
        swing = joints.other_side(support)
        if kind == "instep":
            swing_sole, rot_trunk_swing = self._sole(swing)
            rot_foot = rot @ rot_trunk_swing
            # 箱の上面の中心．足が傾いていれば，その分だけ位置もずれる
            top = rot @ (swing_sole - sup_sole) + rot_foot @ np.array([0.0, 0.0, SOLE_THICKNESS])
            tilt = math.acos(min(1.0, max(-1.0, float(rot_foot[2, 2]))))
            return ContactReport(height=float(top[2]), forward=float(top[0]), tilt=tilt)
        hip = rot @ (self.data.body(f"{swing}_hip_pitch_link").xpos - sup_sole)
        knee = rot @ (self.data.body(f"{swing}_knee_pitch_link").xpos - sup_sole)
        mid, axis = 0.5 * (hip + knee), knee - hip
        return ContactReport(height=float(mid[2]) + THIGH_SURFACE_OFFSET, forward=float(mid[0]),
                             tilt=abs(math.asin(float(axis[2]) / float(np.linalg.norm(axis)))))

    # ---- 解く ----
    def solve(
        self,
        q_seed,
        support: str,
        double_support: bool,
        com_ratio: float = 1.0,
        com_inward: float = 0.0,
        swing_sole_target: tuple[float, float, float] | None = None,
        trunk_lean: float = 0.0,
    ) -> np.ndarray:
        """支持脚の 4 関節（と必要なら遊脚の 5 関節）を解く.

        重心の目標は，支持足の足裏中心から遊脚側へ com_inward [m] ずらした点．
        double_support が真なら，両脚に同じ角度を入れ，重心を両足の中点からその点へ
        com_ratio（0: 中点，1: その点）だけ寄せる．
        swing_sole_target を渡すと（片脚支持のときだけ），遊脚の足裏を平らにしてその位置へ置く．
        高さ 0 の位置を渡せば，両足を床に着けたまま左右の脚を別々に解ける（胴体を傾けられる）．
        trunk_lean [rad] は胴体を支持脚側へ傾ける目標（0 で鉛直）．
        """
        if double_support and swing_sole_target is not None:
            raise ValueError("両足支持では遊脚の位置は指定できません")
        q0 = np.asarray(q_seed, dtype=float).copy()
        other = joints.other_side(support)
        sup_names = [joints.leg_joint(support, j) for j in _SUPPORT_SOLVED]
        names = list(sup_names)
        mirror_names: list[str] = []
        if double_support:
            # 両脚を同じ形にするので，膝も支持脚に合わせる
            q0[joints.index(joints.leg_joint(other, "knee_pitch"))] = q0[
                joints.index(joints.leg_joint(support, "knee_pitch"))]
            mirror_names = [joints.leg_joint(other, j) for j in _SUPPORT_SOLVED]
            lo_s, hi_s = _limits(sup_names)
            lo_o, hi_o = _limits(mirror_names)
            lo, hi = np.maximum(lo_s, lo_o), np.minimum(hi_s, hi_o)
        else:
            if swing_sole_target is not None:
                names += [joints.leg_joint(other, j) for j in _SWING_SOLVED]
            lo, hi = _limits(names)
        idx = [joints.index(n) for n in names]
        idx_mirror = [joints.index(n) for n in mirror_names]
        inward = np.array([0.0, com_inward if support == "right" else -com_inward])
        # report の roll は右へ倒れる向きが正
        roll_target = trunk_lean if support == "right" else -trunk_lean

        def compose(x: np.ndarray) -> np.ndarray:
            q = q0.copy()
            q[idx] = x
            if double_support:
                q[idx_mirror] = x
            return q

        def residual(x: np.ndarray) -> list[float]:
            r = self.report(compose(x), support)
            target = inward
            if double_support:
                mid = 0.5 * np.array(r.swing_sole[:2])
                target = mid + com_ratio * (inward - mid)
            res = [
                (r.com_offset[0] - target[0]) / _TOL_COM,
                (r.com_offset[1] - target[1]) / _TOL_COM,
                (r.trunk_roll - roll_target) / _TOL_TILT,
                r.trunk_pitch / _TOL_TILT,
            ]
            if swing_sole_target is not None:
                res += [(a - b) / _TOL_SOLE for a, b in zip(r.swing_sole, swing_sole_target)]
                res += [r.swing_tilt[0] / _TOL_FLAT, r.swing_tilt[1] / _TOL_FLAT]
            return res

        x0 = np.clip(q0[idx], lo, hi)
        result = least_squares(residual, x0, bounds=(lo, hi))
        if not result.success:
            raise RuntimeError(f"姿勢の最適化が収束しませんでした: {result.message}")
        return compose(result.x)


def static_problems(reports: list[tuple[str, BalanceReport]], targets: PoseTargets) -> list[str]:
    """解いたキーフレームの重心と胴体の傾きを確かめ，使えない理由を返す（空なら問題なし）.

    最小二乗が収束しても，可動域に当たるなどして残差が残ることがあるので，解いたあとに確かめる．
    """
    problems = []
    # 片脚支持では胴体を支持脚側へ trunk_lean だけ傾ける（右へ倒れる向きが正）．両足支持では鉛直
    single_lean = targets.trunk_lean if targets.support == "right" else -targets.trunk_lean
    for name, r in reports:
        # NaN はどの大小比較も偽になり，下の検査をすり抜けるので，先に確かめる
        if not all(math.isfinite(v) for v in (*r.com_offset, r.trunk_roll, r.trunk_pitch)):
            problems.append(f"{name}: 重心か胴体の傾きの値が無効（NaN か無限大）")
            continue
        single = name.startswith(SINGLE_SUPPORT_PREFIXES)
        if single and not r.inside_sole(margin=COM_MARGIN):
            problems.append(f"{name}: 重心が足裏の端から {COM_MARGIN * 100:.0f} cm 以内")
        lean = single_lean if single else 0.0
        if abs(r.trunk_roll - lean) > TRUNK_TILT_TOL or abs(r.trunk_pitch) > TRUNK_TILT_TOL:
            problems.append(f"{name}: 胴体の傾きが目標からずれている"
                            f"（roll={r.trunk_roll:.3f}，pitch={r.trunk_pitch:.3f}）")
    return problems


def contact_problems(spec: ContactSpec, report: ContactReport) -> list[str]:
    """当てる面が条件（DESIGN.md 11.2 節）を満たしていない理由を返す（空なら満たしている）."""
    # NaN はどの大小比較も偽になり，下の検査をすり抜けるので，先に確かめる
    if not all(math.isfinite(v) for v in (report.height, report.forward, report.tilt)):
        return ["当てる面の値が無効（NaN か無限大）"]
    problems = []
    if report.tilt > CONTACT_TILT_TOL:
        problems.append(f"当てる面が水平から {math.degrees(report.tilt):.1f}° 傾いている")
    if spec.kind == "instep" and (abs(report.height - spec.height) > CONTACT_POS_TOL
                                  or abs(report.forward - spec.forward) > CONTACT_POS_TOL):
        problems.append(f"甲が目標に届かない（高さ {report.height * 100:.1f} cm，前後 {report.forward * 100:+.1f} cm）")
    return problems


def sequence_problems(solver: PoseSolver, seq: PoseSequence, reports: list[tuple[str, BalanceReport]],
                      targets: PoseTargets, contact: ContactSpec | None = None) -> list[str]:
    """build_sequence の結果を保存・評価してよいかを確かめる．solve_keyframes.py と sweep_contact.py が共通で使う."""
    problems = static_problems(reports, targets)
    if contact is not None:
        hold = next(kf for kf in seq.keyframes if kf.name == "hold")
        problems += contact_problems(contact, solver.contact_report(hold.q, targets.support, contact.kind))
    return problems


def _base_pose(t: PoseTargets) -> np.ndarray:
    """腕・頭・膝を決め打ちの値にした，解く前の姿勢（両脚はまだ揃っている）."""
    q = np.array(PREPARE_POSE, dtype=float)

    def set_(name: str, v: float) -> None:
        q[joints.index(name)] = v

    set_("aahead_pitch_joint", t.head_pitch)
    set_("left_shoulder_roll_joint", -t.arm_roll)
    set_("right_shoulder_roll_joint", t.arm_roll)
    set_("left_elbow_pitch_joint", t.elbow_pitch)
    set_("right_elbow_pitch_joint", t.elbow_pitch)
    for side in joints.SIDES:
        set_(joints.leg_joint(side, "knee_pitch"), t.support_knee)
    return q


def _swing_final(t: PoseTargets) -> dict[str, float]:
    swing = joints.other_side(t.support)
    outward = 1.0 if swing == "left" else -1.0  # 左脚は正で外へ開く
    return {
        joints.leg_joint(swing, "hip_pitch"): t.swing_hip_pitch,
        joints.leg_joint(swing, "hip_roll"): outward * t.swing_hip_roll,
        joints.leg_joint(swing, "hip_yaw"): 0.0,
        joints.leg_joint(swing, "knee_pitch"): t.swing_knee,
        joints.leg_joint(swing, "ankle_pitch"): t.swing_ankle_pitch,
        joints.leg_joint(swing, "ankle_roll"): 0.0,
    }


def _swing_final_for_contact(solver: PoseSolver, targets: PoseTargets, contact: ContactSpec,
                             clear: np.ndarray) -> dict[str, float]:
    """当てる部位の条件から，遊脚の目標の関節角を決める."""
    support = targets.support
    swing = joints.other_side(support)
    names = [joints.leg_joint(swing, j) for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch",
                                                  "ankle_pitch", "ankle_roll")]
    if contact.kind == "instep":
        # 遊脚の足裏を平らにして目標の位置へ置く．甲の上面は足裏より SOLE_THICKNESS 上
        # 左右の位置は足を離した位置（clear）のまま，前後は支持足の足裏中心から測る
        _, sy, _ = solver.report(clear, support).swing_sole
        q = solver.solve(clear, support, double_support=False, com_inward=targets.com_inward,
                         swing_sole_target=(contact.forward, sy, contact.height - SOLE_THICKNESS),
                         trunk_lean=targets.trunk_lean)
        return {n: float(q[joints.index(n)]) for n in names}
    hip, knee = THIGH_LEVEL_HIP_PITCH, contact.swing_knee
    ankle_name = joints.leg_joint(swing, "ankle_pitch")
    lo, hi = joints.JOINT_LIMITS[ankle_name]
    # 足は床と平行にしておく（届かなければ可動域の端）
    ankle = min(max(-(hip + knee), lo), hi)
    return dict(zip(names, (hip, 0.0, 0.0, knee, ankle, 0.0), strict=True))


def _check_lift_fractions(fractions: tuple[float, ...]) -> None:
    """(0, 1] で単調増加し，1.0 で終わること（浮動小数の等号比較はしない）."""
    if not fractions or not math.isclose(fractions[-1], 1.0):
        raise ValueError(f"lift_fractions は 1.0 で終わる: {fractions}")
    if fractions[0] <= 0.0 or any(b <= a for a, b in pairwise(fractions)):
        raise ValueError(f"lift_fractions は (0, 1] で単調増加: {fractions}")


def build_sequence(
    solver: PoseSolver,
    targets: PoseTargets | None = None,
    timing: Timing | None = None,
    lift_fractions: tuple[float, ...] = (0.35, 0.7, 1.0),
    contact: ContactSpec | None = None,
) -> tuple[PoseSequence, list[tuple[str, BalanceReport]]]:
    """立った姿勢 → 腰を落とす → 重心を支持足へ → 足を真上に離す → 目標の形へ上げる → 保持 → 逆順.

    足を離した位置（clear）から目標の形までは関節角を lift_fractions で刻み，
    そのつど支持脚を解き直して重心が足裏から出ないようにする．
    戻るときも clear を通るので，足は元の位置に真上から着く．
    contact を渡すと，遊脚の目標の形を targets の swing_* ではなく当てる部位の条件から決める．
    """
    targets = targets or PoseTargets()
    timing = timing or Timing()
    _check_lift_fractions(lift_fractions)
    support = targets.support
    base = _base_pose(targets)
    ready = solver.solve(base, support, double_support=True, com_ratio=0.0)
    shift = solver.solve(ready, support, double_support=True, com_ratio=1.0,
                         com_inward=targets.shift_com_inward)
    sx, sy, sz = solver.report(shift, support).swing_sole
    clear = solver.solve(shift, support, double_support=False, com_inward=targets.com_inward,
                         swing_sole_target=(sx, sy, sz + targets.clearance), trunk_lean=targets.trunk_lean)

    final = _swing_final(targets) if contact is None else _swing_final_for_contact(solver, targets, contact, clear)
    lifts, seed = [], clear
    for f in lift_fractions:
        q = seed.copy()
        for name, goal in final.items():
            i = joints.index(name)
            q[i] = clear[i] + (goal - clear[i]) * f
        q = solver.solve(q, support, double_support=False, com_inward=targets.com_inward,
                         trunk_lean=targets.trunk_lean)
        lifts.append((f, q))
        seed = q

    step = timing.lift / len(lifts)
    kfs = [
        Keyframe("ready", timing.ready, tuple(ready), 0.0),
        Keyframe("shift", timing.shift, tuple(shift), 0.0),
        Keyframe("clear", timing.unload, tuple(clear), 1.0),
    ]
    kfs.extend(Keyframe(f"lift_{f:.2f}", step, tuple(q), 1.0) for f, q in lifts)
    kfs.append(Keyframe("hold", timing.hold, tuple(lifts[-1][1]), 1.0))
    kfs.extend(Keyframe(f"lower_{f:.2f}", step, tuple(q), 1.0) for f, q in reversed(lifts[:-1]))
    kfs.extend([
        Keyframe("reclear", step, tuple(clear), 1.0),
        Keyframe("touchdown", timing.unload, tuple(shift), 0.0),
    ])
    if timing.settle > 0.0:
        # 着地した姿勢（両足支持，重心は支持足の側）のまま止まってから unshift を始める（DESIGN.md 10.4 節）
        kfs.append(Keyframe("settle", timing.settle, tuple(shift), 0.0))
    kfs.extend([
        Keyframe("unshift", timing.unshift if timing.unshift > 0.0 else timing.shift, tuple(ready), 0.0),
        Keyframe("stand", timing.stand, PREPARE_POSE, 0.0),
    ])

    # 解いた姿勢の胴体の傾きを，足首補正の目標として持たせる
    kfs = [replace(kf, trunk_roll=solver.report(kf.q, support).trunk_roll) if kf.name != "stand" else kf
           for kf in kfs]
    for kf in kfs:
        bad = joints.out_of_limits(kf.q)
        if bad:
            raise ValueError(f"{kf.name}: 解いた姿勢が可動域の外です: {bad}")
    reports = [(kf.name, solver.report(kf.q, support)) for kf in kfs if kf.name != "stand"]
    return PoseSequence(support=support, keyframes=tuple(kfs)), reports
