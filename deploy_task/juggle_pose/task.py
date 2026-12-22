"""booster_deploy のタスク: キーフレームを順に再生して，片脚で立ち遊脚を上げた姿勢を作る.

ニューラルネットは使わない．Policy.inference() は毎周期，
1) キーフレームの補間で目標角を出し，
2) 片脚支持の区間だけ，IMU の傾きで支持脚の足首を補正して返す．
MuJoCo（--mujoco）でも実機でも同じコードが動く．

wait_at_hold を付けたタスクは，保持の姿勢（hold）に着いたら止まり，戻る合図（'r' キー）か時間の上限まで待つ．
待つ間も 1)，2) は同じに動く（止めるのは Timeline に渡す時刻だけ．k1pose/waiting.py，hold_wait.py，DESIGN.md 16 章）．
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import ControllerCfg, PolicyCfg, RobotCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass

# tasks/ へのシンボリックリンク経由でも k1-lab 側の k1pose を見つける
_JUGGLE_POSE_DIR = Path(__file__).resolve().parents[2]
if str(_JUGGLE_POSE_DIR) not in sys.path:
    sys.path.insert(0, str(_JUGGLE_POSE_DIR))

from k1pose import balance, balance_target, joints, keyframes_io, landing, stages, waiting  # noqa: E402
from k1pose.joints import PREPARE_POSE  # noqa: E402
from k1pose.keyframes_io import PoseSequence  # noqa: E402
from k1pose.trajectory import Timeline  # noqa: E402

from . import exit_mode, hold_wait  # noqa: E402


def keyframes_file(cfg: JugglePosePolicyCfg) -> Path:
    path = Path(cfg.keyframes_path)
    return path if path.is_absolute() else _JUGGLE_POSE_DIR / path


def load_sequence(cfg: JugglePosePolicyCfg) -> PoseSequence:
    """設定どおりのキーフレーム列（着地のあとの補正，補正が狙う傾きの上限，段階を反映したもの）.

    実機の設定の確認にも使う（REAL_TRIALS.md）．
    """
    sequence = keyframes_io.load(keyframes_file(cfg))
    if cfg.balance_after_landing:
        sequence = landing.keep_balance(sequence)
    sequence = balance_target.apply_roll_cap(sequence, cfg.balance_roll_cap)  # 0 以下なら変えない．NaN などは止める
    return stages.select(sequence, cfg.stage)


def _return_text(cfg: JugglePosePolicyCfg) -> str:
    """表示用．保持の姿勢からの戻り方（合図のキーと，時間の上限）."""
    limit = f"押さなくても {cfg.wait_timeout_s:g} 秒で戻る" if cfg.wait_timeout_s > 0.0 else "時間の上限なし"
    return f"'{hold_wait.RETURN_KEY}' キーで戻る．{limit}"


def _wait_text(cfg: JugglePosePolicyCfg) -> str:
    """起動時の表示用．保持の姿勢で待つかどうか．待つなら戻り方も."""
    return f"あり（{_return_text(cfg)}）" if cfg.wait_at_hold else "なし"


def _roll_cap_text(cfg: JugglePosePolicyCfg) -> str:
    """起動時の表示用．上限をかけていなければ「なし」（キーフレームの trunk_roll のまま）."""
    cap = balance_target.roll_cap_value(cfg.balance_roll_cap)
    return f"{math.degrees(cap):.1f} deg" if cap > 0.0 else "なし"


class JugglePosePolicy(Policy):
    def __init__(self, cfg: JugglePosePolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.robot = controller.robot
        if tuple(self.robot.cfg.joint_names) != joints.JOINT_NAMES:
            raise ValueError("RobotCfg.joint_names が k1pose.joints.JOINT_NAMES と違います")
        path = keyframes_file(cfg)
        self.sequence = load_sequence(cfg)
        self.gains = balance.AnkleGains(
            kp_roll=cfg.kp_roll, kd_roll=cfg.kd_roll,
            kp_pitch=cfg.kp_pitch, kd_pitch=cfg.kd_pitch,
            max_correction=cfg.max_correction,
        )
        self._dt = controller.cfg.policy_dt
        self._segment: str | None = None
        self.wait_span = self._prepare_wait(controller)
        self._clock: waiting.WaitClock | None = None
        print(f"[juggle_pose] {path.name}: 段階 {cfg.stage}，支持脚 {self.sequence.support}，"
              f"{len(self.sequence.keyframes)} キーフレーム，足首補正 {'あり' if cfg.balance else 'なし'}，"
              f"着地のあとの補正 {'あり' if cfg.balance and cfg.balance_after_landing else 'なし'}，"
              f"補正が狙う傾きの上限 {_roll_cap_text(cfg)}，保持で待つ {_wait_text(cfg)}")

    def _prepare_wait(self, controller: BaseController) -> waiting.WaitSpan | None:
        """保持の姿勢で待つ設定なら，待つ区間を返す．待てない列，戻れない設定は，起動時に例外で止める."""
        if not self.cfg.wait_at_hold:
            return None
        span = waiting.find_span(self.sequence)
        timeout = waiting.timeout_value(self.cfg.wait_timeout_s)
        can_signal = hold_wait.hook_viewer_key(controller) or hold_wait.keyboard_available()
        if timeout <= 0.0 and not can_signal:  # 0 は上限なし（timeout_value が負の値を止めている）
            raise ValueError("保持で待つ設定だが，戻る合図を受け取る口がなく，時間の上限もない（戻れない）．wait_timeout_s を正にする")
        if not can_signal:
            print(f"[juggle_pose] 注意: 戻るキーを受け取れません（端末から起動していない，など）．時間の上限 {timeout:g} 秒だけで戻ります")
        return span

    @property
    def segment(self) -> str | None:
        return self._segment

    @property
    def waiting(self) -> bool:
        """保持の姿勢で，戻る合図を待っている."""
        return self._clock is not None and self._clock.waiting

    @property
    def waited_s(self) -> float:
        """保持の姿勢で待った時間 [s]．待つ設定でなければ 0."""
        return 0.0 if self._clock is None else self._clock.waited

    @property
    def timeline_time(self) -> float:
        """直前の周期に Timeline から目標を引いた時刻 [s]．待つ設定でなければ，経過時間と同じ."""
        return self._t if self._clock is None else self._clock.t

    def request_return(self) -> None:
        """戻る合図を出す．実機の 'r' キーと同じ合図で，画面なしの検証（sim_check.py）がキーの代わりに呼ぶ."""
        hold_wait.request()

    def reset(self) -> None:
        start = self.robot.data.joint_pos.detach().cpu().tolist()
        self.timeline = Timeline(start, self.sequence.keyframes)
        self._t = 0.0
        self._segment = None
        self._clock = None
        if self.wait_span is not None:
            self._clock = waiting.WaitClock(self.wait_span, self.cfg.wait_timeout_s)
        self._tilt0 = (0.0, 0.0)
        if self.cfg.zero_tilt_at_start:
            # 開始時（両脚で立っている）の傾きを IMU の取り付け誤差とみなして差し引く
            self._tilt0 = balance.tilt_from_quat(self.robot.data.root_quat_w.tolist())
        roll0_deg = math.degrees(self._tilt0[0])
        pitch0_deg = math.degrees(self._tilt0[1])
        total = f"全体 {self.timeline.total_duration:.1f} 秒"
        if self.wait_span is not None:
            moving = self.timeline.total_duration - (self.wait_span.end - self.wait_span.start)
            total = f"動いている時間 {moving:.1f} 秒＋保持で待つ時間"
        print(
            f"[juggle_pose] 開始．{total}"
            f"（開始時傾き roll={roll0_deg:+.1f} deg, pitch={pitch0_deg:+.1f} deg）"
        )
        if self.cfg.zero_tilt_at_start and math.hypot(roll0_deg, pitch0_deg) > 5.0:
            print("[juggle_pose] 警告: 開始時の傾きが大きいです（吊り紐の張りすぎや床の傾きを確認してください）")

    def _advance_timeline_time(self) -> tuple[float, str | None]:
        """Timeline に渡す時刻を 1 周期進める．保持で待つ設定なら，待っている間は時刻を止める.

        返すのは（時刻，表示する知らせ）．知らせは，待ち始めた周期と戻り始めた周期だけにある．
        """
        if self._clock is None:
            return self._t, None
        clock = self._clock
        before = clock.phase
        # 合図は待っている間だけ見る．それより前に押されたキーは，待ち始めるときに捨てる
        t = clock.advance(self._dt, clock.waiting and hold_wait.requested())
        if clock.phase is before:
            return t, None
        if clock.waiting:
            hold_wait.clear()
            return t, f"保持の姿勢で待ちます（{_return_text(self.cfg)}）"
        reason = (f"'{hold_wait.RETURN_KEY}' キー" if clock.released_by is waiting.Release.KEY
                  else f"時間の上限 {self.cfg.wait_timeout_s:g} 秒")
        return t, f"戻ります（{reason}．待った時間 {clock.waited:.2f} 秒）"

    def inference(self) -> torch.Tensor:
        self._t += self._dt
        timeline_time, notice = self._advance_timeline_time()
        sample = self.timeline.sample(timeline_time)
        if sample.segment != self._segment:
            self._segment = sample.segment
            print(f"[juggle_pose] t={self._t:5.2f}s → {sample.segment}")
        if notice is not None:
            print(f"[juggle_pose] t={self._t:5.2f}s {notice}")
        need_tilt = self.cfg.max_tilt_deg > 0.0 or (self.cfg.balance and sample.balance > 0.0)
        if need_tilt:
            roll, pitch = balance.tilt_from_quat(self.robot.data.root_quat_w.tolist())
            abs_tilt_deg = math.degrees(math.hypot(roll, pitch))
            if self.cfg.max_tilt_deg > 0.0 and abs_tilt_deg > self.cfg.max_tilt_deg:
                print(
                    f"[juggle_pose] 安全停止: 胴体の傾き {abs_tilt_deg:.1f} deg "
                    f"> 上限 {self.cfg.max_tilt_deg:.1f} deg"
                )
                self.controller.stop()
                return self.robot.data.joint_pos.detach().to(dtype=torch.float32, device=self.cfg.device)
        q = list(sample.q)
        if self.cfg.balance and sample.balance > 0.0:
            # 狙った傾き（片脚支持では支持脚側へ傾ける）からのずれを直す
            tilt = (roll - self._tilt0[0] - sample.trunk_roll, pitch - self._tilt0[1])
            corr = balance.ankle_correction(tilt, self.robot.data.root_ang_vel_b.tolist(), self.gains)
            q = balance.apply_ankle_correction(
                q, self.sequence.support, corr, sample.balance, roll_limit=self.cfg.ankle_roll_limit)
        return torch.tensor(q, dtype=torch.float32, device=self.cfg.device)


@configclass
class JugglePosePolicyCfg(PolicyCfg):
    constructor = JugglePosePolicy
    checkpoint_path: str = ""  # ネットワークは使わない
    # experiments/juggle_pose からの相対パスか絶対パス
    keyframes_path: str = "keyframes/juggle_right_support.yaml"
    # どこまでの動作を行うか（k1pose.stages）．shift: 重心を移して戻すだけ．low: 足を少し浮かせて戻す．full: 全部
    stage: str = "full"
    balance: bool = True
    # 着地のあと（touchdown，settle）も足首補正を残す（k1pose.landing，DESIGN.md 12.6 節）．balance が False なら効かない
    balance_after_landing: bool = False
    # 足首補正が狙う胴体の傾き（キーフレームの trunk_roll）の上限 [rad]．0 以下で無効．NaN や無限大は起動時に止める
    # （k1pose.balance_target，DESIGN.md 15 章）
    balance_roll_cap: float = 0.0
    zero_tilt_at_start: bool = True
    # 0 以下で無効．絶対傾きがこの上限を超えたら controller.stop() で安全停止する
    max_tilt_deg: float = 25.0
    kp_roll: float = 1.0
    kd_roll: float = 0.05
    kp_pitch: float = 1.0
    kd_pitch: float = 0.05
    max_correction: float = 0.08
    # 補正後の支持脚の足首 roll の上限 [rad]．実機の右足首 roll は −0.317 rad で止まった（2026-12-16）
    ankle_roll_limit: float = 0.31
    # 保持の姿勢（hold）に着いたら止まり，戻る合図（'r' キー）まで待つ．キーフレームの hold の時間は使わない
    # （k1pose.waiting，hold_wait.py，DESIGN.md 16 章）．段階 shift には hold がないので使えない
    wait_at_hold: bool = False
    # 待つ時間の上限 [s]．過ぎたら合図がなくても戻る．0 で上限なし（合図を受け取る口があるときだけ）．wait_at_hold が False なら使わない
    wait_timeout_s: float = hold_wait.DEFAULT_TIMEOUT_S


# 脚の PD は booster_deploy が CUSTOM 移行時に使う prepare_state と同じ（実機で使われている値）
K1_JUGGLE_CFG = K1_CFG.replace(  # type: ignore
    prepare_mode="standing",
    default_joint_pos=list(PREPARE_POSE),
    joint_stiffness=list(K1_CFG.prepare_state.stiffness),
    joint_damping=list(K1_CFG.prepare_state.damping),
)


@configclass
class K1JugglePoseCfg(ControllerCfg):
    policy_dt: float = 0.01
    robot: RobotCfg = K1_JUGGLE_CFG
    policy: JugglePosePolicyCfg = JugglePosePolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        # 両脚で立った姿勢のまま MuJoCo に置く（足裏が床から 1 cm ほど上）
        self.mujoco.init_pos = [0.0, 0.0, 0.56]
        # 終了時は prepare（立位の保持）．安全停止の傾きまで傾いているときだけ damping（exit_mode.py）．
        # これまでどおりいつも damping にするなら，K1LAB_EXIT_MODE=damping か --exit-mode damping を付ける
        self.booster.exit_mode = exit_mode.default_exit_mode()


@configclass
class K1JugglePoseShiftCfg(K1JugglePoseCfg):
    """段階 shift．重心を支持脚へ移し，足を上げずに戻す．足首補正がかかる区間はない（安全停止は有効）."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.stage = "shift"


@configclass
class K1JugglePoseLowCfg(K1JugglePoseCfg):
    """段階 low．足を少しだけ浮かせて止まり，下ろして戻す．補正と安全停止は k1_juggle_pose と同じ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.stage = "low"


# 両足支持での重心の寄せ量を 15 mm から 30 mm にしたキーフレーム（支持足の中心の 30 mm 手前で止める．DESIGN.md 14 章）
IN30_KEYFRAMES = "keyframes/juggle_right_support_in30.yaml"


@configclass
class K1JugglePoseIn30Cfg(K1JugglePoseCfg):
    """k1_juggle_pose と同じ動作で，両足支持での重心の寄せ量だけを減らす．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_KEYFRAMES


@configclass
class K1JugglePoseLowIn30Cfg(K1JugglePoseLowCfg):
    """k1_juggle_pose_low と同じ動作で，両足支持での重心の寄せ量だけを減らす."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_KEYFRAMES


@configclass
class K1JugglePoseShiftIn30Cfg(K1JugglePoseShiftCfg):
    """k1_juggle_pose_shift と同じ動作で，両足支持での重心の寄せ量だけを減らす."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_KEYFRAMES


# 足首補正が狙う胴体の傾きの上限 [rad]（4.0°）．実機の片脚支持で胴体が届いていた傾きに合わせる（DESIGN.md 15 章）
AIM4_ROLL_CAP = 0.07


@configclass
class K1JugglePoseIn30Aim4Cfg(K1JugglePoseIn30Cfg):
    """k1_juggle_pose_in30 と同じ動作で，足首補正が狙う胴体の傾きだけを 0.10 rad から 0.07 rad に下げる."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.balance_roll_cap = AIM4_ROLL_CAP


@configclass
class K1JugglePoseLowIn30Aim4Cfg(K1JugglePoseLowIn30Cfg):
    """k1_juggle_pose_low_in30 と同じ動作で，足首補正が狙う胴体の傾きだけを 0.10 rad から 0.07 rad に下げる."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.balance_roll_cap = AIM4_ROLL_CAP


@configclass
class K1JugglePoseIn30Aim4WaitCfg(K1JugglePoseIn30Aim4Cfg):
    """k1_juggle_pose_in30_aim4 と同じ動作で，腿を上げた姿勢に着いたら止まり，戻る合図（'r' キー）まで待つ.

    違いは保持の時間だけ（5.0 s の代わりに，合図か時間の上限まで）．待つ間の足首補正と安全停止は，ほかの片脚支持の区間と同じ．
    """

    def __post_init__(self):
        super().__post_init__()
        self.policy.wait_at_hold = True
        self.policy.wait_timeout_s = hold_wait.default_timeout()


@configclass
class K1JugglePoseLowIn30Aim4WaitCfg(K1JugglePoseLowIn30Aim4Cfg):
    """k1_juggle_pose_low_in30_aim4 と同じ動作で，足を浮かせた姿勢で止まり，戻る合図まで待つ（実機でキーの効きを先に確かめる用）."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.wait_at_hold = True
        self.policy.wait_timeout_s = hold_wait.default_timeout()


# in30 と同じ姿勢で，頭を下に向ける角度（頭の pitch）だけを 0.5 rad から 0.72 rad にしたキーフレーム（DESIGN.md 17 章）
IN30_LOOK_KEYFRAMES = "keyframes/juggle_right_support_in30_look.yaml"


@configclass
class K1JugglePoseShiftIn30LookCfg(K1JugglePoseShiftIn30Cfg):
    """k1_juggle_pose_shift_in30 と同じ動作で，頭をいちばん下まで向ける．両足を着いたまま，頭の動きを先に確かめる用."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_LOOK_KEYFRAMES


@configclass
class K1JugglePoseLowIn30Aim4LookCfg(K1JugglePoseLowIn30Aim4Cfg):
    """k1_juggle_pose_low_in30_aim4 と同じ動作で，頭をいちばん下まで向ける．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_LOOK_KEYFRAMES


@configclass
class K1JugglePoseIn30Aim4LookCfg(K1JugglePoseIn30Aim4Cfg):
    """k1_juggle_pose_in30_aim4 と同じ動作で，頭をいちばん下まで向ける．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_LOOK_KEYFRAMES


@configclass
class K1JugglePoseLowIn30Aim4WaitLookCfg(K1JugglePoseLowIn30Aim4WaitCfg):
    """k1_juggle_pose_low_in30_aim4_wait と同じ動作で，頭をいちばん下まで向ける．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_LOOK_KEYFRAMES


@configclass
class K1JugglePoseIn30Aim4WaitLookCfg(K1JugglePoseIn30Aim4WaitCfg):
    """k1_juggle_pose_in30_aim4_wait と同じ動作で，頭をいちばん下まで向ける．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_LOOK_KEYFRAMES


# in30 と同じ動きで，上げた腿が水平になるように遊脚の hip pitch だけを −1.45 rad から −1.62 rad にしたキーフレーム
# （DESIGN.md 18 章）．足を 3 cm 浮かせるところまでは in30 と同じなので，shift と low のタスクは作らない
IN30_THIGH_HORIZONTAL_KEYFRAMES = "keyframes/juggle_right_support_in30_thigh_horizontal.yaml"


@configclass
class K1JugglePoseIn30Aim4ThighHorizontalCfg(K1JugglePoseIn30Aim4Cfg):
    """k1_juggle_pose_in30_aim4 と同じ動作で，上げた腿を水平にする．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_THIGH_HORIZONTAL_KEYFRAMES


@configclass
class K1JugglePoseIn30Aim4WaitThighHorizontalCfg(K1JugglePoseIn30Aim4WaitCfg):
    """k1_juggle_pose_in30_aim4_wait と同じ動作で，上げた腿を水平にする．違いはキーフレームのファイルだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.keyframes_path = IN30_THIGH_HORIZONTAL_KEYFRAMES


@configclass
class K1JugglePoseKeepBalCfg(K1JugglePoseCfg):
    """k1_juggle_pose と同じ動作で，着地のあとも足首補正を残す．違いは touchdown と settle の補正の重みだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.balance_after_landing = True


@configclass
class K1JugglePoseLowKeepBalCfg(K1JugglePoseLowCfg):
    """k1_juggle_pose_low と同じ動作で，着地のあとも足首補正を残す．違いは touchdown と settle の補正の重みだけ."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.balance_after_landing = True


@configclass
class K1JugglePoseNoBalanceCfg(K1JugglePoseCfg):
    """足首補正なし．吊って足が床に着かない状態で，関節の動きだけを確かめるとき用."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.balance = False
        self.policy.max_tilt_deg = 0.0
