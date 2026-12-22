"""k1_juggle_pose タスクを MuJoCo で画面なしに最後まで流し，倒れないか・トルクが足りるかを確かめる（PC で実行）.

    python sim_check.py --booster-deploy ~/booster_deploy
    python sim_check.py --booster-deploy ~/booster_deploy --no-balance --trunk-com-error 0.01
    python sim_check.py --booster-deploy ~/booster_deploy --push 15 --video sim.mp4
    python sim_check.py --booster-deploy ~/booster_deploy --yaw 180 --trunk-mass-error 1.5
    python sim_check.py --booster-deploy ~/booster_deploy --delay-ms 40 --kp-scale 0.9 --friction-scale 0.7
    python sim_check.py --booster-deploy ~/booster_deploy --keyframes k.yaml --contact-kind instep
    python sim_check.py --booster-deploy ~/booster_deploy --stage shift
    python sim_check.py --booster-deploy ~/booster_deploy --keyframes keyframes/juggle_right_support_in30.yaml --balance-roll-cap 0.07
    python sim_check.py --booster-deploy ~/booster_deploy --stage low --wait-seconds 15 --push 15

実機と同じ Policy のコードを，booster_deploy の MujocoController で動かす．
--trunk-com-error，--trunk-mass-error，--push はモデルの誤差と外乱の代わりで，足首補正の効き目を比べるのに使う．
--yaw は向きを変えても補正が正しい軸に効くかを見るのに使う．
--delay-ms，--kp-scale，--kd-scale，--friction-scale は実機とシミュレーションの差（遅延，PD の効き，床の摩擦）の代わり．
--wait-seconds は，保持の姿勢で待つタスク（実機の k1_juggle_pose_in30_aim4_wait）を，キーを押す時刻を決めて流す．
--push は保持に入って 1.0 s 後に押すので，--wait-seconds と合わせると，待っている間の外乱になる．
トルクは booster_deploy の MujocoController が実機の上限（K1_CFG.effort_limit）で切っている．
いくつもの条件をまとめて流すときは robust_check.py を使う．
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # typing.Self は Python 3.11 から．実行時には読まない（Ubuntu 22.04 の 3.10 でも動かす）
    from typing import Self

    from sim_probes import ProbeResult

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "deploy_task"))

FALL_HEIGHT = 0.40  # 胴体の高さ [m] がこれを下回ったら転倒とみなす
FALL_TILT_DEG = 30.0
PUSH_DELAY = 1.0  # 保持に入ってから押すまで [s]
PUSH_DURATION = 0.1  # [s]
# 最大トルク比を数え始める時刻 [s]．MuJoCo では足裏を床から約 1 cm 上に置いて始めるので，
# 着地の衝撃（t≈0.045 s に足首 pitch で上限の 77 %）を除く．実機は床に立った状態から始まる
TORQUE_SETTLE_TIME = 0.5
VIDEO_EVERY = 4  # 何周期ごとに 1 コマ撮るか（policy_dt 0.01 s なら 25 fps）


@dataclass
class Stats:
    # 関節ごとのトルク / 上限 の最大．1 kHz の全物理ステップで集計する．
    # TORQUE_SETTLE_TIME より後から，転倒を検出した周期までを含む
    peak_ratio: np.ndarray
    max_tilt: float = 0.0
    hold_tilt: float = 0.0
    fell_at: tuple[float, str] | None = None
    # シミュレーションの状態が無効になった時刻・区間・理由（NaN や無限大，MuJoCo が発散を検出して状態を戻した）．
    # NaN はどの大小比較も偽になり，転倒や安全停止の判定をすり抜けるので，別に確かめる．これ以降は何も数えない
    invalid_at: tuple[float, str, str] | None = None
    # 実機の安全停止（JugglePosePolicyCfg.max_tilt_deg）の上限を初めて超えた時刻と区間
    safety_stop_at: tuple[float, str] | None = None
    # hold の区間で遊脚が床に触れていた周期の数（片脚支持が成り立っていたかの指標）
    hold_swing_contact_steps: int = 0
    # 転倒を検出した周期の胴体の傾き (roll, pitch) [deg]．roll は右，pitch は前へ倒れる向きが正
    fell_tilt_deg: tuple[float, float] | None = None
    # 指令と姿勢の記録（sim_probes，DESIGN.md 11.6 節）
    probes: ProbeResult | None = None
    frames: list = field(default_factory=list)
    # 保持で待つ設定で，実際に待った時間 [s]（待つ設定でなければ None）と，キーより先に時間の上限で戻ったかどうか
    waited_s: float | None = None
    wait_cut_short: bool = False

    @property
    def failed(self) -> bool:
        """転倒，安全停止，無効（状態か保持中の計測値）のどれかがあった．単独実行の終了コードに使う."""
        invalid_hold = self.probes is not None and self.probes.hold_invalid_steps > 0
        return bool(self.fell_at or self.safety_stop_at or self.invalid_at or invalid_hold)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from k1pose.balance_target import roll_cap_value

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--booster-deploy", required=True, help="booster_deploy をクローンしたフォルダ")
    p.add_argument("--keyframes", default=None, help="既定はタスクの設定（右脚支持）")
    p.add_argument("--stage", choices=("shift", "low", "full"), default="full",
                   help="どこまでの動作を行うか（k1pose.stages）．実機の k1_juggle_pose_shift / _low / k1_juggle_pose に当たる")
    p.add_argument("--no-balance", action="store_true", help="足首補正を切る")
    p.add_argument("--balance-after-landing", action="store_true",
                   help="着地のあと（touchdown，settle）も足首補正を残す．実機の k1_juggle_pose_keepbal / _low_keepbal に当たる")
    p.add_argument("--balance-roll-cap", type=roll_cap_value, default=0.0,
                   help="足首補正が狙う胴体の傾きの上限 [rad]．0 で無効．0.07 が実機の k1_juggle_pose_in30_aim4 / _low_in30_aim4 に当たる"
                        "（キーフレームは --keyframes で in30 を渡す）")
    p.add_argument("--trunk-com-error", type=float, default=0.0,
                   help="胴体の重心を左右（+で左）にずらす量 [m]．モデル誤差の代わり")
    p.add_argument("--trunk-mass-error", type=float, default=0.0,
                   help="胴体の質量を増やす量 [kg]．モデル誤差の代わり")
    p.add_argument("--yaw", type=float, default=0.0, help="初期 yaw 角 [deg]")
    p.add_argument("--ankle-roll-stop", type=float, default=None,
                   help="両足首 roll の可動域を ±この値 [rad] に狭める．実機で止まった角度（0.317）を再現する")
    p.add_argument("--push", type=float, default=0.0, help="保持中に胴体を横（+でロボットの左）へ押す力 [N]")
    p.add_argument("--delay-ms", type=float, default=0.0,
                   help="関節指令が届くまでの遅れ [ms]．policy_dt（10 ms）単位に丸める")
    p.add_argument("--kp-scale", type=float, default=1.0, help="全関節の PD の P ゲインにかける倍率")
    p.add_argument("--kd-scale", type=float, default=1.0, help="全関節の PD の D ゲインにかける倍率")
    p.add_argument("--friction-scale", type=float, default=1.0, help="全ジオメトリの滑り摩擦係数にかける倍率")
    p.add_argument("--wait-seconds", type=wait_seconds_value, default=None,
                   help="保持の姿勢に着いたら待ち，この秒数のあとに戻るキーを押す．実機の k1_juggle_pose_in30_aim4_wait / "
                        "_low_in30_aim4_wait に当たる．タスクの時間の上限（既定 10 s．K1LAB_WAIT_TIMEOUT_S で変わる）以上を"
                        "渡すと，上限で戻る．付けなければ待たない")
    p.add_argument("--contact-kind", choices=("instep", "thigh"), default=None,
                   help="当てる部位．指定すると，保持中の当てる面の高さ・前後・傾きを記録する")
    p.add_argument("--video", default=None, help="mp4 に書き出す（要 imageio[ffmpeg]，MUJOCO_GL=egl など）")
    return p.parse_args(argv)


def wait_seconds_value(value: str) -> float:
    """--wait-seconds の値 [s]．0 以上の有限の値でなければ ValueError（argparse の type に使う）."""
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError(f"待つ時間は 0 以上の有限の値: {value}")
    return seconds


def build_controller(args: argparse.Namespace):
    sys.path.insert(0, str(Path(args.booster_deploy).expanduser().resolve()))
    from booster_deploy.controllers.mujoco_controller import MujocoController
    from juggle_pose import hold_wait
    from juggle_pose.task import K1JugglePoseCfg

    cfg = K1JugglePoseCfg()
    cfg.policy.balance = not args.no_balance
    cfg.policy.stage = args.stage
    cfg.policy.balance_after_landing = args.balance_after_landing
    cfg.policy.balance_roll_cap = args.balance_roll_cap
    if args.wait_seconds is not None:
        cfg.policy.wait_at_hold = True
        cfg.policy.wait_timeout_s = hold_wait.default_timeout()  # 実機のタスクと同じ．K1LAB_WAIT_TIMEOUT_S で変えられる
    # 転倒と安全停止はこのスクリプトが判定して記録するので，タスク側の安全停止は切る
    # （実機の上限は safety_tilt_deg() で読む）
    cfg.policy.max_tilt_deg = 0.0
    if args.yaw:
        half = math.radians(args.yaw) / 2.0
        cfg.mujoco.init_quat = [math.cos(half), 0.0, 0.0, math.sin(half)]
    if args.keyframes:
        cfg.policy.keyframes_path = str(Path(args.keyframes).resolve())
    ctrl = MujocoController(cfg)
    # MujocoController.ctrl_step は毎周期 robot.joint_stiffness / joint_damping を読むので，ここで変えれば効く
    ctrl.robot.joint_stiffness = ctrl.robot.joint_stiffness * args.kp_scale
    ctrl.robot.joint_damping = ctrl.robot.joint_damping * args.kd_scale
    ctrl.mj_model.geom_friction[:, 0] *= args.friction_scale
    apply_trunk_error(ctrl.mj_model, args.trunk_com_error, args.trunk_mass_error)
    if args.ankle_roll_stop is not None:
        for side in ("left", "right"):
            j = ctrl.mj_model.joint(f"{side}_ankle_roll_joint").id
            ctrl.mj_model.jnt_limited[j] = 1
            ctrl.mj_model.jnt_range[j] = (-args.ankle_roll_stop, args.ankle_roll_stop)
    return ctrl


def apply_trunk_error(model, com_error: float, mass_error: float) -> None:
    """胴体の重心を左右（+で左）に com_error [m] ずらし，質量を mass_error [kg] 増やす.

    body_mass と body_ipos から計算される定数（部分木の質量など）は mj_setConst で更新する必要がある
    （MuJoCo のドキュメント Simulation > mjModel changes）．mj_setConst は渡した MjData を作業領域に使うので，
    シミュレーション中の MjData（初期姿勢）を変えないよう作業用の MjData を渡す．
    """
    import mujoco

    if not com_error and not mass_error:
        return
    trunk = model.body("trunk").id
    model.body_ipos[trunk][1] += com_error
    model.body_mass[trunk] += mass_error
    mujoco.mj_setConst(model, mujoco.MjData(model))


class Pusher:
    """保持に入って PUSH_DELAY 秒後から PUSH_DURATION 秒だけ，胴体をロボットの横方向に押す."""

    def __init__(self, force: float, yaw_deg: float = 0.0) -> None:
        self.force = force
        self.yaw = math.radians(yaw_deg)
        self.start: float | None = None

    def apply(self, data, trunk: int, t: float, segment: str | None) -> None:
        data.xfrc_applied[trunk, :] = 0.0
        if not self.force:
            return
        if segment == "hold" and self.start is None:
            self.start = t + PUSH_DELAY
        if self.start is not None and self.start <= t < self.start + PUSH_DURATION:
            data.xfrc_applied[trunk, 0] = -self.force * math.sin(self.yaw)
            data.xfrc_applied[trunk, 1] = self.force * math.cos(self.yaw)


class ActuationDelay:
    """関節指令を steps 周期遅らせて返す．最初の steps 周期は最初の指令を返す（実機で CUSTOM に入った直後の保持に相当）."""

    def __init__(self, steps: int) -> None:
        if steps < 0:
            raise ValueError("steps は 0 以上")
        self.steps = steps
        self._queue: deque = deque()

    @classmethod
    def from_ms(cls, delay_ms: float, dt: float) -> ActuationDelay:
        return cls(round(delay_ms * 1e-3 / dt))

    def __call__(self, target):
        if not self._queue:
            self._queue.extend([target] * self.steps)
        self._queue.append(target)
        return self._queue.popleft()


class ReturnPresser:
    """保持の姿勢で待っているタスクに，待ち始めてから seconds 秒後に戻る合図を出す（実機の 'r' キーの代わり）.

    seconds が None なら何もしない．タスクは合図を次の周期に読むので，待つ時間は seconds になる（周期の倍数に切り上げ）．
    """

    def __init__(self, seconds: float | None) -> None:
        self.seconds = seconds
        self.pressed = False

    def update(self, policy, dt: float) -> None:
        """policy_step のあとに毎周期呼ぶ."""
        if self.seconds is None or self.pressed or not policy.waiting:
            return
        if policy.waited_s + dt >= self.seconds - 1e-9:
            policy.request_return()
            self.pressed = True


def run_duration(policy, wait_seconds: float | None) -> float:
    """タスクが最後の区間を終えるまでの時間 [s]．保持で待つ設定なら，hold の時間を，待つ時間に置き換える.

    待つ時間は，押す時刻（wait_seconds）とタスクの時間の上限の短いほう．
    """
    total = policy.timeline.total_duration
    span = getattr(policy, "wait_span", None)
    if span is None:
        return total
    timeout = float(policy.cfg.wait_timeout_s)
    waits = [w for w in (wait_seconds, timeout if timeout > 0.0 else None) if w is not None]
    if not waits:
        raise ValueError("保持で待つ設定だが，キーを押す時刻も時間の上限もない（終わらない）．--wait-seconds を付ける")
    return total - (span.end - span.start) + min(waits)


def wait_cut_short(waited_s: float, wait_seconds: float | None, dt: float) -> bool:
    """キーを押す時刻（wait_seconds）より前に，タスクの時間の上限で戻っていたら True.

    --wait-seconds に上限より長い時間を渡すと，結果は「上限まで待った」ものになる．指定した時間の結果と取り違えないために使う．
    """
    return wait_seconds is not None and waited_s < wait_seconds - dt / 2.0


def record_wait(stats: Stats, policy, wait_seconds: float | None, dt: float) -> None:
    """保持で待つ設定なら，実際に待った時間と，キーより先に時間の上限で戻ったかを stats に書く.

    倒れた回と，シミュレーションが無効になった回は，待つ途中で終わっているので「上限で戻った」とは数えない．
    """
    if getattr(policy, "wait_span", None) is None:
        return
    stats.waited_s = float(policy.waited_s)
    finished = stats.fell_at is None and stats.invalid_at is None
    stats.wait_cut_short = finished and wait_cut_short(stats.waited_s, wait_seconds, dt)


def cut_short_note(waited_s: float, wait_seconds: float) -> str:
    return (f"注意: キーを押す時刻（{wait_seconds:g} s）より前に，タスクの時間の上限で戻った（待った時間 {waited_s:.2f} s）．"
            "指定した時間まで待たせるには，K1LAB_WAIT_TIMEOUT_S=0（上限なし）か，それより長い上限を付けて流す")


def timeline_time(policy, t: float) -> float:
    """タスクが直前の周期に Timeline から目標を引いた時刻．保持で待つ設定でなければ，経過時間 t のまま."""
    return t if getattr(policy, "wait_span", None) is None else policy.timeline_time


def make_recorder(model):
    import mujoco

    renderer = mujoco.Renderer(model, height=480, width=480)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 140.0, -5.0, 1.6

    def record(data) -> np.ndarray:
        cam.lookat[:] = data.qpos[:3] - np.array([0.0, 0.0, 0.15])
        renderer.update_scene(data, cam)
        return renderer.render()

    return record


def ankle_roll_limit() -> float:
    """タスクが補正後の支持脚の足首 roll の指令を切る上限 [rad]（JugglePosePolicyCfg の既定値）.

    build_controller のあとか，booster_deploy を sys.path に入れたあとで呼ぶ．
    """
    from juggle_pose.task import JugglePosePolicyCfg

    return float(JugglePosePolicyCfg().ankle_roll_limit)


def safety_tilt_deg() -> float:
    """実機のタスクが安全停止する胴体の傾き [deg]（JugglePosePolicyCfg の既定値）．build_controller のあとで呼ぶ."""
    from juggle_pose.task import JugglePosePolicyCfg

    return float(JugglePosePolicyCfg().max_tilt_deg)


def swing_leg_bodies(model, support: str) -> set[int]:
    """遊脚（支持脚の反対）の股関節より先の body の番号."""
    swing = "left" if support == "right" else "right"
    names = [model.body(i).name for i in range(model.nbody)]
    return {i for i, n in enumerate(names) if n.startswith(f"{swing}_") and ("hip" in n or "knee" in n or "ankle" in n)}


def touches_floor(model, data, bodies: set[int]) -> bool:
    """bodies のどれかがワールド（床）と接触しているか."""
    for c in data.contact[: data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if (b1 == 0 and b2 in bodies) or (b2 == 0 and b1 in bodies):
            return True
    return False


def state_problem(data, seen_warnings: int = 0) -> str | None:
    """シミュレーションの状態が無効なら，その理由を返す（有効なら None）.

    seen_warnings は実行を始めたときの bad_state_warnings() の値．
    """
    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        return "状態に NaN か無限大"
    if bad_state_warnings(data) > seen_warnings:
        return "MuJoCo が発散を検出して状態を戻した"
    return None


def bad_state_warnings(data) -> int:
    """MuJoCo が位置・速度・加速度の発散を検出した回数（検出すると状態を初期値に戻して続ける）."""
    import mujoco

    kinds = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
    return sum(int(data.warning[k].number) for k in kinds)


class TorquePeak:
    """全物理ステップのトルク / 上限 の最大を集計する.

    booster_deploy の MujocoController.ctrl_step は 1 回の呼び出しで物理ステップを decimation 回進めるので，
    呼び出しのあとに qfrc_actuator を読むだけでは最後のステップしか見えない．
    mjcb_control は各物理ステップの初めに呼ばれ，そのとき qfrc_actuator には 1 つ前のステップの値が残っている．
    これと ctrl_step のあとの値を合わせて，全ステップを見る．

    mjcb_control は MuJoCo 全体で 1 つで，同じモデルの別の MjData で mj_forward を呼んでも呼ばれる
    （hold_probe の作業用 MjData など）．数えるのは data（シミュレーション本体の MjData）だけにする．
    """

    def __init__(self, model, data, effort: np.ndarray) -> None:
        self.model = model
        self.data = data
        self.effort = effort
        self.peak = np.zeros(len(effort))
        self.active = True

    def sample(self, data) -> None:
        if self.active and data.time >= TORQUE_SETTLE_TIME:
            self.peak = np.maximum(self.peak, np.abs(data.qfrc_actuator[6:]) / self.effort)

    def _callback(self, model, data) -> None:
        same_model = model is self.model or model._address == self.model._address
        same_data = data is self.data or data._address == self.data._address
        if same_model and same_data:
            self.sample(data)

    def __enter__(self) -> Self:
        import mujoco

        mujoco.set_mjcb_control(self._callback)
        return self

    def __exit__(self, *exc) -> None:
        import mujoco

        mujoco.set_mjcb_control(None)


def run(ctrl, pusher: Pusher, record=None, delay: ActuationDelay | None = None,
        safety_tilt: float | None = None, contact_kind: str | None = None, on_step=None,
        wait_seconds: float | None = None) -> Stats:
    """タスクを最後まで流して，転倒・安全停止・無効と，指令・姿勢の記録を返す.

    on_step(t, segment, applied) を渡すと，倒れる前の毎周期，シミュレーションを進めたあとに呼ぶ
    （applied は関節に実際に送った指令）．記録を足すためのもので，状態を書き換えてはいけない．
    wait_seconds は，保持で待つ設定（build_controller が --wait-seconds から決める）のときに，戻るキーを押す時刻
    （待ち始めてからの秒数）．
    """
    from k1pose.balance import tilt_from_quat
    from sim_probes import CommandProbe, PoseProbe, ProbeResult

    m, d = ctrl.mj_model, ctrl.mj_data
    trunk = m.body("trunk").id
    effort = ctrl.robot.effort_limit.numpy()
    stats = Stats(peak_ratio=np.zeros(len(effort)), probes=ProbeResult())
    dt = ctrl.cfg.policy_dt
    support = ctrl.policy.sequence.support
    swing = swing_leg_bodies(m, support)
    commands = CommandProbe(ctrl.policy, stats.probes)
    pose = PoseProbe(d, support, stats.probes, contact_kind)

    delay = delay or ActuationDelay(0)
    presser = ReturnPresser(wait_seconds)
    seen_warnings = bad_state_warnings(d)
    ctrl.update_state()
    ctrl.start()
    steps = int((run_duration(ctrl.policy, wait_seconds) + 1.0) / dt)
    with TorquePeak(m, d, effort) as torque:
        for k in range(steps):
            t = (k + 1) * dt
            ctrl.update_state()
            target = ctrl.policy_step()
            segment = ctrl.policy.segment
            presser.update(ctrl.policy, dt)
            # 倒れたあとは数えない（転倒を検出した周期までを含む）．状態が無効になったらループを抜けるので，ここでは見ない
            alive = stats.fell_at is None
            if alive:
                commands.update(timeline_time(ctrl.policy, t), target)
            pusher.apply(d, trunk, t, segment)
            applied = delay(target)  # 関節に実際に送る指令（遅れの分だけ前の指令）
            ctrl.ctrl_step(applied)
            problem = state_problem(d, seen_warnings) if alive else None
            if problem is not None:
                stats.invalid_at = (t, segment, problem)
                torque.active = False
            if stats.invalid_at is not None:
                break  # 無効な状態でコントローラを呼び続けると例外で探索全体が止まる．転倒も安全停止も判定しない
            torque.sample(d)

            roll, pitch = tilt_from_quat(d.qpos[3:7])
            tilt = math.degrees(math.hypot(roll, pitch))
            if alive:
                stats.max_tilt = max(stats.max_tilt, tilt)
                pose.update(segment, applied)
                if on_step is not None:
                    on_step(t, segment, applied)
            if segment == "hold":
                stats.hold_tilt = max(stats.hold_tilt, tilt)
                if alive and touches_floor(m, d, swing):  # 倒れたあとに床に触れた分は数えない
                    stats.hold_swing_contact_steps += 1
            if stats.safety_stop_at is None and safety_tilt is not None and tilt > safety_tilt:
                stats.safety_stop_at = (t, segment)
            if stats.fell_at is None and (d.qpos[2] < FALL_HEIGHT or tilt > FALL_TILT_DEG):
                stats.fell_at = (t, segment)
                stats.fell_tilt_deg = (math.degrees(roll), math.degrees(pitch))
                torque.active = False  # 倒れたあとのトルクは床にぶつかった反動なので数えない
            if record is not None and k % VIDEO_EVERY == 0:
                stats.frames.append(record(d))
    stats.peak_ratio = torque.peak
    pose.finish()
    record_wait(stats, ctrl.policy, wait_seconds, dt)
    return stats


def _percent(rate: float | None) -> str:
    return "—" if rate is None else f"{rate * 100:.0f} %"


def report_probes(stats: Stats) -> None:
    p = stats.probes
    if p is None:
        return
    print(f"足首 roll の指令が上限 {ankle_roll_limit():.2f} rad で切られた割合: "
          f"保持中 {_percent(p.roll_clip_rate(('hold',)))}，片脚支持の全体 {_percent(p.roll_clip_rate())}")
    print(f"補正量が上限で切られた割合: 保持中 {_percent(p.saturation_rate(('hold',)))}，"
          f"片脚支持の全体 {_percent(p.saturation_rate())}")
    print(f"支持脚の足首 roll の実際の角度の最大（全区間）: {p.support_ankle_roll_max:.3f} rad")
    if p.hold_contact is not None:
        c, lo, hi = p.hold_contact, p.hold_contact_low, p.hold_contact_high
        print(f"保持中の当てる面: 高さ 平均 {c.height * 100:.1f} cm（{lo.height * 100:.1f}〜{hi.height * 100:.1f}），"
              f"前後 平均 {c.forward * 100:+.1f} cm（{lo.forward * 100:+.1f}〜{hi.forward * 100:+.1f}），"
              f"傾きの最大 {math.degrees(c.tilt):.1f} deg")
    if p.unshift_foot_gap is not None:
        print(f"unshift を始めるときの両足の左右の間隔: {p.unshift_foot_gap * 100:.1f} cm")
    if p.hold_invalid_steps:
        print(f"保持中の記録に無効な値（NaN か無限大）があった周期: {p.hold_invalid_steps}．保持中の記録は使えない")
    if p.hold_tracking_error:
        print("保持中の支持脚の追従誤差（関節に送った指令 − 実際の角度 の平均）[rad]: "
              + "，".join(f"{name.split('_', 1)[1].removesuffix('_joint')} {e:+.3f}"
                         for name, e in p.hold_tracking_error.items()))


def report(args: argparse.Namespace, ctrl, stats: Stats) -> None:
    names = ctrl.robot.cfg.joint_names
    effort = ctrl.robot.effort_limit.numpy()
    cap = f"{args.balance_roll_cap:.3f} rad" if args.balance_roll_cap > 0.0 else "なし"
    if args.wait_seconds is not None:
        print(f"保持で待つ: キーを押すのは待ち始めて {args.wait_seconds:.1f} s 後，待った時間 {ctrl.policy.waited_s:.2f} s")
        if stats.wait_cut_short:
            print(cut_short_note(stats.waited_s, args.wait_seconds))
    print(f"段階: {args.stage}，足首補正: {'なし' if args.no_balance else 'あり'}，補正が狙う傾きの上限: {cap}，"
          f"初期 yaw {args.yaw:.0f} deg，"
          f"胴体重心のずれ {args.trunk_com_error*1e3:.0f} mm，胴体質量の誤差 {args.trunk_mass_error:+.1f} kg，"
          f"押す力 {args.push:.0f} N，足首 roll の可動域 {'MJCF のまま' if args.ankle_roll_stop is None else f'±{args.ankle_roll_stop:.3f} rad'}")
    print(f"遅れ {args.delay_ms:.0f} ms，P ゲイン ×{args.kp_scale:.2f}，D ゲイン ×{args.kd_scale:.2f}，"
          f"摩擦 ×{args.friction_scale:.2f}")
    if stats.invalid_at:
        print("結果: 無効 t={:.2f}s ({})，{}．以下の値は無効になる前までのもの".format(*stats.invalid_at))
    elif stats.fell_at:
        print("結果: 転倒 t={:.2f}s ({})".format(*stats.fell_at)
              + "，そのときの傾き roll {:+.0f} deg，pitch {:+.0f} deg".format(*stats.fell_tilt_deg))
    elif stats.probes is not None and stats.probes.hold_invalid_steps:
        print("結果: 最後まで倒れなかったが，保持中の記録に無効な値がある（不合格）")
    else:
        print("結果: 最後まで倒れず")
    if stats.safety_stop_at:
        print("実機なら安全停止: t={:.2f}s ({})".format(*stats.safety_stop_at))
    print(f"胴体の最大傾き {stats.max_tilt:.1f} deg（保持中 {stats.hold_tilt:.1f} deg）")
    print(f"保持中に遊脚が床に触れた周期: {stats.hold_swing_contact_steps}")
    report_probes(stats)
    print(f"トルク上限に対する最大比（1 kHz の全物理ステップ，{TORQUE_SETTLE_TIME} s から転倒を検出した周期まで．上位 5 関節）:")
    for i in np.argsort(-stats.peak_ratio)[:5]:
        print(f"  {names[i]:30s} {stats.peak_ratio[i]*100:5.0f} %  (上限 {effort[i]:.0f} Nm)")


def main() -> None:
    args = parse_args()
    ctrl = build_controller(args)
    record = make_recorder(ctrl.mj_model) if args.video else None
    delay = ActuationDelay.from_ms(args.delay_ms, ctrl.cfg.policy_dt)
    stats = run(ctrl, Pusher(args.push, args.yaw), record, delay, safety_tilt_deg(), args.contact_kind,
                wait_seconds=args.wait_seconds)
    report(args, ctrl, stats)
    if args.video:
        import imageio.v2 as imageio
        imageio.mimsave(args.video, stats.frames, fps=round(1.0 / (ctrl.cfg.policy_dt * VIDEO_EVERY)))
        print(f"動画: {args.video}")
    sys.exit(1 if stats.failed else 0)


if __name__ == "__main__":
    main()
