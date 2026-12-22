from booster_deploy.utils.registry import register_task

from .task import (  # exit_mode より先に読む（task が k1-lab 側の k1pose を見つけられるようにする）
    K1JugglePoseCfg,
    K1JugglePoseIn30Aim4Cfg,
    K1JugglePoseIn30Aim4ThighHorizontalCfg,
    K1JugglePoseIn30Aim4LookCfg,
    K1JugglePoseIn30Aim4WaitCfg,
    K1JugglePoseIn30Aim4WaitThighHorizontalCfg,
    K1JugglePoseIn30Aim4WaitLookCfg,
    K1JugglePoseIn30Cfg,
    K1JugglePoseKeepBalCfg,
    K1JugglePoseLowCfg,
    K1JugglePoseLowIn30Aim4Cfg,
    K1JugglePoseLowIn30Aim4LookCfg,
    K1JugglePoseLowIn30Aim4WaitCfg,
    K1JugglePoseLowIn30Aim4WaitLookCfg,
    K1JugglePoseLowIn30Cfg,
    K1JugglePoseLowKeepBalCfg,
    K1JugglePoseNoBalanceCfg,
    K1JugglePoseShiftCfg,
    K1JugglePoseShiftIn30Cfg,
    K1JugglePoseShiftIn30LookCfg,
)
from . import exit_mode, hold_wait

# 設定を作る前に呼ぶ．実機用のコントローラを使える環境では，終了時のモードに prepare を足す（DESIGN.md 13 章）
exit_mode.install_if_available()
# 実機用のキー入力を使える環境では，'r' キーを「保持の姿勢から戻る合図」としても受け取る（DESIGN.md 16 章）
hold_wait.install_if_available()

register_task("k1_juggle_pose", K1JugglePoseCfg())
register_task("k1_juggle_pose_nobalance", K1JugglePoseNoBalanceCfg())
# 段階ごとに試すためのタスク（REAL_TRIALS.md）．k1_juggle_pose が full
register_task("k1_juggle_pose_shift", K1JugglePoseShiftCfg())
register_task("k1_juggle_pose_low", K1JugglePoseLowCfg())
# 着地のあとも足首補正を残す版（DESIGN.md 12.6 節）．k1_juggle_pose_low，k1_juggle_pose と比べるためのタスク
register_task("k1_juggle_pose_low_keepbal", K1JugglePoseLowKeepBalCfg())
register_task("k1_juggle_pose_keepbal", K1JugglePoseKeepBalCfg())
# 両足支持での重心の寄せ量を減らした版（DESIGN.md 14 章）．段階ごとに，基準のタスクと比べるためのタスク
register_task("k1_juggle_pose_shift_in30", K1JugglePoseShiftIn30Cfg())
register_task("k1_juggle_pose_low_in30", K1JugglePoseLowIn30Cfg())
register_task("k1_juggle_pose_in30", K1JugglePoseIn30Cfg())
# in30 で，足首補正が狙う胴体の傾きだけを下げた版（DESIGN.md 15 章）．_low_in30，_in30 と比べるためのタスク．
# shift の段階には補正のかかる区間がないので，k1_juggle_pose_shift_in30 をそのまま使う
register_task("k1_juggle_pose_low_in30_aim4", K1JugglePoseLowIn30Aim4Cfg())
register_task("k1_juggle_pose_in30_aim4", K1JugglePoseIn30Aim4Cfg())
# aim4 で，保持の姿勢に着いたら止まり，'r' キー（か時間の上限）まで待つ版（DESIGN.md 16 章）．
# 待つ間も足首補正は同じに働く．_low_ は足を 3 cm 浮かせた姿勢で待つ（実機で先にキーの効きを確かめる）
register_task("k1_juggle_pose_low_in30_aim4_wait", K1JugglePoseLowIn30Aim4WaitCfg())
register_task("k1_juggle_pose_in30_aim4_wait", K1JugglePoseIn30Aim4WaitCfg())
# aim4 と，その待つ版で，頭をいちばん下まで向ける版（DESIGN.md 17 章）．違いはキーフレームのファイルだけ
# （頭の pitch が 0.5 rad から 0.72 rad．ほかの関節は重心を合わせ直した分だけ 0.002 rad 以内で違う）．
# _shift_in30_look は，両足を着いたまま頭の動きだけを先に確かめる用（補正のかかる区間がないので aim4 の区別はない）
register_task("k1_juggle_pose_shift_in30_look", K1JugglePoseShiftIn30LookCfg())
register_task("k1_juggle_pose_low_in30_aim4_look", K1JugglePoseLowIn30Aim4LookCfg())
register_task("k1_juggle_pose_in30_aim4_look", K1JugglePoseIn30Aim4LookCfg())
register_task("k1_juggle_pose_low_in30_aim4_wait_look", K1JugglePoseLowIn30Aim4WaitLookCfg())
register_task("k1_juggle_pose_in30_aim4_wait_look", K1JugglePoseIn30Aim4WaitLookCfg())
# aim4 と，その待つ版で，上げた腿を水平にする版（DESIGN.md 18 章）．違いはキーフレームのファイルだけ．
# shift と low は aim4 と同じ動きになるので作らない（先に k1_juggle_pose_low_in30_aim4 で確かめる）
register_task("k1_juggle_pose_in30_aim4_thigh_horizontal", K1JugglePoseIn30Aim4ThighHorizontalCfg())
register_task("k1_juggle_pose_in30_aim4_wait_thigh_horizontal", K1JugglePoseIn30Aim4WaitThighHorizontalCfg())
