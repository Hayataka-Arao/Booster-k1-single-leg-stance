"""決め打ちの姿勢を MuJoCo の順運動学で釣り合わせ，キーフレームの YAML に書き出す（PC で実行）.

    python solve_keyframes.py --mjcf <booster_assets>/robots/K1/K1_22dof.xml
    python solve_keyframes.py --mjcf ... --support left --out keyframes/juggle_left_support.yaml
    python solve_keyframes.py --mjcf ... --contact instep --contact-height 0.15 --contact-forward 0.08 --out k.yaml
    python solve_keyframes.py --mjcf ... --contact thigh --contact-swing-knee 1.57 --out k.yaml

見た目を変えたいときは --swing-hip-pitch などを変えて作り直す．
--contact を付けると，遊脚の形は --swing-* ではなく当てる部位の条件から決める（DESIGN.md 11 章）．
このときは --out が必須（既定の出力先は実機で使う既定のキーフレームなので，上書きしない）．
重心・胴体の傾き・当てる面の条件を満たさない姿勢は保存しない．
YAML を手で直してもよいが，重心が足裏から出ていないかはこのスクリプトの表で確かめる．
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from k1pose import keyframes_io  # noqa: E402
from k1pose.pose_solver import (  # noqa: E402
    SOLE_HALF_WIDTH,
    ContactSpec,
    PoseSolver,
    PoseTargets,
    Timing,
    build_sequence,
    sequence_problems,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mjcf", required=True, help="booster_assets の robots/K1/K1_22dof.xml")
    p.add_argument("--out", default=None, help="既定は keyframes/juggle_<support>_support.yaml")
    defaults = PoseTargets()
    for f in fields(PoseTargets):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "support":
            p.add_argument(flag, choices=("left", "right"), default=defaults.support)
        else:
            p.add_argument(flag, type=float, default=getattr(defaults, f.name))
    tdef = Timing()
    for f in fields(Timing):
        p.add_argument(f"--t-{f.name}", type=float, default=getattr(tdef, f.name), help="秒")
    p.add_argument("--lift-fractions", type=float, nargs="+", default=[0.35, 0.7, 1.0])
    cdef = ContactSpec("instep")
    p.add_argument("--contact", choices=("instep", "thigh"), default=None,
                   help="当てる部位．指定すると遊脚の形をその条件から決める")
    p.add_argument("--contact-height", type=float, default=cdef.height, help="甲の上面の高さ [m]（instep）")
    p.add_argument("--contact-forward", type=float, default=cdef.forward,
                   help="遊脚の足裏中心の，支持足の足裏中心からの前後位置 [m]（instep）")
    p.add_argument("--contact-swing-knee", type=float, default=cdef.swing_knee, help="遊脚の膝 [rad]（thigh）")
    args = p.parse_args(argv)
    if args.contact is not None and args.out is None:
        p.error("--contact を使うときは --out で出力先を指定する（既定のキーフレームを上書きしないため）")
    return args


def contact_from_args(args: argparse.Namespace) -> ContactSpec | None:
    if args.contact is None:
        return None
    return ContactSpec(args.contact, height=args.contact_height, forward=args.contact_forward,
                       swing_knee=args.contact_swing_knee)


def main() -> None:
    args = parse_args()
    targets = PoseTargets(**{f.name: getattr(args, f.name) for f in fields(PoseTargets)})
    timing = Timing(**{f.name: getattr(args, f"t_{f.name}") for f in fields(Timing)})
    solver = PoseSolver(args.mjcf)
    contact = contact_from_args(args)
    seq, reports = build_sequence(solver, targets, timing, tuple(args.lift_fractions), contact)

    print(f"{'keyframe':12s} {'重心x[mm]':>9s} {'重心y[mm]':>9s} {'胴roll[deg]':>11s} "
          f"{'胴pitch[deg]':>12s} {'遊脚高さ[mm]':>12s}")
    for name, r in reports:
        print(f"{name:12s} {r.com_offset[0]*1e3:9.1f} {r.com_offset[1]*1e3:9.1f} "
              f"{r.trunk_roll*57.2958:11.2f} {r.trunk_pitch*57.2958:12.2f} {r.swing_sole_height*1e3:12.0f}")
    print(f"（足裏の半幅は {SOLE_HALF_WIDTH*1e3:.0f} mm．重心 y は支持足の中心から左が正）")
    if contact is not None:
        hold = next(kf for kf in seq.keyframes if kf.name == "hold")
        c = solver.contact_report(hold.q, targets.support, contact.kind)
        print(f"当てる面（{contact.kind}，hold）: 高さ {c.height*1e3:.0f} mm，前後 {c.forward*1e3:.0f} mm，"
              f"水平からの傾き {c.tilt*57.2958:.1f} deg")
    problems = sequence_problems(solver, seq, reports, targets, contact)
    if problems:
        raise SystemExit("保存しません．姿勢を見直してください:\n  " + "\n  ".join(problems))

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "keyframes" / f"juggle_{targets.support}_support.yaml")
    comment = ("solve_keyframes.py で生成．targets=" + str(asdict(targets))
               + " timing=" + str(asdict(timing))
               + ("" if contact is None else " contact=" + str(asdict(contact))))
    keyframes_io.save(seq, out, comment)
    print(f"書き出し: {out}")


if __name__ == "__main__":
    main()
