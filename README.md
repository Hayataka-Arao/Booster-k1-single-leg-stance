# K1 片脚立ち（決め打ち）

日本語 | [English](README.en.md)

Booster K1 を右脚で立たせ，左脚の腿を上げて膝を曲げた姿勢を 5 秒保ち，両脚立ちに戻す．
決め打ちの関節角を順に再生し，片脚の間だけ IMU の傾きで支持脚の足首を補正する．強化学習は使わない．

公式の [booster_deploy](https://github.com/BoosterRobotics/booster_deploy) のタスクとして書いてあり，MuJoCo と実機で同じコードが動く．

どう考えて作ったか，実機で倒れたときに何を変えたかは [HOW_IT_WORKS.md](HOW_IT_WORKS.md) にある．

## 使うタスク

**`k1_juggle_pose_in30_aim4`** を使う．2026-12-21 に実機で 5 回とも支えなしで通ったのは，この設定である．

| タスク | 内容 |
|---|---|
| `k1_juggle_pose_shift_in30` | 重心を右足へ移して戻すだけ．足は上げない |
| `k1_juggle_pose_low_in30_aim4` | 左足を 3 cm 浮かせて戻す |
| `k1_juggle_pose_in30_aim4` | 腿を上げた姿勢まで行って戻る |

ほかにもタスクが登録されているが，比較用か試作である．
とくに名前に `look`，`thigh_horizontal` が付くものは，実機で試していない．

## 中心の処理

`deploy_task/juggle_pose/task.py` の `inference()` が毎周期（10 ms）呼ばれる．

```
目標角 = キーフレームを時刻で補間
傾き   = IMU の姿勢から計算
傾きが 25° を超えたら安全停止
片脚支持の区間なら:
    ずれ = 傾き − 開始時の傾き − 狙う傾き
    支持脚の足首 += kp × ずれ + kd × 角速度      # ±0.08 rad まで
目標角を返す
```

| 場所 | 内容 |
|---|---|
| `deploy_task/juggle_pose/` | booster_deploy のタスク本体 |
| `k1pose/` | 補間，足首の補正，キーフレームの読み書きなど |
| `keyframes/` | 関節角．上のタスクは `juggle_right_support_in30.yaml` を使う |
| `sim_check.py`，`sim_probes.py` | MuJoCo で画面なしに流し，転倒とトルクを調べる |
| `solve_keyframes.py` | 腿の角度などから，重心が支持足に乗る関節角を解いて YAML を作る |

`task.py` は 2 つ上のフォルダから `k1pose/` と `keyframes/` を探すので，フォルダの配置は変えない．
コメントに出てくる `DESIGN.md` と `REAL_TRIALS.md` は，このリポジトリには入っていない．

## シミュレーションで動かす

3 つのリポジトリを同じフォルダに並べる．

```bash
git clone https://github.com/Hayataka-Arao/Booster-k1-single-leg-stance
git clone https://github.com/BoosterRobotics/booster_deploy
git clone https://github.com/BoosterRobotics/booster_assets
git -C booster_deploy checkout 7bb1462
pip install -e booster_assets
pip install -r booster_deploy/requirements.txt "torch<2.16"   # 2.16 では booster_deploy（7bb1462）が起動しない

# 画面なし
cd Booster-k1-single-leg-stance
python sim_check.py --booster-deploy ../booster_deploy --keyframes keyframes/juggle_right_support_in30.yaml --balance-roll-cap 0.07

# 画面つき
ln -s "$(pwd)/deploy_task/juggle_pose" ../booster_deploy/tasks/juggle_pose
cd ../booster_deploy
python scripts/deploy.py --task k1_juggle_pose_in30_aim4 --mujoco
```

## 実機で動かす

**転倒に備えて必ず機体を保護する．** 公式の注意は，CUSTOM モードではホイストで吊るよう求めている．
こちらで通ったのは 1 台の機体（ファームウェア 1.8.0.9）と 1 つの床での結果で，別の機体や床で同じように立てるとは限らない．

実機では自分用のフォルダに `Booster-k1-single-leg-stance` と `booster_deploy` を clone し，上と同じように `checkout` とリンクをしておく．

```bash
source /home/booster/.booster_venv/bin/activate      # ROS 2 より先に有効にする
source /opt/booster/BoosterRos2Interface/install/setup.bash
cd <自分用のフォルダ>/booster_deploy
python scripts/deploy.py --task k1_juggle_pose_shift_in30      # 1. 重心移動だけ
python scripts/deploy.py --task k1_juggle_pose_low_in30_aim4   # 2. 足を少し浮かせる
python scripts/deploy.py --task k1_juggle_pose_in30_aim4       # 3. 腿を上げる
```

1 から順に，通ってから次へ進む．
起動したら `x` で CUSTOM モードに入って立った姿勢へ移り，`r` で動き出す．止めるときは Ctrl+C．

- Ctrl+C やエラーで終わると prepare（立った姿勢を保つ）へ移る．
- 傾きが 25° を超えて止まったときは damping になり，**関節の力が抜ける**．

## 前提と限界

- 平らな床で，浮かせた足を元の位置へ真下に戻す動きだけを扱う．段差や歩行は扱っていない．
- 区間の切り替えは時間で決まる．荷重や着地はセンサーで確かめていない．
