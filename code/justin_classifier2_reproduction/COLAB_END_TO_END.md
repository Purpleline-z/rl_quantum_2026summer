# Justin Classifier2 端到端（GPU, Google Colab）

Runtime → Change runtime type → **GPU (T4 即可)**。每个 cell 依次运行。结果每跑完一个 (seed, 条件) 就写进 Google Drive，
断线后重新运行同一个 cell 会自动跳过已完成的，不会重跑。

## Cell 1 — 挂载 Drive、拉代码、检查 GPU
```python
from google.colab import drive
drive.mount('/content/drive')
!rm -rf /content/rl && git clone --depth 1 --branch claude/fervent-allen-2jp1ct https://github.com/Purpleline-z/rl_quantum_2026summer /content/rl
!cd /content/rl && git log -1 --format='%H %s'
import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
!mkdir -p /content/drive/MyDrive/justin_e2e_results
```

## Cell 2 — 冒烟测试（约 1–2 分钟；必须不报错）
```python
!cd /content/rl/code/justin_classifier2_reproduction && python -W ignore run_reproduction.py --mode end_to_end --seeds 42 --conditions A,D --epochs 1 --samples 64 --out /content/smoke
```

## Cell 3 — 开发 seed 42/79/123（条件 A,B,C,D；用来做 convergence 检查和计时）
```python
!cd /content/rl/code/justin_classifier2_reproduction && python -W ignore run_reproduction.py --mode end_to_end --seeds dev --conditions A,B,C,D --out /content/drive/MyDrive/justin_e2e_results
```
跑完先把终端里每个 run 的耗时（"x.x min"）和 ETA 发给我，我据此决定后面跑多少个 seed。

## Cell 4 — discovery seeds（分批跑，每批一个 session；seed 顺序固定 202, 303, 400–429）
```python
# 第 1 批 (约 3-4 个 seed)：改 --seeds 即可继续下一批，已完成的会被跳过
!cd /content/rl/code/justin_classifier2_reproduction && python -W ignore run_reproduction.py --mode end_to_end --seeds 202,303,400,401 --conditions A,B,C,D --out /content/drive/MyDrive/justin_e2e_results
```
之后依次 `--seeds 402-405`、`406-409` … `426-429`。**不要跑 430–461**（confirmation seeds，保留；脚本默认会拒绝）。

## Cell 5 — 看进度 / 打包
```python
!ls /content/drive/MyDrive/justin_e2e_results | head -50; du -sh /content/drive/MyDrive/justin_e2e_results
!cd /content/drive/MyDrive && zip -qr justin_e2e_results.zip justin_e2e_results -x '*/models/*' && ls -la justin_e2e_results.zip
```
