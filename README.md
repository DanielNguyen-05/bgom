# BGOM: Belief-Gated Object Memory cho JEPA world model

Mỗi vật được giữ dưới dạng một niềm tin (μ, Σ) trên đặc trưng V-JEPA 2 đóng băng, cập nhật bằng
bộ lọc Kalman học được: gate là hệ số Kalman, nhiễu quan sát R chỉ tính từ **bằng chứng che khuất**
(không nhìn sai số dự đoán), Σ tăng theo Q khi vật bị che, điểm ngạc nhiên là NLL.

- Ý tưởng, ánh xạ đề cương ↔ code, ablation, ghi chú thiết kế: [`docs/design.md`](docs/design.md)
- Chạy trên cụm Slurm từ đầu đến cuối: [`docs/slurm.md`](docs/slurm.md)

> Trạng thái: pipeline chạy được trên CPU với dữ liệu tổng hợp, test đều pass. **Chưa chạy** với
> V-JEPA 2, IntPhys 2 hay Kubric thật. Xem mục "Chưa kiểm chứng" trong `docs/design.md`.

## Cấu trúc

```
bgom/                    package Python (thư viện + CLI)
  cli.py                 MỘT điểm vào duy nhất: `bgom <lệnh>` hoặc `python -m bgom <lệnh>`
  config.py              YAML + kế thừa _base_ + override --set a.b=c
  utils.py               seed, log, checkpoint, LR
  models/                bgom.py (khối BGOM), slot_reader.py, stage1.py, layers.py
  data/                  manifest.py (manifest + dataset), intphys2.py, kubric_labels.py,
                         synthetic.py, video_list.py
  features/              encoders.py (V-JEPA 2, DINOv2), video_io.py, extract.py
  training/              stage1.py, stage2.py, losses.py, occlusion.py (che nhân tạo)
  eval/                  surprise, voe, intphys2, occlusion_analysis, belief_probe,
                         vjepa2_baseline, metrics, report (bảng tổng hợp + hình)
configs/                 base.yaml, stage1.yaml, synthetic_smoke.yaml, ablations/*.yaml
slurm/                   cluster.env (thông tin cụm), submit.sh, setup_*.sh, download.sh, jobs/*.sbatch
tools/                   run_queue.sh (hàng đợi), make_ablation_queue.sh, run_one.sh, eval_all.sh,
                         run_ablations_local.sh, smoke_test.sh
queues/                  file hàng đợi (mỗi dòng một lệnh), sinh ra khi dùng
kubric_gen/              Kubric: list_jobs.sh (hàng đợi render), render_one.sh (container), generate_occlusion_clip.py
tests/                   pytest
docs/                    design.md, slurm.md
```

## Lệnh

| Lệnh | Việc |
|---|---|
| `bgom make-synthetic` / `make-video-list` | dữ liệu tổng hợp cho CPU / danh sách video JSONL |
| `bgom extract` | trích đặc trưng V-JEPA 2 / DINOv2 ra đĩa (GPU) |
| `bgom train-stage1` | giai đoạn 1: slot reader + decoder |
| `bgom train` | giai đoạn 2: BGOM |
| `bgom eval-intphys2` / `eval-occlusion` / `eval-probe` | đánh giá IntPhys 2 / phân tích che khuất / belief probe |
| `bgom eval-vjepa2` | baseline predictor V-JEPA 2 |
| `bgom summarize` / `plot` | bảng `results/summary.md` / hình chính |

`bgom <lệnh> -h` để xem tham số. Lệnh train nhận config + override:
`bgom train --config configs/ablations/a2_r_sees_error.yaml --set train.lr=1e-4`.

## Cài đặt

```bash
# MacBook: chỉ kiểm tra code
pip install -e ".[dev]" && python -m pytest -q && bash tools/smoke_test.sh
# cụm GPU (login node): xem docs/slurm.md, bước 0
bash slurm/setup_storage.sh && bash slurm/setup_env.sh && bash slurm/download.sh
```

## Chạy trên Slurm (tóm tắt)

```bash
bash slurm/submit.sh                                   # liệt kê job và tham số
bash slurm/submit.sh test                              # kiểm tra GPU + test + trích thử 5 video
bash slurm/submit.sh extract_intphys2
OUT=runs/bgom_main bash slurm/submit.sh stage2
QUEUE=queues/ablations_a.txt bash slurm/submit.sh queue  # nhiều việc trong một job (cụm cấm job array)
```

Thông tin của cụm (partition, node loại trừ, conda, ổ `/media02`) nằm trong `slurm/cluster.env`. Toàn bộ quy trình ở `docs/slurm.md`.
