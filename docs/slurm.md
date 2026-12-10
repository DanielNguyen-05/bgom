# Chạy BGOM trên cụm GPU (Slurm)

Viết cho cụm của lab: login node `login02`, node `gpu01`–`gpu03` (A100 40 GB) và `gpu04` (V100), partition `batch`.
Các quy định của cụm đã được đưa vào code:

| Quy định của cụm | Code xử lý thế nào |
|---|---|
| 1 GPU, tối đa 8 CPU mỗi job | mọi job xin `--gres=gpu:1`, `--cpus-per-task=8` (4 worker cho DataLoader) |
| gpu04 là V100, không có bf16 | `GPU_SBATCH_ARGS="--exclude=gpu04"` trong `slurm/cluster.env` |
| driver 525 ở gpu01/gpu02 | ghim `torch==2.7.1+cu118` trong `requirements.txt` |
| tối đa 2 job chạy cùng lúc | `submit.sh` từ chối nộp khi đã có 2 job trong hàng chờ (`FORCE=1` để bỏ qua) |
| không nộp hàng loạt | không dùng job array; nhiều việc thì gom vào **một file hàng đợi** chạy bởi **một job** |
| mỗi job tối đa 2 ngày | job dài nhận tín hiệu 5 phút trước khi hết giờ, dừng gọn, rồi **tự nộp lại** từ môi trường sạch; code train tự chạy tiếp từ checkpoint |
| `/media` có hạn mức khoảng 100 GB | `data/ runs/ results/ containers/ .cache/` là symlink sang `/media02/$USER/bgom` |

Mọi lệnh chạy từ thư mục gốc của repo trên login node: `/media/$USER/bgom`.

## 0. Cài đặt một lần

**Code qua GitHub** (repo nên để private: code chưa công bố). Trên Mac, trong thư mục `bgom`:

```bash
git add -A && git status        # kiểm tra: KHÔNG được có .venv/, data/, _legacy/, runs/
git commit -m "BGOM: refactor + Slurm"
git push -u origin main          # remote: https://github.com/DanielNguyen-05/bgom.git
```

Trên login node, clone vào `/media/$USER` (đứng ở `/media/$USER`, không đứng trong thư mục dự án, để tránh `bgom/bgom`):

```bash
cd /media/$USER && git clone https://github.com/DanielNguyen-05/bgom.git   # repo private: cần token (PAT) hoặc SSH key
```

Sau này: sửa và `git push` trên Mac, rồi `git pull` trên server. Nên pull khi không có job nào chạy. Python
đã nạp lúc job bắt đầu thì không đổi, nhưng bash đọc script dần trong lúc chạy, còn mỗi dòng hàng đợi mới thì
chạy code vừa pull. Như vậy một job có thể chạy lẫn hai phiên bản code.

**Dữ liệu không đi qua git** (IntPhys 2 chỉ được dùng để đánh giá, và quá nặng). Chép thẳng từ Mac lên `/media02`:

```bash
rsync -avP data/IntPhys2 <tài-khoản>@<login-node>:/media02/<tài-khoản>/bgom/data/
```

**Trên login node:**

```bash
cd /media/$USER
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p /media/$USER/miniconda3 && rm Miniconda3-latest-Linux-x86_64.sh
/media/$USER/miniconda3/bin/conda init bash && source ~/.bashrc

cd /media/$USER/bgom
bash slurm/setup_storage.sh    # symlink data/ runs/ results/ containers/ .cache/ -> /media02/$USER/bgom
bash slurm/setup_env.sh        # env conda "bgom", Python 3.12, torch 2.7.1+cu118 (phải in ra: 2.7.1+cu118 11.8)
bash slurm/download.sh         # trọng số V-JEPA 2 / DINOv2 vào .cache, image Kubric (nếu có apptainer)
bash slurm/submit.sh           # liệt kê các job và tham số của chúng
bash slurm/submit.sh test      # 30 phút: bf16 trên GPU, pytest, trích thử 5 video -> logs/bgom_test_<id>.out
```

Nếu đường dẫn Miniconda hay tên env khác, sửa `slurm/cluster.env`. Đây là file duy nhất chứa thông tin của cụm.

## 1. Dữ liệu

### IntPhys 2 (chỉ để đánh giá)

```bash
bash slurm/submit.sh extract_intphys2     # đặc trưng Main + Debug, rồi baseline V-JEPA 2
```

### Kubric (huấn luyện, đường cong theo τ, belief probe)

Render là bước tốn nhất, và ở cụm này chỉ có 8 CPU mỗi job, 2 job cùng lúc. **Hãy đo trước:**

```bash
which apptainer || which singularity                 # cần một trong hai; không có thì hỏi admin
bash kubric_gen/list_jobs.sh test 100000 2 > queues/kubric_try.txt      # 2 seed × 4 biến thể = 8 clip
QUEUE=queues/kubric_try.txt bash slurm/submit.sh queue_cpu
grep rendered logs/bgom_cpuq_*.out                     # thời gian mỗi clip
```

Xem ảnh và `events.json` trong `data/kubric/test/`. Rồi tính tổng thời gian: kế hoạch đầy đủ có khoảng 22.800 clip
(train 15.000, val 1.200, test 5.600, probe 1.000). Ví dụ, nếu mỗi clip mất 3 phút trên 8 CPU, một job sẽ mất khoảng 48 ngày.
Khi đó cần giảm số clip, giảm `--samples` (mặc định 64 mẫu/pixel), hoặc render ở máy khác có Docker
(`kubric_gen/render_docker.sh`) rồi rsync về. **Quyết định quy mô sau khi có con số thật.**

Render cả một split (tự nộp lại sau mỗi 2 ngày, clip đã có thì bỏ qua):

```bash
bash kubric_gen/list_jobs.sh test 100000 1400 > queues/kubric_test.txt
QUEUE=queues/kubric_test.txt bash slurm/submit.sh queue_cpu
# xong thì (login node, việc nhẹ):
python -m bgom make-video-list --root data/kubric/test --kubric --out data/kubric/test/videos.jsonl
SPLIT=test bash slurm/submit.sh extract_kubric          # đặc trưng + nhãn, tự chạy tiếp nếu bị dừng
```

Lặp lại cho `train`, `val`, `probe`. Ghi chú:
- 1 bước = 2 khung; ở 8 fps thì 1 bước = 0,25 s.
- Đặc trưng nặng khoảng 25 MB mỗi clip Kubric, nên 15.000 clip train cần khoảng 370 GB. Phần này nằm trên `/media02` nhờ symlink.
  Thiếu chỗ thì trích với `--pool 2` (lưới 8×8, đặt `data.grid=[8,8]`).

## 2. Huấn luyện

```bash
bash slurm/submit.sh stage1                                  # -> runs/stage1/stage1_final.pt
OUT=runs/bgom_try EXTRA="train.max_steps=2000 train.eval_every=500" bash slurm/submit.sh stage2   # chạy thử
OUT=runs/bgom_main bash slurm/submit.sh stage2               # chạy đầy đủ
# hoặc nối đuôi: stage 2 chỉ bắt đầu khi stage 1 xong (job chờ vẫn tính vào giới hạn 2 job)
OUT=runs/bgom_main bash slurm/submit.sh stage2 --dependency=afterok:<JOBID_stage1>
```

- Stage 1: theo dõi `attn_max` trong `runs/stage1/train.log`. Giá trị này phải tăng rõ khỏi 1/K. Nếu sau khoảng 20k bước
  vẫn bằng 1/K thì slot chưa học được, và stage 2 sẽ vô nghĩa.
- Khi hết 2 ngày, job tự nộp lại (xem `logs/resubmit/`). Mất tối đa phần chạy kể từ checkpoint cuối
  (`train.ckpt_every`, mặc định 5000 bước).
- wandb chạy offline trên node tính toán (`WANDB_MODE=offline`). Sau đó chạy `wandb sync` từ login node.

## 3. Đánh giá

```bash
CKPT=runs/bgom_main/final.pt RES=results/bgom_main bash slurm/submit.sh eval
```

Bước nào chưa có manifest đặc trưng sẽ được bỏ qua và in thông báo. Muốn so với con số 57,5% đã công bố, dùng
`results/vjepa2_baseline` vừa đo lại ở bước 1.

## 4. Hàng đợi và ablation

Một **file hàng đợi** là danh sách lệnh, mỗi dòng một lệnh. Job `queue` (GPU) hoặc `queue_cpu` chạy lần lượt từng dòng:
- dòng xong được ghi vào `<file>.done`, dòng lỗi vào `<file>.failed`, rồi chạy tiếp dòng sau;
- job kiểm tra GPU trước khi bắt đầu, và kiểm tra lại sau mỗi lỗi; nếu GPU hỏng thì dừng;
- khi hết 2 ngày, job tự nộp lại và tiếp tục từ dòng đang dở.

Muốn chạy lại các dòng lỗi thì xóa chúng khỏi `.failed`.

```bash
# ablation: 16 cấu hình × 3 seed = 48 lần train + đánh giá, chia cho 2 job
PARTS=2 PART=0 bash tools/make_ablation_queue.sh > queues/ablations_a.txt
PARTS=2 PART=1 bash tools/make_ablation_queue.sh > queues/ablations_b.txt
QUEUE=queues/ablations_a.txt bash slurm/submit.sh queue
QUEUE=queues/ablations_b.txt bash slurm/submit.sh queue
# bắt đầu nhỏ: chỉ main và giả thuyết chính, seed 0
ONLY="main a2_r_sees_error a1_gate_sigmoid" SEEDS=0 bash tools/make_ablation_queue.sh > queues/first.txt

python -m bgom summarize                      # -> results/summary.md
python -m bgom plot --runs main=results/main/seed0 a2=results/a2_r_sees_error/seed0
```

Hàng đợi chạy theo thứ tự seed: mọi cấu hình chạy xong seed 0 rồi mới tới seed 1, nên sớm có một lượt so sánh đủ các cấu hình.
`a8_dinov2` cần đặc trưng DINOv2 (`--encoder dinov2`) và một stage 1 riêng (`STAGE1_DINOV2=...` khi nộp).
Thời gian: nếu mỗi lần train mất khoảng 8 giờ, 48 lần chia cho 2 GPU mất khoảng 8 ngày. Đây là ước tính, chưa đo.

File hàng đợi có thể viết tay, mỗi dòng là một lệnh bất kỳ. Ví dụ:

```
python -m bgom train --config configs/base.yaml --set output_dir=runs/lr1e-4 train.lr=1e-4 model.stage1_ckpt=runs/stage1/stage1_final.pt
bash tools/eval_all.sh runs/lr1e-4/final.pt results/lr1e-4
```

## 5. Theo dõi

```bash
squeue -u $USER                                  # R = đang chạy, PD = đang chờ (cột REASON giải thích)
tail -f logs/bgom_stage2_<id>.out
sacct -u $USER -S 2026-12-01 -o JobID,JobName%12,State%22,Elapsed,NodeList,ExitCode
grep -h FAILED logs/*.out; cat queues/*.failed
du -sh /media/$USER/* /media02/$USER/bgom/*      # dung lượng
```

Lỗi hay gặp ở cụm này (đầy đủ trong tài liệu của lab):
- `CANCELLED by 0` ngay khi bắt đầu: đã có 2 job đang chạy.
- `AssocMaxCpuPerJobLimit`: xin quá 8 CPU.
- `cuDNN … NOT_INITIALIZED`: torch không phải bản cu118. Chạy lại `setup_env.sh` sau khi gỡ torch.
- `Disk quota exceeded`: có gì đó ghi vào `/media` thay vì `/media02`. Kiểm tra lại các symlink bằng `bash slurm/setup_storage.sh`.

## Ánh xạ từ bản cũ

| Cũ | Mới |
|---|---|
| `sbatch slurm/0X_….sbatch` (sửa `CHANGE_ME` trong từng file) | `bash slurm/submit.sh <job>` (thông tin cụm nằm ở `slurm/cluster.env`) |
| `slurm/env.sh` | `slurm/common.sh` + `slurm/cluster.env` |
| `slurm/00_login_node_download.sh` | `slurm/setup_env.sh`, `setup_storage.sh`, `download.sh` |
| `03_kubric_render.sbatch` (job array) | `kubric_gen/list_jobs.sh` → hàng đợi → job `queue_cpu` |
| `08_ablations.sbatch` (job array) + `scripts/run_ablations.sh` | `tools/make_ablation_queue.sh` → hàng đợi → job `queue`; cả hai gọi `tools/run_one.sh` |
| `python scripts/<x>.py` | `python -m bgom <lệnh>` (xem `bgom -h`) |
