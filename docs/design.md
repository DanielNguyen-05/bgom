# BGOM – ý tưởng và thiết kế

## Ý tưởng

World model kiểu V-JEPA 2 không có bộ nhớ theo từng vật: khi vật bị che, mô hình "quên" nó, nên không thấy
lạ khi vật biến mất phi vật lý (V-JEPA 2 khoảng 57,5% trên IntPhys 2). BGOM giữ mỗi vật thành một niềm tin
Gaussian (μ, Σ) trên đặc trưng V-JEPA 2 đóng băng và cập nhật bằng bộ lọc Kalman học được:

- gate = hệ số Kalman K = Σ̄/(Σ̄+R), không phải sigmoid tự do;
- R chỉ được tính từ **bằng chứng che khuất** c (có vật khác đang chiếm chỗ mình dự đoán vật nằm),
  **không** nhìn sai số dự đoán o − μ̄ (giả thuyết chính, RQ2: nếu nhìn, mô hình học cách "giải thích hộ" mọi lần biến mất);
- khi bị che, gate đóng, μ trôi theo dynamics, Σ tăng theo Q;
- điểm ngạc nhiên = NLL của quan sát dưới N(μ̄, Σ̄ + R), nên che càng lâu càng "bao dung".

Hai giai đoạn: (1) Slot Attention + decoder tái tạo đặc trưng (`bgom train-stage1`), (2) BGOM không decoder,
không nhãn, đọc bằng slot reader đóng băng (`bgom train`).

## Ablation

```bash
bash tools/make_ablation_queue.sh > queues/ablations.txt && QUEUE=queues/ablations.txt bash slurm/submit.sh queue   # Slurm, xem docs/slurm.md
PARALLEL=2 bash tools/run_ablations_local.sh          # một máy không có Slurm
```
Kết quả gộp ở `results/summary.md` (trung bình ± độ lệch chuẩn theo seed).

| # trong đề cương | Config | Thay đổi |
|---|---|---|
| 1 Kiểu gate | `a1_gate_none`, `a1_gate_sigmoid` (Kalman = `base`) | không bộ nhớ; gate sigmoid kiểu TSA, cùng đầu vào và số tham số với g_R |
| 2 Đầu vào của R | `a2_r_sees_error`, `a2b_r_no_occlusion_evidence` | R nhìn thêm log (o − μ̄)²; R không có c |
| 3 Điểm ngạc nhiên | (lúc đánh giá) | `nll`, `nll_nosigma` (chỉ R), `l1` luôn được tính |
| 4 Q | `a4_q_zero`, `a4_q_const`, `a4c_q_interaction` | Q = 0; Q hằng; Q từ hidden của transformer (phụ thuộc tương tác) |
| 5 Che nhân tạo | `a5_occ_none`, `a5_occ_data`, `a5_occ_both` (đặc trưng = `base`) | |
| 6 Nhãn visibility | `a6_vis_bce` | thêm BCE(gate, visibility) |
| 7 Đơn vị bộ nhớ | `a7_patch_memory` | 16 vùng patch cố định thay vì slot |
| 8 Encoder | `a8_dinov2` | DINOv2-B; cần trích đặc trưng và train stage 1 riêng |
| 9 Đầu vào m | `a9_no_m` | g_R chỉ nhận c và log Σ̄ |
| (thiết kế gốc) | `a10_train_wq` | train W_q có gradient qua phép đọc (xem "Ghi chú thiết kế") |

## Ánh xạ với đề cương

| Đề cương | Code |
|---|---|
| (1) Dự đoán μ̄ = f_θ(μ), log Q = g_Q(μ), Σ̄ = Σ + Q | `bgom/models/bgom.py: BGOM.predict` (`SlotDynamics`: transformer 4 lớp, rộng 256, dự đoán phần dư) |
| (2) Đọc quan sát, query từ prior | `BGOM.read` → `SlotReader.attend(v2s(μ̄))` |
| (3) π = softmax_n φ(μ̄), c = Σ_n π Σ_{j≠k,bg} A | `BGOM.footprint`, `BGOM.occlusion_evidence` |
| (4) log R = g_R(c, m, log Σ̄), không nhìn o − μ̄ | `BGOM.step` (`r_inputs`), có test `test_R_does_not_see_prediction_error` |
| (5) Kalman: K = Σ̄/(Σ̄+R), μ, Σ = (1−K)Σ̄ | `BGOM.step`, tính trong log-space, fp32 |
| (6) S = NLL, S_video = max_t Σ_k S | `bgom/eval/surprise.py` |
| L_filt, L_roll, L_occ, L_π, L_floor | `bgom/training/losses.py`, trọng số mặc định 1 / 0,5 / 1 / 0,1 / 0,01 |
| Che nhân tạo trong dữ liệu / trong đặc trưng | Kubric `vanish`… / `bgom/training/occlusion.py` (dán patch của vật khác, không dùng token rỗng) |
| Hai giai đoạn | `bgom train-stage1` → `bgom train` (đóng băng W_k, W_v, GRU, init) |

## Ghi chú thiết kế (khác hoặc cụ thể hơn đề cương)

1. **Hai không gian.** Belief μ nằm trong không gian value (o là trung bình có trọng số của W_v F), đúng như
   phương trình. Nhưng Slot Attention cần trạng thái slot riêng (GRU) để các slot không dính vào nhau.
   Bản đầu dùng thẳng o làm trạng thái slot và bị sụp ngay: mọi slot đọc cùng một trung bình toàn cảnh.
   Vì vậy stage 1 học thêm map nhỏ `v2s: o → trạng thái slot`, và stage 2 dùng `v2s(μ̄)` làm query.
2. **Chống sụp (collapse).** Không có decoder thì mô hình có thể tự lái query của mình để mọi quan sát thành
   trung bình toàn cảnh, rất dễ dự đoán. Mặc định: W_q, v2s đóng băng từ stage 1 (`train_wq: false`), và không có
   gradient qua trọng số attention vào μ̄ (`read_stopgrad: true`). Đích o trong NLL luôn stop-gradient.
   Thiết kế gốc (train W_q) vẫn có ở `a10_train_wq`, nhưng cần theo dõi `attn_max`.
3. **Slot nền.** `bg_mode: fixed` coi slot 0 là nền (slot 0 có init riêng). `auto` chọn slot có khối lượng attention
   lớn nhất ở khung đầu. Cần kiểm tra trên dữ liệu thật xem slot 0 có thật sự học thành nền không.
4. **Gate sigmoid (ablation 1b)** vẫn lan truyền Σ = (1−g)Σ̄ để điểm NLL so được với Kalman. Chỉ khác ở chỗ
   g không bị ràng buộc bằng Σ̄/(Σ̄+R).
5. **Belief probe.** Hai thế giới là "vật trượt vào sau tường rồi đứng yên" và "không có vật". Sau thời điểm
   vật khuất, mọi khung giống hệt nhau, nên probe phân biệt được chỉ nhờ bộ nhớ. Nếu hai thế giới khác nhau
   sau khi khuất (như "vật bị xóa khi đã khuất") thì đầu vào giống hệt từ đầu và probe luôn ở mức ngẫu nhiên.
   Hãy đối chiếu với giao thức chính xác của bài "Tracking Is Not Permanence" trước khi báo cáo con số.
6. **Che nhân tạo trong đặc trưng** lấy mask vật từ một lượt lọc sạch (không gradient), che bằng patch của vật
   trong clip khác, tường che tĩnh phủ hợp mask theo cả đoạn (`static_occluder`). Một clip trong batch
   (xác suất `occlusion.prob`) bị che một đoạn τ ∈ [min_steps, max_steps].

## Rủi ro cần kiểm tra sớm trên dữ liệu thật

1. **Tường che bị gom vào slot nền.** c bỏ qua slot nền. Nếu Slot Attention gom bức tường tĩnh vào slot 0,
   c ≈ 0 khi vật đi sau tường: R không tăng, gate không đóng. Che nhân tạo lúc train luôn dùng patch của một
   vật khác, nên loss sẽ không lộ lỗi này. Sau stage 1, xem attention của vài clip Kubric / IntPhys 2.
2. **Ranh giới cửa sổ V-JEPA 2.** `bgom extract` mã hóa các cửa sổ 16 khung không chồng nhau, nên cứ 8 bước
   ngữ cảnh lại bị "reset". Có thể sinh đỉnh surprise theo chu kỳ mà `reduce_time: max` dễ bắt nhầm. Xem trace
   surprise của vài video possible trước khi tin con số IntPhys 2.

## Những gì chưa kiểm chứng / chưa làm

- **Chưa chạy thật:** trích đặc trưng V-JEPA 2/DINOv2 (API `get_vision_features` đã đối chiếu với source
  transformers), baseline predictor V-JEPA 2, đọc video thật, script Kubric (viết theo API công khai,
  chưa chạy trong Docker). Hãy render 1 clip, xem ảnh và `events.json`, trích đặc trưng 5 video rồi mới chạy lớn.
- **Chưa cài đặt:** Push-T / OGBench-Cube với planner CEM (dùng code LeWorldModel); các baseline Loci-Looped,
  Causal-JEPA, LeWorldModel, VideoMAEv2, Cosmos; encoder 15M của LeWorldModel (ablation 8 mới có DINOv2);
  loader riêng cho CLEVRER / Physion / SSv2 (dùng `bgom make-video-list` + `bgom extract`
  cho video bất kỳ là được, chỉ thiếu nhãn); ghép Hungarian khi slot đổi danh tính.
- **Siêu tham số** (λ, K, d, lr, số bước) là điểm khởi đầu theo đề cương, chưa tinh chỉnh.

## Ước tính tài nguyên

- Trích đặc trưng ViT-L: khoảng 0,1–0,2 s cho mỗi cửa sổ 16 khung (bf16). 15k clip × 6 cửa sổ khoảng 3–5 giờ.
- Stage 1: B=32, 8 bước, khoảng 100k bước, ước tính chưa tới 1 ngày.
- Stage 2: khoảng 5–15M tham số, B=16, 48 bước, mỗi run 60k bước ước tính vài giờ đến chưa tới 1 ngày; chạy 2–3 run song song được.

- GPU 40 GB: theo ước tính, cấu hình mặc định vừa bộ nhớ (stage 1 tốn nhất ở decoder broadcast
  B·K·N × 1024, khoảng 10 GB activation ở bf16). Nếu OOM, giảm `data.batch_size` qua `EXTRA="data.batch_size=16"`.

Các con số thời gian và bộ nhớ trên là ước tính, chưa đo.

