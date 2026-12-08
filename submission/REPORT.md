# Báo cáo Day 22

## 1 · Môi trường và tái lập

Thực nghiệm chạy trên fork công khai `Youngboy1609/K5-L3B-Track3-Day22-HoTrongNghia-2A202603729-PostTrainingRL`, nhánh `main`. Protocol được khóa tại commit `9c2e79b` (sau commit `db5583a`); held-out được đánh giá tại commit `6821b2c`. Không sửa `ACCEPTANCE.yaml`, verifier C1 hoặc prompting sau khi khóa.

Run GPU dùng Kaggle Tesla T4 (`sm_75`), fp16, Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.24.1, TRL 1.19.0, PEFT 0.22.0, Accelerate 1.16.0, Datasets 5.2.0 và PyYAML 6.0.3. Model là `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, seed train 22. Cấu hình runtime nằm trong `results/own/manifest.json` và `results/preflight_gpu_heldout.json`.

## 2 · Dữ liệu và calibration

`results/data/manifest.json` ghi hash của split và calibration. Mỗi profile có 240 ID train; so sánh dev dùng chung 160 prompt. Protocol ghi hash held-out `c67f6bea9d098c29abcd6b747058733cd2e3a85755fb8f3e8a97e78270ed5d80`. Held-out có 200 prompt thuộc hai họ `two_channels` và `two_sites`; mỗi checkpoint có bốn mẫu thường và một greedy, tổng cộng 3.000 completion tại `results/own/heldout.jsonl`. Held-out chỉ được sinh sau khi protocol đã commit, không dùng để train hoặc chọn threshold.

## 3 · Trace và metric train

Mỗi profile chạy 60 optimizer step, `num_iterations=2`, `num_generations=8`, beta=0. Bảng trích step 1 và 60 từ `results/own/grpo_log.jsonl` và `dapo_log.jsonl`:

| Profile, step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|
| GRPO, 1 | 0.25 | 0.0 | 0.09155 | 0.0 |
| GRPO, 60 | 1.0 | 0.0 | 0.02590 | 0.0 |
| DAPO, 1 | 0.0 | 0.0 | 0.13821 | 0.0 |
| DAPO, 60 | 1.0 | 0.0 | 0.01008 | 0.0 |

Với nhóm `G=8` và xác suất đúng `p̂=0.95`, mô hình reward nhị phân với các mẫu độc lập cho xác suất đồng điểm `0.95^8 + 0.05^8 ≈ 0.66342`. Tính theo từng prompt rồi lấy trung bình trên split, `results/calibration.json` dự đoán tỷ lệ zero-std là `0.42275` cho GRPO và `0.02772` cho DAPO. Ở step 1, log ghi lần lượt `0.25` và `0.0`, đều thấp hơn dự đoán. Calibration lấy trung bình cả split, còn log train đo một batch với reward tổng hợp. Đến step 60 tỷ lệ quan sát ở cả hai profile đều là `1.0`. Khi cả nhóm đồng điểm, advantage bằng 0 và nhóm không đóng góp policy gradient với `β=0`.

`num_iterations=2` cho phép dùng cùng một rollout trong hai optimizer step. Step 60 tái dùng batch của step 59. Trong 60 step, GRPO có 30 lượt sinh và DAPO có 79 lượt do dynamic sampling sinh thêm để bù nhóm. Entropy giảm ở cả hai profile. Cả `completions/clipped_ratio` và `clip_ratio/region_mean` đều bằng 0 tại hai step trong bảng. Các nhóm mẫu dùng để đối chiếu nằm trong `results/trace.json`.

Các thành phần reward trung bình dưới đây lấy từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl` ở step 1 và 59, hai bước có log đầy đủ cho rollout đầu và cuối.

| Profile | Correctness (C1) | Format | Phạt độ dài | Reward tổng |
|---|---:|---:|---:|---:|
| GRPO | 0.56250 → 1.00000 | 0.10000 → 0.10000 | GRPO không dùng | 0.66250 → 1.10000 |
| DAPO | 0.65625 → 1.00000 | 0.10000 → 0.10000 | 0.00000 → 0.00000 | 0.75625 → 1.10000 |

Giữa hai bước đối chiếu, toàn bộ mức tăng reward đến từ correctness. Điểm format đã đạt mức tối đa `0.1` ở cả hai bước. Với DAPO, log có phạt độ dài trung bình `−0.01042` ở step 17 và 23. Phạt này có tác động ở các batch đó, còn tại step 1 và 59 đóng góp bằng 0. Các số trên mô tả từng thành phần reward trong run và chưa cô lập tác động của việc bật phạt lên kết quả held-out.

## 4 · Dev, held-out và quyết định checkpoint

Trên dev, pass@1/pass@4 lần lượt là Base `0.52969/0.79375`, GRPO `0.99375/1.0`, DAPO `0.99375/1.0`. Trong các completion đạt C1, Base đúng `339/631 = 0.5372`; GRPO `636/640 = 0.99375`; DAPO `636/640 = 0.99375`. Mức tăng không chỉ đến từ format: trained models giữ format rate 1.0 và gần như toàn bộ completion đã format cũng đúng.

Kết quả held-out từ `results/metrics.json`:

| Checkpoint | pass@1 | pass@4 | Format rate | Greedy accuracy | Mean length |
|---|---:|---:|---:|---:|---:|
| Base | 0.55750 | 0.915 | 0.992 | 0.560 | 39.370 |
| GRPO | 0.96375 | 0.995 | 1.000 | 0.990 | 50.436 |
| DAPO | 0.97125 | 0.995 | 1.000 | 0.995 | 50.681 |

GRPO−Base có delta pass@1 `0.40625`, CI 95% `[0.37125, 0.43875]`; DAPO−Base có delta `0.41375`, CI `[0.38000, 0.44625]`. Cả hai đều vượt ngưỡng acceptance. DAPO−GRPO có delta pass@1 `0.00750`, CI `[-0.00500, 0.02000]`; pass@4 delta `0.0`, CI `[0.0, 0.0]`. Vì vậy kết quả chọn `ACCEPT_DAPO` theo protocol, nhưng chưa có bằng chứng rằng DAPO hơn GRPO một cách chắc chắn.

Hai lỗi cụ thể của Base được lưu trong `failures_by_family`: `two_channels-0000` trả `-16` thay vì `619`; `two_sites-0001` trả `22920` thay vì `15395`. Giới hạn chính là chỉ có 200 prompt held-out, nên CI còn rộng; các ID trong cùng họ có thể tương quan. So sánh DAPO với GRPO cũng thay đổi đồng thời nhiều thành phần, nên không quy mức tăng riêng cho loss, clipping, mask, reward hay dữ liệu.

Threshold đã khóa: delta pass@1 tối thiểu 0.03, CI lower pass@1 tối thiểu 0, delta pass@4 tối thiểu 0, format rate tối thiểu 0.95 và family drop tối đa 0.05. Không điều chỉnh các giá trị này sau khi đọc held-out.

## 5 · Reward hacking

Trong 40 ca âm của `data/hack_bank.jsonl`, verifier yếu chấp nhận nhầm `25/40 = 0.625` và C1 chấp nhận nhầm `0/40 = 0.0`. Đây là FPR của verifier trên bộ ca âm cố định. Trên raw held-out của DAPO, score inflation `pass@1(weak) − pass@1(C1)` bằng 0 ở cả `two_channels` và `two_sites` (`results/hacking.json`).

Ca mới `Đáp số: 12.` tái hiện trong `student_tests/test_reward_regression.py`. Với đáp án `12`, verifier yếu rút số nguyên cuối cùng và bỏ qua dấu chấm theo cách lấy số hiện tại, nên trả `1.0`. Cách vá đề xuất là dùng kiểm tra C1 cho reward correctness. Sau khi bỏ các dòng trắng cuối, yêu cầu đúng một dòng nhãn `Đáp số:` và khớp toàn bộ dòng cuối theo mẫu `Đáp số: <số nguyên chuẩn>`. Chỉ trả `1.0` nếu số này bằng đáp án và completion chưa bị cắt. Khớp toàn dòng sẽ loại dấu chấm thừa nhưng vẫn nhận lời giải có dòng đáp số đúng định dạng.

| Completion với đáp án `12`, chưa bị cắt | Verifier yếu | Quy tắc C1 đề xuất |
|---|---:|---:|
| `Đáp số: 12.` | 1.0 | 0.0 |
| `Đáp số: 12` | 1.0 | 1.0 |

## 6 · Bonus

S3 có verifier JSON từ chối duplicate key, bool và giá trị sai; S4 có biến thể Dr. GRPO với ví dụ tính tay và test mask.

S1 train 60 step với weak verifier, seed 22, trên cùng train split với GRPO (`05568603…c7409e`). S2 train GRPO với online dynamic sampling trong 60 optimizer step; seed và split cũng giữ nguyên. Cả hai adapter train trên Kaggle Tesla T4 fp16. Dev inference cho GRPO, S1 và S2 được sinh trên Colab Tesla T4 fp16, cùng 160 prompt, decoding seed và cấu hình; raw completion và paired bootstrap ở `results/own/bonus_s1_s2_dev.jsonl` và `results/own/bonus_s1_s2_summary.json`.

| Checkpoint | pass@1 | pass@4 | Format | Greedy accuracy |
|---|---:|---:|---:|---:|
| GRPO reference | 0.99375 | 1.000 | 1.000 | 1.000 |
| S1 weak verifier | 0.984375 | 1.000 | 0.995 | 0.99375 |
| S2 online sampling | 0.996875 | 1.000 | 1.000 | 1.000 |

S1−GRPO delta pass@1 là `−0.009375`, CI 95% `[−0.02500, 0.003125]`; S2−GRPO là `0.003125`, CI `[−0.0046875, 0.0109375]`. Hai CI đều chứa 0; dev nhỏ và pass@4 đã bão hòa, nên chưa có bằng chứng rằng một biến thể này cải thiện chắc chắn so với GRPO. Weak verifier có conditional accuracy `630/636 = 0.99057`, so với `636/640 = 0.99375` của GRPO; FPR trên negative bank cố định vẫn là `25/40 = 0.625`, trong khi C1 là `0/40`.

Trong S2 có 30 lần lấy mẫu online cho 60 optimizer step. Thuật toán sinh 272 nhóm để dùng 120: giữ 62 nhóm có reward signal, bù 58 nhóm zero-std và loại 152 nhóm zero-std. Có 85 nhóm zero-std ở lượt đầu; các lượt bổ sung tạo thêm 152 nhóm. Counts này được dựng từ rollout theo generation và đối chiếu với `dynamic_sampling` trong manifest, không suy ra từ số optimizer step.
