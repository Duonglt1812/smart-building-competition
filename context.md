# CONTEXT — Smart Buildings 2026 | Solo Top 150

> Tài liệu bàn giao cho Codex. Đây là yêu cầu hiện hành của người dùng, ưu tiên hơn những giả định, phân công và lộ trình cũ trong Master Plan v4/v5 nếu có mâu thuẫn. Mục 1–8 giữ yêu cầu và thiết kế ban đầu; **mục 9 ghi tiến độ thực tế và việc cần làm tiếp theo, cập nhật ngày 11/12/2026 (giờ Việt Nam)**. Khi tiếp tục, đọc cả mục 9 để không lặp lại công việc đã xong hoặc coi ý tưởng cũ là kết quả đã đo.

## 1. Bối cảnh và mục tiêu

- Cuộc thi: [NeurIPS 2026 Smart Buildings](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview).
- Repo nền của nhóm: https://github.com/Duonglt1812/smart-building-competition — nhánh `main`, mốc v3.2 theo người dùng.
- Người thực hiện phần mới: **01 người**, có Codex hỗ trợ viết code, test, chạy thử và ghi kết quả. Không phân công TV1/TV2/TV3, không phụ thuộc việc nhóm tiếp tục nâng cấp.
- Ngày bắt đầu: 11/12/2026; hạn nộp cho giảng viên: **13/12/2026 (giờ Việt Nam, UTC+7)**. Giờ chốt cụ thể chưa biết; mặc định cần có kết quả hợp lệ từ sáng 13/12.
- Mục tiêu: **Public Kaggle score ≤ 0.00915 và Top 150**. 0.00915 là mốc tham chiếu do người dùng cung cấp, không bảo đảm thứ hạng vì leaderboard có thể thay đổi. Nếu đạt mốc và thứ hạng yêu cầu, dừng tối ưu lớn.
- Đây là sprint thi đấu, không phải dự án nghiên cứu dài hạn. Ưu tiên score thực, độ ổn định và nộp đúng hạn, không ưu tiên độ mới thuật toán hay viết paper.

### Kết quả Kaggle thực tế của nhóm (ảnh người dùng cung cấp ngày 11/12)

| Phiên bản | Notebook | Public score | Trạng thái |
|---|---|---:|---|
| v2.3 | notebook4b511ded6e – Version 2.3 | 0.01164 | Succeeded |
| v3.0 | TransferPolicy Notebook – Version 9 | 0.01154 | Succeeded |
| v3.1 | TransferPolicy Notebook – Version 10 | 0.01137 | Succeeded |
| v3.2 | TransferPolicy Notebook – Version 12 | 0.01137 | Succeeded |

v3.2 là baseline tham chiếu công khai của nhóm, **không phải submission cá nhân của người dùng**. v3.1 và v3.2 có cùng điểm ở độ chính xác hiển thị; không suy diễn rằng chúng có hành vi giống hệt nhau. Không cần điều tra vì sao hai bản bằng điểm.

- Khoảng cách cần giảm: `0.01137 - 0.00915 = 0.00222`, tương đương **19.53%** loss hiện tại.
- Các con số Kaggle 0.0083–0.0091 và Local 0.00615–0.00640 của v3.2 trong plan cũ là **dự kiến**, không được dùng làm kết quả đo. Local v3.2 ban đầu chưa có số xác nhận; các phép đo đối chứng S0 mới trong workspace được ghi riêng tại mục 9, không phải score Kaggle.
- Hệ số Kaggle/Local 1.35–1.42 là thống kê lịch sử ở phiên bản cũ, không phải quy luật cho v3.2. Local 0.00610–0.00630 chỉ là mục tiêu tham khảo; không suy ra đã đạt Kaggle từ local score.

## 2. Phạm vi công việc — yêu cầu bắt buộc

**Hãy tạo phiên bản cá nhân tốt hơn dựa trên nền v3.2, không nhận nhiệm vụ chữa lại hay hoàn thiện các phần việc của nhóm.**

- Coi v3.2 là nền đã đóng băng. Đọc code vừa đủ để hiểu luồng observation → quyết định → action, cấu hình thực dùng, runner và cách đóng gói notebook.
- Không truy tìm nguyên nhân v2.3/v3.0/v3.1/v3.2 tăng điểm ít, không audit toàn bộ lịch sử, không bisect, không tái tạo roadmap cũ, không refactor diện rộng hoặc chỉnh module chỉ để làm code đẹp hơn.
- Chỉ can thiệp nơi quyết định action/chi phí có khả năng cải thiện score trực tiếp. Ưu tiên thêm một policy/config/lớp quyết định cá nhân nhỏ, tái sử dụng controller nền; không sửa implementation của nhóm nếu có thể mở rộng bằng composition/config/feature flag.
- Được phép sửa một điểm tích hợp nếu thật sự cần cho thuật toán cá nhân, test hoặc submission. Giải thích ngắn lý do và giữ diff nhỏ. Không tự động đổi simulator, reward, evaluator chính thức, metadata hoặc dữ liệu.
- Không viết lại RLS/G36, không xây neural RL/GNN/Transformer, không làm MPC đa giờ đầy đủ, không chạy hàng trăm Optuna/CMA-ES trial. Không cố triển khai toàn bộ v3.3 của nhóm.
- Không hứa đạt 0.00915 khi chưa có submission thực tế. Không bịa benchmark hoặc gán cải thiện cho một thuật toán khi chưa chạy đối chứng.

## 3. Bảo toàn nền và xác định điểm tích hợp

Khi làm việc trong repo hiện có, kiểm tra `git status --short`, `git branch --show-current`, `git rev-parse HEAD` và các file thực tế. Bảo toàn mọi thay đổi chưa commit của người dùng. Không reset, clean, ghi đè hoặc push lên `main` nhóm. Nếu cần tạo branch riêng, dùng `solo/top150-v32` từ commit v3.2 đã xác nhận; lưu SHA baseline. Không mặc định remote main mới nhất luôn là bản đã nộp.

Các điểm tích hợp tham khảo từ Master Plan v5 (kiểm tra tên và signature thực tế trong checkout, không tin tuyệt đối số dòng cũ):

| File | Vai trò / cách sử dụng |
|---|---|
| `smart_buildings/baselines/transfer_policy.py` | Controller nền, `TransferPolicy`, FSM, các bước chọn action, coasting và HWS. Tái sử dụng. |
| `smart_buildings/baselines/economic_mpc.py` | `GreyBoxEconomicPlanner`, `EconomicPlannerConfig`, margin và áp suất. Điểm mở rộng ưu tiên. |
| `smart_buildings/baselines/online_sysid.py` | `PerAHUThermalBank`, online RLS. Giữ nguyên, chỉ sử dụng thông tin dự báo đã có nếu cần. |
| `smart_buildings/baselines/g36_components.py` | Quy tắc nền và cấu hình. Giữ nguyên nếu không cần thay đổi. |
| `eval_parallel.py` | Đánh giá local. Đọc `--help` và cách truyền config; dùng results-dir riêng theo candidate, tránh cache nhầm. |
| Notebook submission hiện có | Kiểm tra entry point, dependency và cách nạp code/config; đảm bảo candidate local và Kaggle là cùng phiên bản. |

Kiến trúc nền theo plan: G36 + FSM + Per-AHU RLS + GreyBoxEconomicPlanner + HWS reset/bleed. Xác minh các cờ thực dùng (`use_rls`, `use_per_ahu_rls`, `use_economic_mpc` nếu tồn tại) để biết mình đang chạy gì; không mở cuộc điều tra lỗi lịch sử.

## 4. Hướng thuật toán cá nhân

### Quyết định chính: Solo Economic Action Control (tên đề xuất)

Tận dụng động lực học và controller sẵn có để giảm nhu cầu HVAC không cần thiết; thay đổi **lớp quyết định kinh tế hoặc quy tắc coasting** chứ không xây lại toàn hệ thống. Ưu tiên một thay đổi có đòn bẩy chi phí rõ ràng thay vì kỳ vọng tinh chỉnh vài tham số nhỏ sẽ tự đạt mức giảm 19.53%.

Metric loss trung bình theo tài liệu nhóm là `0.6*Comfort + 0.2*Energy + 0.2*Carbon` (các thành phần theo định nghĩa chuẩn hóa chính thức). Thông tin v2.2 trong plan cũ cho thấy Energy + Carbon chiếm 86.6%, nhưng tỷ trọng này chưa được xác nhận cho v3.2. Chỉ dùng như giả thuyết để thiết kế candidate, không như kết luận hiện tại.

### Candidate A — Economic coasting có dự báo ngắn, ưu tiên cao

- Dựa trên nhiệt độ, comfort band, headroom, xu hướng nhiệt hoặc dự báo RLS hiện có của từng AHU để cân nhắc giảm/tắt tải khi còn dư nhiệt an toàn; ưu tiên tránh chi phí gió ngoài trời và fan khi không cần.
- Có thể thử một bước hoặc 2–3 bước dự báo (5–15 phút); không dựng solver MPC mới. Dùng dự báo khi có đủ dữ liệu tin cậy; nếu không, quay về action nền. Nếu đang coasting, kiểm tra nguy cơ vượt band và cho wake sớm.
- Dùng điều kiện hiện có về occupancy/schedule, min on/off, preconditioning, frost/emergency và thiết bị. Không bỏ cơ chế bảo vệ. Không bật/tắt AHU theo tên thành phố hoặc ID tòa.
- Tham chiếu thử nghiệm tối giản từ plan v5: adaptive heating coast `enter_h = min(0.45, max(0.20, m))`, `wake_h = min(0.25, 0.70*enter_h)`, với `m` là margin hiệu dụng của AHU nếu có. Đây là phương án thử hoặc một phần của A, không phải công thức tối ưu đã xác nhận. Nếu cơ chế hiện tại không hỗ trợ an toàn, dùng điểm mở rộng phù hợp hoặc bỏ A, không đi sửa toàn bộ coasting của nhóm.

### Candidate B — Economic config trực tiếp, đối chứng nhanh

- Giữ policy nền, thử thay đổi giới hạn áp suất sưởi và cooling margin bằng config riêng, không refactor planner.
- Giá trị tham khảo từ plan v5 (chỉ áp dụng nếu đúng config baseline): `oa_heat_pa_min` 280 → 260 Pa; `min_cool_margin_k` 0.16 → 0.12; `mid_cool_margin_k` 0.22 → 0.18. Có thể tách B-cold và B-hot nếu đủ thời gian. Không giảm dưới giới hạn vật lý/actuator; giữ emergency và morning guard.
- Nếu A/B thắng trên cùng subset và không phá comfort, thử tổ hợp C = các thay đổi thắng; kiểm tra lại tương tác. Không gộp mù.
- Tùy chọn cuối: EOD relaxation 15–20 phút hoặc pre-cool 11h thêm 0.10 K, chỉ khi đã có thời gian và lợi ích được đo; không mặc định thêm cả hai. Bỏ nếu gây phân tán.

Thiết kế trên là đề xuất ban đầu; A/B và hai biến thể HWS đã được triển khai và đo tại mục 9. Ưu tiên candidate A hoặc một lớp quyết định kinh tế trực tiếp có guard nếu B không tạo đủ lợi ích. Giới hạn **3–4 candidate chính** (không tính baseline) trước code freeze; không mở thêm vòng nghiên cứu lớn. Nếu không có candidate thắng, lưu bản tốt nhất đã đo, báo rõ chưa đạt.

## 5. Thực nghiệm vừa đủ để chọn phiên bản (không audit nhóm)

1. S0: dùng v3.2 đóng băng làm đối chứng local; không nộp lại baseline Kaggle chỉ để tìm nguyên nhân vì đã có score nhóm 0.01137. Nếu cần một submission cá nhân dự phòng và được phép, cân nhắc riêng. Chạy smoke và benchmark subset một lần với config thật sự sử dụng.
2. Smoke cho mỗi candidate: 1 cold + 1 hot, khoảng 288 bước; kiểm tra action hợp lệ, finite, state reset và flag tắt tái lập baseline. Test mới chỉ nhằm bảo vệ phần code cá nhân.
3. Screening: 4–6 scenario train giống nhau cho S0 và candidate, khoảng 2016 bước (7 ngày) nếu ngân sách cho phép. Có thể lấy Fairbanks/Phoenix + khí hậu vừa/nóng ẩm theo plan v4, nhưng không hardcode chúng trong policy. Giữ cùng initial state, horizon, seeds và config ngoài thay đổi cần thử.
4. Chọn candidate thắng: mean score giảm; comfort không có vi phạm nghiêm trọng mới; `J = Mean + 0.25*CVaR20%` không tăng (CVaR là mean của ceil(20% số scenario) tệ nhất). Mức cải thiện 1% chỉ là sàn screening, không đủ để tuyên bố đạt mục tiêu.
5. Holdout: ít nhất 2–3 scenario ở tòa chưa dùng để chọn tham số nếu có sẵn; giữ bộ validation riêng, không tune lặp trên đó. Chạy full 8640 bước cho candidate tốt nhất nếu còn thời gian. Full 30 train × 8640 là mong muốn, không được làm lỡ giờ submit.
6. Log chỉ số cần thiết cho quyết định: mean loss, comfort/energy/carbon, worst scenario, CVaR, max temperature deviation nếu quan sát được, NaN/Inf, runtime, SHA, flags/config, danh sách scenario và số bước. Không yêu cầu làm báo cáo chẩn đoán nhóm hay vẽ đồ thị lịch sử. So sánh cùng tập/horizon, không dùng cache cũ.

### Guard bắt buộc

- Dùng metadata/spec, không hardcode số zone/AHU; continuous action đúng shape, dtype, hữu hạn và trong [-1,1]; discrete hợp lệ theo spec.
- Không tạo vi phạm comfort nghiêm trọng mới (độ lệch >5 K nếu có dữ liệu xác định); xem thêm sai lệch theo zone có người và tail risk. Không giả định regret trung bình thay thế được max zone deviation.
- Không làm tăng đáng kể runtime. Mục tiêu get_action <0.85 ms/bước theo plan cũ, nhưng cần đo; runtime notebook theo quy định hiện hành phải được xác nhận.
- Fallback về policy nền theo điều kiện hoặc tắt cờ. Không trộn action sau khi RLS đã ghi nhận action khác; nếu có lớp mới, đảm bảo estimator nhận đúng action cuối thực thi.
- Không dùng dữ liệu tương lai chưa được cung cấp hợp lệ, khai thác test ẩn, chỉnh reward hay bất kỳ cách lách luật nào.

## 6. Deadline và chiến lược submission

Dùng giờ Việt Nam. Dời các mốc lên nếu giảng viên yêu cầu chốt sớm hơn; lấy thời gian hiện tại khi bắt đầu để tính ngân sách còn lại. Plan v4 ước tính 6.8–7.5h cho một lần Kaggle scoring, chưa tính hàng đợi; không coi đây là cam kết. Kiểm tra quota và thời gian chạy hiện hành.

| Mốc nội bộ | Việc cần làm |
|---|---|
| 11/12 — ngay khi bắt đầu | Khóa SHA và config nền; smoke; đo tốc độ evaluator; chọn 1 điểm tích hợp. Không đọc lại toàn bộ lịch sử. |
| 11/12 — chiều/tối | Cài A/B, chạy screening cùng subset, chọn tối đa 1–2 ứng viên; kiểm tra holdout nhanh. |
| 11/12 — tối, cố gắng trước 22:00 | Chốt và submit S1 (candidate tốt nhất đã qua guard) nếu được phép và đủ quota. Có thể chạy local trong khi Kaggle chấm. |
| 12/12 — sáng | Đọc score S1. Nếu ≤0.00915 và Top 150, dừng. Nếu chưa đạt, chỉ thử một vòng thay đổi nhỏ/tổ hợp C đã có bằng chứng. |
| 12/12 — ưu tiên trước 12:00, muộn nhất nội bộ 16:00 | Code freeze và submit S2 nếu cần. Không chờ full local khi không đủ thời gian; vẫn phải qua smoke/guard. |
| 12/12 tối – sáng 13/12 | Chọn submission cá nhân hợp lệ đã chấm tốt nhất; lưu score/rank/timestamp và commit, chuẩn bị nộp giảng viên. Nếu pending, ghi rõ, không báo đạt. |

Không bắt buộc hai final submissions quốc tế, team merger hoặc paper track trong sprint. Không tự thực hiện submit Kaggle, push remote hoặc thay đổi team/account khi chưa có sự đồng ý của người dùng và quyền hợp lệ. Người dùng cần xác nhận với giảng viên, nhóm và Kaggle Rules rằng được phép dùng code nền nhóm cho bài cá nhân; giữ attribution/license và không dùng nhiều tài khoản để né quy định.

## 7. Đầu ra mong muốn từ Codex

- Code candidate cá nhân chạy được trong repo, diff nhỏ và tách biệt với `main` nhóm, có cấu hình/cờ rollback rõ ràng. Tên file/module chọn theo cấu trúc thật của repo.
- Test tối thiểu cho thay đổi cá nhân và lệnh chạy local tái lập được; kiểm tra notebook offline dùng chính xác code/config candidate. Không thay đổi toàn bộ pipeline submit nếu không cần.
- Một log ngắn (ví dụ `results/solo/experiments.csv`) ghi baseline/candidate, SHA, config, subset, horizon, loss, comfort, runtime và score Kaggle thực nếu có. Không lưu token, credential hoặc dữ liệu riêng tư vào Git.
- Ghi chú ngắn về phần kế thừa và phần đóng góp cá nhân, bản được chọn, hạn chế, lệnh tái lập và submission ID nếu người dùng cung cấp. Không biến thành paper hay báo cáo audit nhóm.

## 8. Cách Codex nên bắt đầu

**Đừng chỉ viết thêm kế hoạch.** Sau khi đọc context này, kiểm tra checkout và các API cần dùng, lập danh sách tối đa 3–5 việc cụ thể, rồi triển khai candidate đầu tiên và test ngay trong phạm vi cho phép. Không hỏi lại những thông tin đã có ở đây. Nếu gặp blocker thật (thiếu simulator/dữ liệu, không xác nhận được commit, quyền truy cập), ghi rõ và tiếp tục phần có thể làm an toàn. Không sửa bừa các module nhóm để vượt qua blocker. Báo kết quả thực tế, không báo thành công khi mới viết code hoặc chưa chạy được.

### Nguồn và thứ tự ưu tiên

1. Yêu cầu hiện tại của người dùng + ảnh kết quả Kaggle ngày 11/12/2026 (bảng tại mục 1).
2. Mã nguồn và config thực tế của commit v3.2 đang sử dụng; kết quả test/submission mới có bằng chứng.
3. `Smart_Buildings_2026_Master_Plan_v5_Solo_Top150_VI.docx` — ý tưởng tích hợp và guard, nhưng giả định score v3.2 và lịch baseline-submit cũ được cập nhật bởi context này.
4. `Smart_Buildings_2026_Master_Plan_v4_00090_VI(4).docx` — bối cảnh lịch sử và kiến trúc nhóm, không phải danh sách công việc cần hoàn thành.

Chỉ tiêu cuối cùng: **một bản cá nhân tốt hơn 0.01137, hướng tới ≤0.00915 / Top 150, có kết quả thật trước hạn 13/12**. Nếu không đạt, báo đúng số điểm tốt nhất và phần việc đã hoàn thành.

## 9. Tiến độ thực tế và bàn giao tiếp theo — 11/12/2026

### 9.1. Repository và code đã lưu

- Workspace chứa `context.md` này; Git repository thực nằm trong thư mục con `smart-building-competition/`. Các đường dẫn code dưới đây tính từ root Git repository.
- Remote `origin`: `https://github.com/Duonglt1812/smart-building-competition.git`.
- Nhánh cá nhân: **`solo/top150-v32`**. `main` được giữ nguyên tại **`c3aaa291888149f71a4e0523c34acbdba6e46b01`**, merge v3.2. Checkout sạch trước khi bắt đầu, không reset/clean hoặc sửa roadmap nhóm.
- Commit `03a5afa`: triển khai candidate và runner/test cá nhân; `9fcf953`, `20ecd6a`: lưu kết quả và ghi chú; `5f4aa38`: đóng gói notebook nộp Kaggle.
- `smart_buildings/baselines/solo_policy.py`: A dùng RLS sẵn có dự báo trôi nhiệt thụ động 2 bước (10 phút), điều chỉnh ngưỡng coast/wake và fallback khi dữ liệu chưa tin cậy. Controller nền chỉ thêm hook 21 dòng trước action emission. Không sửa thuật toán RLS/G36, simulator, reward, metadata hoặc evaluator chính thức.
- B chỉ đổi 3 tham số economic planner theo mục 4. H/W thử `hws_min_frac=0.55/0.95` so với nền 0.75, dùng lại pressure matching và emergency guard. **Đã dùng đủ 4 candidate chính; không mở thêm vòng tìm kiếm lớn.** Không ghép C vì chưa có các thay đổi thắng đủ điều kiện.
- `solo_eval.py`, `solo_report.py`: runner riêng, output mới cho từng lượt, đo raw action, comfort/energy/carbon, lệch nhiệt, runtime, cấu hình và source hash. Runner S0 đã đối chiếu chính xác với `eval_parallel.py` tại Singapore/2016 bước: loss `0.004586284641326139`, sai khác 0.0.
- Môi trường chạy: **`.venv-solo` Python 3.12.13**, dependencies theo `pyproject.toml`. `.venv` cũ Python 3.14 thiếu dependencies được bảo toàn.

### 9.2. Kết quả đã đo — không quy đổi thành Kaggle score

Đã ghi **42 lượt / 107.136 bước simulator**, chưa tính test và các lượt đối chiếu evaluator. Bộ test trước đóng gói: **127 test qua**.

Screening cùng 4 scenario, 2016 bước/scenario: `building_train_1/fairbanks_1`, `building_train_1/phoenix_5`, `building_train_2/denver_8`, `building_train_2/singapore_1`:

- S0 mean loss `0.01657930577`, J `0.02725152621`.
- A `0.01653669047`: giảm **0,257%**, J giảm và comfort guard qua; chưa đạt sàn cải thiện 1%.
- B `0.01667573273`: tăng loss **0,582%**, loại.
- H `0.01694537527`: tăng loss **2,208%**, loại.
- W `0.01651000479`: giảm **0,418%**, nhưng tăng 1 zone-step không có người lệch >5 K tại Denver; không qua strict guard.

Holdout A, 3 scenario ở tòa 4 chưa dùng để tune, 2016 bước/scenario:

- S0 `0.003506736292`, A `0.003522137258`: A tăng loss **0,439%**. Không có zone-step có người lệch >5 K ở cả hai.

Holdout W, 3 scenario mới ở tòa 7/8, **8640 bước/scenario**:

- S0 `0.01403698103`, W `0.01404548266`: W tăng loss **0,061%**, J tăng; zone-step có người lệch >5 K tăng **11 → 12**. W bị loại; không tune tiếp từ holdout.

**Kết luận thực nghiệm:** chưa candidate nào đủ điều kiện thay S0; fallback và mặc định trong `SoloPolicy` vẫn là S0. Không có bằng chứng đạt mức giảm 19,53% hay score ≤0.00915. Không chạy full 30 scenario. Log đầy đủ: `results/solo/experiments.csv`, `results/solo/summary.json`, `results/solo/candidates.json`; ghi chú và lệnh tái lập: `docs/SOLO_V32.md`.

### 9.3. Bộ submission cá nhân đã chuẩn bị

Theo yêu cầu tiếp theo, người dùng muốn nộp **thuật toán cá nhân**, giao Codex chọn candidate. Bộ nộp lần này chọn **A thử nghiệm**, vì A qua comfort guard trong các phép đo của nó còn W không qua guard. Đây **không phải** quyết định rằng A đã thắng holdout hoặc sẽ giảm Kaggle loss; không thay đổi fallback S0 trong kết luận thực nghiệm.

- File import trực tiếp: **`submission/kaggle_solo_submission.ipynb`**.
- Khóa `candidate='a', enabled=True`, kiểm tra RLS per-AHU/economic planner, hash nguồn và vị trí module để tránh nạp nhầm v3.2/S0.
- Nhúng 5 module policy cùng LICENSE/NOTICE. **Không cần Dataset code hoặc ZIP riêng**. `submission/solo_candidate_a.zip` chỉ là bản dự phòng đã được nhúng sẵn.
- Giữ simulator/reward/gateway của cuộc thi; dùng dependencies trong môi trường Kaggle CPU và competition runtime; không download/pip install hoặc dùng đường dẫn Windows trong notebook.
- Input chính thức: `/kaggle/input/competitions/neurips-2026-smart-buildings/`; CPU, Internet OFF.
- API lấy từ cell nhóm do người dùng cung cấp: lớp kế thừa `smart_buildings_inference_server.Policy`, gọi `SmartBuildingsInferenceServer(TransferPolicy).run(competition_data_folder=COMPETITION_DATA_FOLDER)`.
- Notebook nhóm tham chiếu: `https://www.kaggle.com/code/duongtung1812/transferpolicy-notebook?scriptVersionId=380937315`. Công cụ tải URL trả HTTP 404; đã đối chiếu với cell import/wrapper/run và log nhóm người dùng dán, **không tuyên bố đã tải/đọc toàn bộ notebook từ URL**.
- Đóng gói không sửa thuật toán. Test bổ sung qua: loader/adapter offline, **576 bước simulator thật** cold/hot, action bằng A local, đúng shape/dtype/range/finite, reset và hash.
- Test server ở local chỉ kiểm tra contract với stand-in. **Chưa chạy gateway chính thức trên Kaggle, chưa tạo parquet chính thức, chưa có submission ID/score/rank cá nhân**. Gateway thật phải tạo `/kaggle/working/submission.parquet`; notebook không tự sinh reward hay hàng submission giả.
- Hướng dẫn: `submission/HUONG_DAN_NOP_KAGGLE.md`; bằng chứng kiểm tra và giới hạn: `submission/validation.json`; hash/candidate: `submission/manifest.json`; tái tạo: `build_kaggle_solo.py`.

### 9.4. Việc tiếp theo theo kế hoạch

1. **Ưu tiên ngay:** import notebook A lên Kaggle, gắn dữ liệu cuộc thi, CPU/Internet OFF, kernel mới, Run All. Kiểm tra log `SELECTED CANDIDATE: A`, file audit `candidate=a`, `enabled=true`, và parquet thật. Nếu lỗi, lưu traceback đầy đủ; chỉ sửa lỗi đóng gói/API/dependency cần thiết, không tự sửa thuật toán hoặc dùng file submission giả.
2. Khi Run All thành công: Save Version → Save & Run All, chọn đúng version và `submission.parquet` để nộp S1. Người dùng thực hiện nộp trên tài khoản hợp lệ; agent chưa upload/submit/push. Kiểm tra quota/thời gian còn lại trên Kaggle, không coi ước lượng 6,8–7,5 giờ là cam kết.
3. Lưu version, submission ID, thời điểm, score và rank thực tế vào log/context. Nếu ≤0.00915 và Top 150 thì dừng tối ưu lớn. Nếu chưa đạt, hiện **không có tổ hợp thắng đã đo để mặc định làm S2**; đánh giá lại với bằng chứng S1 và thời gian còn lại, không tự mở lại tìm kiếm lớn hoặc tune lặp trên holdout đã xem.
4. Giữ mốc code freeze/S2 nội bộ 12/12 và chuẩn bị bản cá nhân hợp lệ đã được chấm tốt nhất cho sáng 13/12. Nếu chỉ pending hoặc chưa vượt 0.01137, ghi đúng trạng thái; score nhóm không thay thế submission cá nhân. Chốt giờ nộp cụ thể với giảng viên vì hiện chưa biết.
5. Lưu code lên **nhánh cá nhân** GitHub bằng hướng dẫn mục 9.5. Không push/merge lên `main` nhóm.

### 9.5. Lưu code lên GitHub

File `context.md` ngoài repository là bản đang mở trong IDE. Một bản cùng nội dung được lưu tại `smart-building-competition/context.md` để Git theo dõi; khi cập nhật sau này cần đồng bộ hai bản, không để bản repo mất tiến độ mới.

Mở PowerShell ở workspace hiện tại, chạy:

```powershell
Set-Location 'D:\Admin\UET\Machine Learning\BTL\smart-building-competition\smart-building-competition'
git status --short
git branch --show-current
git log -3 --oneline
git push -u origin solo/top150-v32
```

Nhánh hiện tại phải là `solo/top150-v32`. Các thay đổi đã được commit local; lệnh push đẩy các commit đó lên nhánh cá nhân của remote `origin`. Nếu GitHub yêu cầu đăng nhập, dùng tài khoản có quyền ghi repository và cơ chế đăng nhập của Git/Git Credential Manager; không ghi token vào file hoặc chat. Nếu bị từ chối quyền hoặc non-fast-forward, giữ nguyên thông báo lỗi để xử lý, **không dùng `--force`**.

Sau push, mở `https://github.com/Duonglt1812/smart-building-competition/tree/solo/top150-v32` để kiểm tra notebook, code và log. Chỉ cần lưu nhánh, không cần mở/merge PR vào main. Những lần lưu tiếp theo: xem `git diff`, `git add` đúng file đã sửa, `git commit -m "..."`, rồi `git push origin solo/top150-v32`.
