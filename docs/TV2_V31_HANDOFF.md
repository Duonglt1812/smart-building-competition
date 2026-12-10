# TV2 v3.1: PerAHUThermalBank — bàn giao cho TV1

Ngày: 10/12/2026. Nhánh: `feat/v31-per-ahu-rls`, tách từ `main@6f7baf5`
(tag `v3.0` trỏ tới `fea56f1`). Đây là tài liệu kỹ thuật, không phải báo cáo học phần.

## Phạm vi và trạng thái

TV2 bổ sung bank trong `smart_buildings/baselines/online_sysid.py`, tests trong
`tests/test_online_rls.py` và benchmark `benchmarks/benchmark_per_ahu_rls.py`.
Hành vi `OnlineThermalRLS` global được giữ nguyên; phần rollout sau validation
được tách thành helper dùng chung để bank không viết lại thuật toán dự báo.
`TransferPolicy`, `PolicyConfig` và pipeline Optuna v3.0 không thay đổi.
Bank chưa được gọi bởi controller mặc định.

TV1 cần tích hợp controller trước khi đóng gói notebook v3.1. Chưa có full
Train/Holdout, điểm Kaggle hay bằng chứng Gate C. Gate B vẫn provisional.
Không resume study v3.0 cũ sau khi thay nguồn code/fingerprint.

## API và đơn vị

```python
from smart_buildings.baselines.online_sysid import PerAHUThermalBank

bank = PerAHUThermalBank(
    n_ahu=K,
    forget_lambda=0.9985,
    theta_prior=(0.0, 0.05, 0.08, -0.08),  # hệ số exchange đã nhân 20
    idle_leak=0.0005,
    bias_bound=0.08,
    share_prior=True,      # False cho ablation bank độc lập
    sharing_strength=0.0005,
    max_gap_min=5.0,
)

leads = bank.predict_ahu_leads(
    ahu_t_min, ahu_t_max, ahu_oat, target_lo, target_hi, sf
)
# ... TV1 chọn action, chốt HWS, clip action, tính FINAL efforts ...
bank.update_all(
    ahu_t_min, ahu_t_max, ahu_t_mean, ahu_oat,
    ahu_u_heat, ahu_u_cool, dt_min=5.0,
)
```

- Nhiệt độ Kelvin; thời gian phút; effort [0,1].
- Min/max/mean và heat/cool phải có shape `[K]` (kể cả K=1).
- OAT, target_lo, target_hi, sf nhận scalar hoặc `[K]`; không nhận `[K,1]`.
- Danh sách kết quả dài K, đúng thứ tự AHU lúc tạo bank, dùng kiểu chung
  `g36_components.ThermalLeadTime`.
- `theta_scaled` và `theta_physical` trả bản sao `[K,4]`.
  `theta_physical[m] = [bias, exchange, heat_gain, cool_gain]` cho phương trình
  delta nhiệt mỗi 5 phút; `theta_scaled[:,1] = 20*exchange`.
- `diagnostics()` trả snapshots, không sửa được state bank qua snapshots.
  Chỉ gọi khi log/debug, không gọi trong benchmark đường nóng.
- `reset()` xóa mọi dữ liệu/priors đã học của episode. Tạo bank mới nếu K hoặc
  mapping zone thay đổi; không giữ model từ scenario trước, kể cả Holdout.

Default bank khớp RLS hiệu dụng trong TransferPolicy v3.0. Default generic của
`OnlineThermalRLS()` và trường `PolicyConfig.rls_forget_lambda` khác giá trị này;
không tự nối lambda của config vào bank trong cùng ablation.

## Toán học và prior sharing

Với AHU m, fit `y = 5/dt * (Tmean_m(t+1)-Tmean_m(t))` bằng feature
`[1, (OAT_m(t)-Tmean_m(t))/20, u_heat_m(t), u_cool_m(t)]`.
Mean phải thuộc cùng tập zone cố định với extrema của AHU, không phải mean tòa.

Bank tái sử dụng validation, transition history, excitation clocks, readiness
và rollout của OnlineThermalRLS. Chỉ batch phép tính RLS/covariance 4×4 bằng NumPy;
QP active constraints vẫn dùng `_project_theta_metric` theo P^-1. Nếu chỉ một
model có transition hoặc lambda cực nhỏ (<1e-4), dùng trực tiếp phép fit scalar.
Covariance có phổ [1e-4,4]; bias/gain giữ miền vật lý như estimator nền.

Chỉ heat/cool gain yếu được co về trung bình tòa theo từng hướng:

1. Donor là AHU có mẫu hiện tại hợp lệ, đủ 24h, >=12 transition effort >=0.1,
   variance <=0.5, kích thích cách <72h và exchange ổn định `0 <= a < 1`.
2. Trọng số donor là `1/P[j,j]`. Recipient chưa ready nên không tự làm donor
   trong cùng hướng. Tính center từ snapshot trước khi sửa bất kỳ recipient nào.
3. `q = min(1,n/12) * min(1,0.5/P[j,j])`, đặt q=0 khi stale.
   `gain += sharing_strength*(1-q)*(center-gain)` chỉ khi AHU vừa fit một
   transition hợp lệ. Không có donor: giữ anchor vật lý hiện có.
4. Bias/exchange không chia sẻ. Covariance, history, counts, readiness không
   được vay/copy. Co gain là tổ hợp lồi của các gain đúng dấu nên vẫn trong
   physical box; không tạo pseudo-observations hay giảm variance giả.

`sharing_strength=0.0005` là lựa chọn khởi đầu chưa tune. So sánh bank tắt/bật
sharing trên cùng SHA/config/manifest trước khi chọn release.

## Timing, sensor lỗi và gap

Tại bước t, dự báo với observation t trước khi chọn action. Gọi update_all
đúng một lần sau final action; update lưu action t và fit transition t-1 -> t.
Không truyền `_prev_u_heat/_prev_u_cool` vào bank, vì bank tự giữ action trước.
Không gọi thêm update ở đầu bước để “bù” rồi lại gọi cuối bước.

Bank không sửa state trong predict. Nếu một sensor trong nhóm zone lỗi ở obs t,
TV1 phải đánh dấu cả row AHU không hợp lệ cho cả predict và update (NaN extrema/
mean; hoặc NaN OAT nếu OAT lỗi). Không tính mean từ tập con zone còn hợp lệ rồi
fit với mean cũ. Predict không có tham số mean nên caller phải chuyển cờ mean
không hợp lệ sang NaN extrema. Các AHU khỏe vẫn học và dự báo bình thường.

Mẫu lỗi làm đứt history của AHU đó nhưng vẫn tăng elapsed/stale clocks với dt
hợp lệ. Mẫu khỏe tiếp theo chỉ seed cặp mới. Gap vượt max_gap_min không được
fit, nhưng obs hiện tại hợp lệ sẽ seed transition tiếp theo. Dùng dt thực nếu
có bước bị mất; không giả dt=5 cho khoảng trống. Chỉ tăng max_gap_min nếu biết
chắc action cũ được giữ xuyên suốt khoảng thời gian dài hơn.

Ready vẫn cần 24h và đủ excitation theo hướng cần thiết. Như scalar nền, count
là tích lũy trong episode; stale 72h chặn readiness và cần excitation mới.
Module lead 15–270 phút khi có nhu cầu; mục tiêu không đạt trong rollout trả
270 phút. `is_ready=True` không phải cam kết đạt comfort trong horizon.

## Việc TV1 cần làm

1. Thêm flag `use_per_ahu_rls=False` và optional bank injection cho tests;
   `use_rls=False` phải vô hiệu hóa bank. Giữ constructor cũ tương thích.
   Flag bank tắt phải giữ nguyên action v3.0, kể cả nhánh bleed=False legacy.
   Khi bank bật chỉ dùng đường bank, tránh vừa update global vừa update K model.
   Nếu metadata không có AHU, bỏ qua khởi tạo bank (K phải là số nguyên dương).
2. Reuse `_ahu_slices`, `_nonempty_ahu`, `_ahu_starts`, `_zone_ahu_idx`.
   `_zone_ahu_idx` hiện là chỉ số của danh sách AHU KHÔNG RỖNG; scatter các
   reduction sang vector đầy đủ `[K]`. AHU rỗng giữ NaN. Không hardcode offset
   action/K/V; xác nhận mapping positional plant trong metadata.
   Giải chuẩn hóa nhiệt zone đúng Kelvin như `_z_temp_idx` hiện tại; reuse
   `_read_ahu_oat` cho OAT, không đưa trực tiếp nhiệt zone normalized vào bank.
3. Tính final effort theo AHU sau `_emit_hws_command` và clip action:
   `u_cool = run * clip((0.15-SAT_norm)/1.15, 0, 1)`;
   `u_heat = run * pump * mean(clip((reheat_norm+1)/2,0,1))` trên zone của AHU.
   AHU OFF phải có cả hai effort bằng 0. Giữ heat và cool đồng thời nếu final
   action có reheat trong khi làm mát; không dùng boiler setpoint làm heat proxy.
4. Đặt bank update tại đường final action dùng chung, bao phủ early returns,
   sparse fallback và frost; không phụ thuộc `use_v23_bleed`. Giữ đường cập nhật
   global cũ khi flag bank=False. Nhánh global bleed=False hiện còn lag một bước;
   sửa nó là thay đổi baseline riêng, không gộp vào bank.
5. Dùng lead/active direction/cache theo AHU và wake mask `[K]`. Ready in-band
   trả direction none, lead=0: không đánh thức các AHU khác. AHU not-ready dùng
   rule fallback nền cho AHU đó, không lấy global max làm wake cho cả tòa.
6. Đưa mask xuyên suốt từ schedule đến preconditioning target bands và lệnh
   actuator. Supervisor có thể dùng any(mask) để chọn mode chung, nhưng không
   được broadcast một band/lead chung cho mọi AHU. Giữ frost, comfort occupied,
   minimum on/off, holiday/weekend và HWS shared plant. Controller vẫn áp cap
   heat 45/cool 120 phút, lunch 5–55; prediction cache ba bước phải bị hủy khi
   sensor/mapping/reset hoặc schedule không còn hợp lệ.
7. Thêm regression: flag off khớp baseline đã khóa; flag on chỉ wake AHU cần
   thiết; day-1/mixed readiness; cả hai cờ bleed; early return/sensor lỗi/reset.
   Đo whole-policy thật trên 85 zone, 5 cặp xen kẽ, mục tiêu <0.65 ms/bước.

TV2 không thay controller trong nhánh này để TV1 tích hợp chủ động và tránh
ghi đè công việc đồng thời. Chưa nên gọi notebook hiện tại là notebook v3.1.

## Kiểm thử, benchmark và đánh giá tiếp

Kết quả kiểm thử của phiên triển khai: **123 passed, 15 deprecation warnings,
58.85 s** cho toàn bộ `test_online_rls.py` (96 ca), `test_optuna_search.py` và
ba regression controller chọn lọc (pulse alignment, hardening, winter stability).
Đây không phải lượt pytest toàn repo. Có 53 ca bổ sung so với 43 ca RLS cũ.
Probe độc lập nạp code global tại `6f7baf5` vào bộ nhớ và so với code hiện tại:
**8.640 update +8.640 prediction khớp chính xác**, gồm các ca sưởi/mát/invalid sf.

Môi trường đã có trong checkout: Python 3.12.13, NumPy 2.0.2 tại
`results/venv-v30/Scripts/python.exe`. Không dùng `.venv` Python 3.14 cho lượt này.

```powershell
$tv31Python = '.\results\venv-v30\Scripts\python.exe'
& $tv31Python -B -m pytest -p no:cacheprovider -q tests/test_online_rls.py
& $tv31Python -B -m benchmarks.benchmark_per_ahu_rls --steps 8640 --repeats 5 --output results/v31-bank-benchmark-final.json --check-budget
```

Benchmark dùng dữ liệu tổng hợp tạo trước, K=1/3/9, workload mixed và sparse
(một nửa AHU không đủ kích thích), có 72h OFF. Mỗi đường đo bỏ một block warmup,
lấy 5 block ×8640 bước; tách update_only, cadence_3 và dự báo mỗi bước. Báo cả
median block mean, p95 từng call và các bước thực sự rollout. Ngưỡng 0.18 ms
áp cho median block mean; không phải cam kết mọi call/p95 đều dưới ngưỡng.
Đây là benchmark bank, không thay cho benchmark whole-policy/Kaggle.
JSON ghi SHA-256 nguồn (chuẩn hóa LF), runtime và HEAD để phân biệt code chưa
commit trên cùng nền. `--check-budget` yêu cầu cả stress every_step; không dùng
riêng kết quả cadence_3 để gọi strict check này đã đạt.

Kết quả bản cuối trên máy hiện tại, K=9 (ms/bước, median của 5 block):

- Mixed: update 0.11989; cadence_3 0.14753; every_step 0.16367.
- Sparse: update 0.14443; cadence_3 0.16240; every_step 0.18394.
- Cadence budget đạt cho toàn bộ K=1/3/9. **Strict check chưa đạt** vì sparse
  every_step vượt 0.18; script trả exit code 1. Không đánh dấu Gate C/runtime
  tổng thể đạt từ phép đo này. Sparse cadence_3 có p95 từng call 0.20410 ms.
  TV1 cần giữ cadence dự báo và đo whole-policy thật; nếu cần dự báo mọi bước
  cho toàn K thì phải tối ưu thêm. Không hạ ngưỡng để đổi kết quả check.
- Artifact: `results/v31-bank-benchmark-final.json` (results bị Git ignore;
  chuyển riêng cùng nhánh code khi bàn giao). Không dùng các probe trước làm
  kết quả chính thức của bản cuối.

Sau tích hợp, TV3 chấm ba cấu hình global / bank không sharing / bank có sharing.
Khóa đủ config 24 trường, tham số bank, flags, SHA, manifest/seed/horizon. Cần
thêm đường truyền flags vào evaluator/validator và provenance, không viết lại
sampler/objective. Log theta, readiness, prior_source/donor_count, lead và wake
theo AHU, cùng reward breakdown, raw objective và severe steps.

Smoke nóng/lạnh trước; phoenix_5 cần kiểm tra riêng vì không nằm trong Quick-8.
Full gate cần 30 Train +12 Holdout ×8640, thắng cùng nền v3.0, mục tiêu Local
0.00665–0.00685, 0 severe/NaN/Inf, action hợp lệ và đo comfort zone-level.
Không dùng Quick-8 thay full validation.

Nhánh TV3 `origin/nhathuy-tv3tv@a9e3b36` đã có diagnostics/experiment log và
`smart_buildings/holdout_set.yaml`. Manifest đó dùng building Train + weather
khác; cần phân biệt weather transfer với building transfer theo v4, và xuất
JSON `{scenarios:[{scenario_id,directory},...]}` cùng artifacts ngoài thư mục
Train để dùng `optimization.validate`. Chưa có bằng chứng Holdout mới đã đáp ứng
đủ thiết kế building chưa gặp của v4.

Sau smoke/integration, TV3 đóng gói module online_sysid mới trong notebook theo
cơ chế nạp module hiện có, rồi chạy offline Save & Run All. Không cần weight
offline; RLS học/reset trong từng episode khi inference. Full validation là
phần nghiệm thu điểm, không phải đầu vào bắt buộc để bank khởi tạo.
