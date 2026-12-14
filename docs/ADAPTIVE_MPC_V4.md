# Adaptive MPC v4

Cập nhật ngày 14/12/2026 trên nhánh `feat/v4-adaptive-mpc`, tách từ commit `c3aaa29` trên nhánh `main`. Tài liệu này mô tả cấu trúc mã nguồn, hằng số vật lý, bất biến cấu hình, giới hạn vận hành và kết quả xác minh đã chạy trên nhánh.

## Phạm vi nhánh và tệp liên quan

Bảng dưới đây liệt kê các tệp được thêm mới hoặc chỉnh sửa trên nhánh `feat/v4-adaptive-mpc`.

| Đường dẫn tệp | Chức năng trong nhánh |
|---|---|
| `smart_buildings/baselines/adaptive_mpc_v4.py` | Định nghĩa `Settings`, `VARIANTS`, các hàm Numba, `arrival_limits`, `DepartureObserver` và `ZonePolicy` được gán bí danh `AdaptiveMPCV4Policy` |
| `smart_buildings/baselines/transfer_policy.py` | Điều hướng `TransferPolicy` sang `AdaptiveMPCV4Policy` theo mặc định và chuyển về Guideline 36 khi nhận tham số cũ |
| `optimization/build_submission.py` | Đóng gói năm mô-đun điều khiển thành notebook Kaggle định dạng nbformat 4 |
| `tests/test_adaptive_mpc_v4.py` | Kiểm thử bất biến cấu hình, cảm biến lỗi `NaN`/`Inf`, `reset()`, chuyển mạch Guideline 36, bỏ qua khởi tạo cũ, biến thể `v3_air_mpc` và cấu trúc notebook |
| `tests/test_supervisory_v2.py` | Giữ mặc định `use_adaptive_mpc=False` cho hàm bọc cục bộ và tách ngưỡng độ trễ giữa nhánh `use_rls=False` với nhánh `use_rls=True` |
| `.github/workflows/ci.yml` | Chạy kiểm tra biên dịch cú pháp, đóng gói notebook và `pytest tests/ -q` trên mỗi lần push hoặc pull request vào `main` |
| `docs/ADAPTIVE_MPC_V4.md` | Đặc tả kỹ thuật của `AdaptiveMPCV4Policy` trên `main` |

## Mô hình toán học và thông số vật lý

Hàm `ZonePolicy.estimate` cập nhật mô hình hồi quy đệ quy RLS sáu tham số `[a, b, c, d, e, f]` cho từng phòng với vector đặc trưng `phi = [outdoor - y, heat, slab - y, y.mean() - y, scheduled, 1]`. Hệ số quên của bộ lọc RLS là `0.9995`. Bốn tham số vật lý đầu bị chặn lần lượt trong các khoảng `[0.0, 0.05]`, `[0.002, 0.5]`, `[0.0, 0.8]` và `[0.0, 0.3]`. Nhiệt độ khối kết cấu sàn `slab` cập nhật theo bộ lọc bậc một với mẫu số `24`, còn sai số lệch `bias` cập nhật với hằng số thời gian `tau_bias = 7.28` và độ lệch mỗi bước bị kẹp trong `[-0.5, 0.5]`.

Các hằng số vật lý, giá năng lượng, phát thải và chân trời dự báo cố định trong `adaptive_mpc_v4.py` gồm danh sách sau.

- Nhiệt dung riêng thể tích không khí `AIR = 1207.2` J trên m3 K, suy ra từ `1.2 * 1006`.
- Hệ số lưu lượng nhiệt nước nóng `WATER = 125.4` W trên K trên căn bậc hai của bar, suy ra từ `1000 * 4180 * 0.108 / 3600`, với ngưỡng tối đa `WATER_MAX = WATER * sqrt(20)`.
- Giới hạn nhiệt độ gió cấp sau hộp tái nhiệt `DISCHARGE_MAX = 308.15` K.
- Hệ số chi phí và phát thải khí đốt lần lượt là `GAS_PRICE_J = 7.7 / (293.07107 * 3.6e6)` USD trên J và `GAS_CARBON_J = 53.12 / (293.07107 * 3.6e6)` kg CO2 trên J.
- Diện tích mỗi ô lưới mặt bằng là `0.04` m2, nhiệt dung riêng phòng khởi tạo là `23` W trên K trên m2 và tải nhiệt cảm biến mỗi người là `70` W.
- Chân trời dự báo gồm `2` bước cho độ nhạy tuyến tính trong `interval`, `3` chặng dài `1`, `2`, `3` bước với hệ số chiết khấu `0.93` trong `choose_sequence`, `4` bước trong `economic_terminals`, `60` bước trong `vent_horizon`, tối đa `48` bước trong `opening_cooling` và tối đa `192` bước trong `max_heat_lead`.

Bảng sau phân biệt các hằng số lấy từ vật lý của simulator với các tham số được hiệu chỉnh cho bộ điều khiển.

| Ký hiệu trong mã nguồn | Giá trị | Nguồn gốc |
|---|---|---|
| `AIR` | `1207.2` J trên m3 K | Hằng số nhiệt dung riêng thể tích không khí của simulator |
| `WATER` | `125.4` W trên K trên căn bar | Hệ số truyền nhiệt cuộn sưởi nước nóng của simulator |
| `DISCHARGE_MAX` | `308.15` K | Giới hạn nhiệt độ gió thổi tối đa của hộp VAV trong simulator |
| `GAS_PRICE_J`, `GAS_CARBON_J` | `7.7 / (293.07107 * 3.6e6)`, `53.12 / (293.07107 * 3.6e6)` | Biểu giá khí đốt và hệ số phát thải của simulator |
| `70` W | `70.0` W mỗi người | Tải nhiệt cảm biến chuẩn của một người trong bộ quan sát `DepartureObserver` |
| `23` W trên K trên m2 | `23.0` | Tiên nghiệm nhiệt dung riêng theo diện tích phòng trong `DepartureObserver` và `arrival_limits` |
| `12.06` | `12.06` | Trọng số suy giảm nhiệt lưu trữ ban đầu khi nhận dạng người đến |
| `tau_bias` | `7.28` | Hằng số thời gian lọc sai số lệch trong `ZonePolicy.estimate` |
| `capacity_fraction` | `0.752` | Tỷ lệ công suất dùng khi kiểm tra khởi động sớm trong `ZonePolicy.interval` |
| `0.9995` | `0.9995` | Hệ số quên của bộ lọc RLS sáu tham số |
| `0.93` | `0.93` | Hệ số chiết khấu theo chặng trong hàm tối ưu chuỗi `choose_sequence` |

## Cấu hình Settings và các biến thể VARIANTS

Phương thức `Settings.__post_init__` kiểm tra sáu điều kiện phụ thuộc giữa các cờ và phát sinh `ValueError` nếu vi phạm.

| Cờ kích hoạt | Điều kiện bắt buộc kèm theo |
|---|---|
| `cooling_observer` | `inverse_trim`, `conservative_exits` và `deep_setback` đều bằng `True` |
| `inverse_start` hoặc `inverse_trim` | `reconcile_heat` bằng `True` và `room_setback` khác `0.0` |
| `measured_margins` | `balance_forecast`, `trajectory_cost` và `sequence_mpc` đều bằng `True` |
| `deep_setback` | `room_setback` khác `0.0` và `conservative_exits` bằng `True` |
| `balance_forecast` | `room_setback` khác `0.0` |
| `economic_dispatch` | `coupled` bằng `True` |

Từ điển `VARIANTS` định nghĩa 12 cấu hình kế thừa tuần tự, bắt đầu từ `base` và kết thúc ở `v4_adaptive_mpc`.

| Tên biến thể | Cờ hoặc giá trị thay đổi so với bậc trước |
|---|---|
| `base` | Đặt `schedule_edges`, `dense_supply`, `coupled`, `adaptive_margin`, `economic_dispatch` bằng `False` |
| `economic` | Dùng toàn bộ giá trị mặc định của `Settings()` |
| `v2_economic` | Bật `adaptive_hws`, `exact_physics`, `multi_economic`, `pressure_capping`, `precool_guard`, `eod_coast`, `robust_guards` và đặt `hws_mode=1`, `w_comf=2.0`, `margin_scale=1.0` |
| `trajectory` | Kế thừa `v2_economic` và bật `trajectory_cost=True` |
| `sequence` | Kế thừa `trajectory` và bật `sequence_mpc=True` |
| `v3_air_mpc` | Kế thừa `sequence` và bật `recovery_qp`, `storage_vent`, `allocate_terminals` |
| `v4_initial` | Kế thừa `v3_air_mpc` và đặt `room_setback=4.0` |
| `v4_thermal` | Kế thừa `v4_initial` và bật `recovery_reserve`, `conservative_exits`, `reconcile_heat`, `balance_forecast` |
| `v4_margins` | Kế thừa `v4_thermal` và bật `measured_margins`, `capacity_prior`, `deep_setback` |
| `v4_inverse` | Kế thừa `v4_margins` và bật `transient_guard`, `inverse_start`, `inverse_trim` |
| `v4_previous` | Kế thừa `v4_inverse` và bật `load_matching`, `cooling_ramp` |
| `v4_adaptive_mpc` | Kế thừa `v4_previous` và bật `cooling_observer=True` |

## Giao diện TransferPolicy và đóng gói notebook

Hàm tạo `TransferPolicy.__init__` nhận tham số `use_adaptive_mpc: bool | None = None`. Khi `use_adaptive_mpc` là `None`, `TransferPolicy` chọn `AdaptiveMPCV4Policy` nếu `adaptive_mpc_settings` khác `None` hoặc không có tham số cũ nào được truyền vào. Chín tham số kích hoạt nhánh Guideline 36 cũ gồm `config`, `thermal_estimator`, `use_v23_bleed`, `use_per_ahu_rls`, `thermal_bank`, `use_economic_mpc`, `economic_planner`, `use_rls=False` và `share_prior=False`. Khi truyền giá trị `bool` tường minh cho `use_adaptive_mpc`, `TransferPolicy` giữ nguyên lựa chọn đó.

Khi `self._adaptive_mpc` được kích hoạt, `TransferPolicy.__init__` đặt `use_per_ahu_rls` và `use_economic_mpc` về `False`, đặt `_thermal_estimator`, `_thermal_bank` và `_economic_planner` về `None`, rồi kết thúc sớm để không khởi tạo các cấu trúc AHU và zone không dùng tới của hệ Guideline 36 cũ. Phương thức `TransferPolicy.reset()` gọi `self._adaptive_mpc.reset()` và kết thúc ngay khi `self._adaptive_mpc` khác `None`.

Kịch bản `optimization/build_submission.py` đọc năm tệp nguồn theo thứ tự cố định `g36_components`, `online_sysid`, `economic_mpc`, `adaptive_mpc_v4`, `transfer_policy` và ghi vào notebook đích ở thư mục `adaptive_mpc_v4_policy` của môi trường chạy Kaggle. Lệnh đóng gói chuẩn từ thư mục gốc của kho mã nguồn như sau.

```powershell
.venv\Scripts\python.exe optimization/build_submission.py submission_v4.ipynb
```

## Giới hạn và giả định hiện hành

Các giới hạn vận hành sau tồn tại trực tiếp trong mã nguồn hiện tại của nhánh.

- Bộ ước lượng `arrival_limits` và `DepartureObserver.vacant` chỉ áp dụng khi sức chứa bình quân mỗi phòng `seats` thuộc `{1, 2}`, số người đỉnh `peak >= 0.7 * seats * n`, số ô phòng `room_cells > 50` và `area * capacity * 0.025 < 70`.
- Các hàm lõi được biên dịch bằng `numba.njit`, nên bước chạy đầu tiên phát sinh chi phí biên dịch JIT trước khi đạt tốc độ thực thi ổn định.
- Việc tách phòng biên qua `zone_map` sử dụng `scipy.ndimage` khi `zone_map` là mảng 2 chiều. Nếu không có mảng 2 chiều hợp lệ, `self.is_ext` mặc định bằng `True` cho toàn bộ phòng.
- Khi `robust_guards=True`, cảm biến trả về `NaN` hoặc `Inf` dùng lại giá trị hữu hạn gần nhất của từng kênh, còn cặp tuần hoàn thời gian không hữu hạn được giải mã về chỉ số `0`.
- Tài liệu này không bao gồm điểm đánh giá 30 kịch bản Train/Holdout hay Kaggle Public Score cho bản `v4`.

## Xác minh đã chạy

Toàn bộ các kiểm tra dưới đây được chạy trên nhánh `feat/v4-adaptive-mpc` sau lần chỉnh sửa mã nguồn cuối cùng.

- Biên dịch cú pháp bằng `.venv\Scripts\python.exe -m py_compile` thoát với mã `0` trên `adaptive_mpc_v4.py`, `transfer_policy.py`, `build_submission.py`, `test_adaptive_mpc_v4.py` và `test_supervisory_v2.py`.
- Đối chiếu mã băm SHA-256 chuỗi hành động 96 bước trên `building_train_1/atlanta_2` và `building_train_1/fairbanks_1` trước và sau khi tái cấu trúc đều cho kết quả `d940d0a1161ee9b5c4743ebd8901be0855c793b2b3ca2f33ea22a1a92a457aeb`.
- Chạy thử `optimization/build_submission.py` tạo tệp JSON hợp lệ chuẩn `nbformat: 4` gồm `7` cell.
- Toàn bộ bộ kiểm thử `pytest tests/ -q` với `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` đạt `179 passed, 0 failed`.
