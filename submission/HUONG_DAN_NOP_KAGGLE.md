# Nộp candidate cá nhân A lên Kaggle

File cần import: **kaggle_solo_submission.ipynb** trong thư mục này.

Notebook nhúng nguyên trạng 5 module: g36_components, online_sysid,
economic_mpc, transfer_policy và solo_policy. `manifest.json` lưu SHA-256 của
từng file và commit nguồn. LICENSE/NOTICE Apache-2.0 cũng được giữ trong bundle.
Không sửa thuật toán, tham số A, simulator hoặc reward trong nhiệm vụ đóng gói.

Candidate được khóa là **A**, `enabled=True`, RLS theo AHU và economic planner
được kiểm tra khi khởi tạo. Lựa chọn này thay cho S0 trong bộ nộp lần này;
không thay đổi lựa chọn fallback trong báo cáo thực nghiệm cũ. A là candidate
thử nghiệm: screening giảm 0,257%, holdout 7 ngày tăng loss 0,439%. Chưa có
bằng chứng A giảm score Kaggle so với 0.01137; việc đóng gói không phải tối ưu mới.

## Các bước

1. Mở https://www.kaggle.com/competitions/neurips-2026-smart-buildings,
   đăng nhập tài khoản dự định nộp và mở một Notebook cho cuộc thi.
2. Chọn **File → Import Notebook**, import `kaggle_solo_submission.ipynb`.
3. Trong **Add Input**, gắn dữ liệu competition
   `neurips-2026-smart-buildings`. Notebook ưu tiên đường dẫn đã được notebook
   nhóm xác nhận: `/kaggle/input/competitions/neurips-2026-smart-buildings/`.
   Không cần gắn Dataset code `smart-building-v3-2` của nhóm hoặc Dataset cá nhân.
4. Đặt **Accelerator: None (CPU)**, **Internet: OFF**. Khởi động kernel mới,
   chạy từ cell đầu; không chạy kèm cell policy của notebook nhóm cũ.
5. **Run All** để kiểm tra. Log phải có `SELECTED CANDIDATE: A`, năm dòng
   `[FROZEN]`, rồi log episode/gateway của cuộc thi. Notebook không download,
   không pip install và không tham chiếu đường dẫn Windows/local.
6. Chờ gateway chính thức chạy xong. Notebook gọi đúng giao diện từ cell nhóm:
   `SmartBuildingsInferenceServer(TransferPolicy).run(competition_data_folder=...)`.
   Gateway chính thức tạo **`/kaggle/working/submission.parquet`**. Cell cuối kiểm
   tra file có tồn tại, đọc được bằng PyArrow và có ít nhất một dòng trong
   lần chạy thông thường. Notebook không tự sinh reward, schema hay hàng giả.
7. Kiểm tra output **`solo_submission_audit.json`**: `candidate` phải là `a`,
   `enabled` là `true`, có hash code, cấu hình và shape thực của building.
8. Chọn **Save Version → Save & Run All** với Internet OFF, CPU. Chờ version
   hoàn tất thành công và output có `submission.parquet`.
9. Dùng **Submit to Competition / Submit Predictions**, chọn đúng notebook,
   version vừa lưu và file `submission.parquet`. Không chọn artifact version cũ.
   Chờ Kaggle chấm; lưu score, version và submission ID thực tế.

Chạy gateway có thể mất nhiều giờ. Các thao tác trên do người dùng thực hiện;
agent chưa upload, submit hoặc thay đổi tài khoản/team.

## Các file trong thư mục

- `kaggle_solo_submission.ipynb`: **file duy nhất cần import/upload để nộp**.
- `solo_candidate_a.zip`: bản dự phòng của bundle đã nhúng. Không cần upload
  thành Dataset; nếu tự upload thì notebook vẫn dùng bundle bên trong notebook.
- `manifest.json`: đối chiếu candidate/commit/hash, không bắt buộc upload.
- `validation.json`: kết quả kiểm tra local và giới hạn kiểm chứng.

Dependencies số học/simulator đến từ môi trường Kaggle CPU và runtime cuộc thi,
giống notebook nhóm đã chạy. Cell đầu kiểm tra numpy, scipy, pandas, numba, gin,
cv2, matplotlib và helper metadata của simulator chính thức. Năm module policy
được nạp riêng theo thứ tự, không thay simulator/reward của ban tổ chức.
Không cần wheel hay pip cài qua Internet. Nếu môi trường Kaggle báo thiếu module,
hãy lưu traceback: phiên bản runtime đó chưa qua kiểm chứng, không bỏ qua lỗi
hoặc tạo file submission giả để tiếp tục.

## Kiểm chứng và giới hạn

URL notebook nhóm Version 380937315 trả HTTP 404 qua công cụ truy cập. Giao diện
import, lớp Policy và lời gọi `.run(competition_data_folder=...)` được đối chiếu
trực tiếp với các cell và log notebook nhóm do người dùng cung cấp trong chat.

Local test thực thi loader/adapter với Internet bị chặn, chạy simulator thật
288 bước cold + 288 bước hot, so từng action với candidate A local nguyên gốc,
kiểm tra shape/dtype/range, reset, candidate và hash. Server/base Policy trong
bài test chỉ là stand-in kiểm tra wiring API; **không phải gateway thật**.
Không dùng kết quả đó để tuyên bố đã chạy scoring hoặc đã tạo parquet chính
thức trên local. Xác nhận cuối về gateway và file parquet phải là bước Run All
trên Kaggle ở trên, nơi có runtime chính thức. Chưa có score mới được chấm.

Tái tạo và kiểm tra từ root repository:

```powershell
.\.venv-solo\Scripts\python.exe build_kaggle_solo.py
.\.venv-solo\Scripts\python.exe -m pytest tests/test_kaggle_solo_package.py -q -p no:cacheprovider
```
