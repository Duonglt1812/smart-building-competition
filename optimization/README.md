# Tối ưu bộ điều khiển v3.0

Pipeline chạy ngoại tuyến trên controller tag `v2.3` (`24e43b8a6fea92eab2bff08893c4247ff770628d`). Baseline hiện là **provisional**. Commit v2.3 ghi Train 0.00821 và Holdout 0.01372. Ngưỡng Train của Gate A là 0.00765. Các study cũ của TV2 vẫn nằm trong `results/`. Probe v2.3 cũ chạy 2 trial × Quick-8 × 360 bước với định dạng trước phiên bản này. Giữ các kết quả này để đối chiếu lịch sử và dùng thư mục mới cho pipeline hiện tại.

## 1. Môi trường Windows PowerShell

Chạy mọi lệnh từ thư mục Git có `pyproject.toml` và `optimization/`. Workspace hiện tại chứa repo trong thư mục con `smart-building-competition`.

```powershell
uv python install 3.12.13
$env:UV_PROJECT_ENVIRONMENT = Join-Path (Get-Location) 'results/venv-v30'
uv sync --frozen --python 3.12.13 --no-install-project
$py = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
uv pip install --python $py -r optimization/requirements.txt pytest
& $py --version
```

`--frozen` cài từ `uv.lock` hiện có. Optuna 4.6.0 và cmaes 0.12.0 chỉ được cài cho tối ưu offline. Nếu chạy lại `uv sync`, cài lại `optimization/requirements.txt` và pytest sau bước đồng bộ. Nếu cần đổi thư mục cache uv do quyền ghi, đặt `$env:UV_CACHE_DIR` tới một thư mục có quyền ghi trước khi cài.

## 2. Unit tests và CLI

```powershell
& $py -m pytest -q tests/test_optuna_search.py tests/test_online_rls.py tests/test_supervisory_v2.py -k 'not latency'
& $py -m optimization.optuna_search --help
& $py -m optimization.results --help
& $py -m optimization.results status --help
& $py -m optimization.results top8 --help
& $py -m optimization.results plot --help
& $py -m optimization.validate --help
```

Nếu cần chạy lại các test latency của controller, chờ tất cả simulator dừng rồi chạy lệnh sau.

```powershell
& $py -m pytest -q tests/test_supervisory_v2.py -k latency
```

## 3. Smoke simulator và Quick-8 TPE

Smoke đánh giá default v2.3 và một cấu hình TPE khác trên cùng scenario, 288 bước mỗi trial. Kiểm tra `metrics.scenarios` trong `study.json` để đối chiếu `total_steps`, `action_sha256` và loss.

```powershell
$smoke = 'results/v30-smoke'
& $py -m optimization.optuna_search --output $smoke --steps 288 --trials 2 --workers 1 --scenario building_train_1/fairbanks_1 --max-failures 1
& $py -m optimization.results status $smoke
```

Quick-8 mặc định dùng 2.016 bước mỗi scenario, gồm cả sáu tòa Train ở năm khí hậu. Building 5 có bốn tầng. Building 7 có nhiệt dung thể tích vỏ thấp nhất trong Train. Thành phần manifest nằm trong `optimization/simulator_eval.py` và được ghi vào từng study cùng SHA-256 của Gin, YAML, mặt bằng, phân vùng và weather CSV. Seed simulator do Gin và mặc định occupancy quy định. `--seed` là seed của sampler.

```text
building_train_1/fairbanks_1
building_train_2/phoenix_6
building_train_4/denver_2
building_train_5/fairbanks_5
building_train_5/singapore_4
building_train_7/phoenix_3
building_train_7/atlanta_8
building_train_8/singapore_7
```

Khởi động 5 trial Quick-8, sau đó nâng ngân sách trong cùng thư mục. Mỗi lệnh có thể chạy độc lập. `--trials` tính tổng trial `COMPLETE`, gồm cả trial default đã hoàn thành.

```powershell
$tpe = 'results/v30-quick8-tpe'
& $py -m optimization.optuna_search --sampler tpe --output $tpe --seed 42 --workers 4 --trials 5
& $py -m optimization.optuna_search --sampler tpe --output $tpe --seed 42 --workers 4 --trials 20
& $py -m optimization.optuna_search --sampler tpe --output $tpe --seed 42 --workers 4 --trials 50
& $py -m optimization.optuna_search --sampler tpe --output $tpe --seed 42 --workers 4 --trials 100
& $py -m optimization.optuna_search --sampler tpe --output $tpe --seed 42 --workers 4 --trials 200
```

Sau khi dừng, chạy lại lệnh với ngân sách muốn đạt. Thay đổi số worker được phép. Chạy tuần tự từng trial với tối đa `--workers` tiến trình scenario và một thread số học cho mỗi tiến trình. Có thể tăng số worker nếu máy còn CPU và RAM. Mặc định TPE có 200 trial, ba trial startup (bao gồm baseline nếu hoàn thành) và đề xuất được tái lập theo seed và số trial.

## 4. Khởi tạo và resume CMA-ES

Tạo study CMA-ES riêng khi TPE đã có trial hoàn thành. Muốn checkpoint sớm, chạy đến một ngân sách nhỏ trước khi nâng lên 60.

```powershell
$cma = 'results/v30-quick8-cmaes'
& $py -m optimization.optuna_search --sampler cmaes --output $cma --tpe-source $tpe --sigma 0.15 --seed 142 --workers 4 --trials 10
& $py -m optimization.optuna_search --sampler cmaes --output $cma --sigma 0.15 --seed 142 --workers 4 --trials 60
```

Lệnh thứ hai cũng là lệnh resume sau khi dừng. Chạy trực tiếp đến 60 bằng cách đặt `--trials 60` trong lệnh tạo study. Khi tạo mới, chọn điểm TPE tốt nhất làm tâm. Sigma 0.15 là độ lệch chuẩn ban đầu bằng 15% độ rộng mỗi chiều sau chuẩn hóa về [0, 1]. Tâm, sigma, seed và trial nguồn được lưu ngay khi tạo study. Tham số được đề xuất đồng thời bằng CMA-ES with Margin (`cmaes.CMAwM`). Hai biến integer đi qua lưới bước 1 theo đơn vị gốc. Trường cố định lấy giá trị cố định. Các nhóm nhiều trường trong schema được lấy mẫu cùng một vector với bounds độc lập. Các nhánh điều khiển ràng buộc hành vi ở runtime. Sampler báo lỗi nếu một biến thay đổi rơi ra ngoài search space đồng thời. Khi resume, các vector và objective `COMPLETE` dựng lại các thế hệ CMA-ES, kể cả khi lần chạy trước dừng giữa một thế hệ. Xem [tài liệu Optuna 4.6](https://optuna.readthedocs.io/en/v4.6.0/reference/samplers/generated/optuna.samplers.CmaEsSampler.html) và [cmaes 0.12.0](https://pypi.org/project/cmaes/0.12.0/).

### Search space và rủi ro phần đuôi

`PolicyConfig.optuna_specs()` khai báo 16 nhóm, 20 scalar, trên cấu hình 24 trường. TPE và CMA-ES dùng 17 scalar có hiệu lực (15 float, 2 int). `ramp_safety_factor` được dùng trong dự báo RLS. `damper_full_k` chỉ được ghi vào zone metadata và `reheat_expand_thresh` không có điểm đọc trong controller. `rls_forget_lambda` trong config mặc định là 0.995. Estimator tích hợp dùng 0.9985, nằm ngoài miền tìm kiếm 0.985–0.998. Ba trường này được giữ ở giá trị config mặc định trong JSON. TV1 cần chốt contract lambda và action timing trước khi thay baseline.

`loss_i = abs(total_reward_i / total_steps_i)`. Objective là `mean(loss) + 0.25 × CVaR20(loss)`. Với tám scenario, `CVaR20 = (loss_xấu_nhất + 0.6 × loss_xấu_thứ_hai) / 1.6`. Mỗi trial tạo policy và simulator riêng theo config và seed được ghi. Reward hoặc action không hợp lệ, thiếu scenario hay thiếu bước đều làm trial `FAIL`.

## 5. Xem tiến độ, khôi phục và bàn giao Top-8

```powershell
& $py -m optimization.results status $tpe
& $py -m optimization.results status $tpe $cma
$top = 'results/v30-top8'
& $py -m optimization.results top8 $tpe $cma --output $top
```

Nếu CMA-ES chưa bắt đầu, truyền riêng `$tpe`. Top-8 chạy được ngay khi có ứng viên `COMPLETE`. Chọn tối đa tám cấu hình khác nhau, giữ cấu hình tốt nhất từ mỗi sampler nếu có ứng viên, ưu tiên khoảng cách RMS tối thiểu 0.15 theo bounds giữa các cấu hình và điền phần còn thiếu theo objective. `ranking.csv` sắp các ứng viên đã chọn theo objective gốc. `baseline_config.json` đứng riêng làm đối chứng. Bàn giao `top8.json`, `ranking.csv`, `baseline_config.json` và thư mục `configs/` cho TV3.

- `study.sqlite3` là nguồn persistence. Giữ cả thư mục study, nhất là `study.sqlite3`, `launcher.sqlite3` và các thư mục `trial_*/`. Sao lưu khi launcher đã dừng để có snapshot file nhất quán.
- `study.json` và `trials.csv` lưu trạng thái, objective, cấu hình, runtime và metadata. `best_config.json` có từ trial `COMPLETE` đầu tiên. `trial_*/result.json` lưu chi tiết trial. `trial_*/scenarios/*.json` được ghi ngay khi từng worker kết thúc, kể cả lỗi.
- Ctrl+C lưu trạng thái trước khi thoát. Worker đang chạy có thể cần thời gian để thoát. Nếu terminal/máy tắt giữa trial, chạy lại cùng lệnh. Trial `RUNNING` được khôi phục thành `COMPLETE` nếu đủ kết quả hợp lệ đã lưu. Trial còn thiếu dữ liệu được đánh dấu `FAIL`. Trial `COMPLETE` được tính vào ngân sách ngay khi resume.
- Mỗi lượt mặc định dừng sau ba trial lỗi. Đọc `traceback` và các file scenario, xử lý nguyên nhân rồi chạy lại. Nếu baseline default chưa hoàn thành, launcher thử lại baseline trước các cấu hình TPE mới.
- Đổi commit, mã thực thi, phiên bản runtime, schema, sampler/seed, objective, manifest hoặc horizon cần thư mục study mới. Các study lịch sử được giữ để đối chiếu. Study Quick-8 TPE và CMA-ES cần cùng fingerprint thực nghiệm để truyền tâm và so sánh. Hai sampler có seed riêng.

## 6. Full Train và Holdout cho TV3

`optimization.validate` chấm mỗi JSON trên 30 Train hoặc trên manifest Holdout do TV3 cung cấp, mặc định 8.640 bước/scenario. Chạy default v2.3 và toàn bộ ứng viên trên cùng split/horizon. Mỗi config và split có thư mục kết quả riêng, chứa `validation.json`, `scenarios.csv` và chi tiết từng scenario.

```powershell
$workers = 4
$validation = 'results/v30-validation'
$bundle = Get-Content -Raw (Join-Path $top 'top8.json') | ConvertFrom-Json
$configs = @(Get-Item (Join-Path $top $bundle.baseline.config_file))
$configs += @($bundle.candidates | ForEach-Object { Get-Item (Join-Path $top $_.config_file) })
foreach ($config in $configs) {
    & $py -m optimization.validate --config $config.FullName --split train --output (Join-Path $validation "train/$($config.BaseName)") --workers $workers
    if ($LASTEXITCODE -ne 0) { throw "Train validation failed for $($config.Name)" }
}
```

TV3 chuẩn bị manifest có đúng 12 phần tử `scenarios`, mỗi phần tử có `scenario_id` và `directory`. Ví dụ một mục là `{"scenario_id":"building_0601/minneapolis_1","directory":"building_0601/minneapolis_1"}`. Đường dẫn thư mục tương đối được tính từ manifest. Mỗi thư mục cần Gin/YAML và hai file NPY được generator tạo. Trong Gin dùng đường dẫn dữ liệu tính từ repo hoặc đường dẫn tuyệt đối dạng `D:/...`, trỏ tới NPY đúng thư mục scenario. Manifest Holdout được dùng ở bước validation.

```powershell
$holdout = 'results/tv3-holdout/manifest.json'
foreach ($config in $configs) {
    & $py -m optimization.validate --config $config.FullName --split holdout --holdout-manifest $holdout --output (Join-Path $validation "holdout/$($config.BaseName)") --workers $workers
    if ($LASTEXITCODE -ne 0) { throw "Holdout validation failed for $($config.Name)" }
}
```

Khi chạy lại một validation lỗi, dùng thư mục đích mới để giữ log cũ. Gate B theo Master Plan cần xác nhận baseline v2.3 và so sánh trên bộ cố định. Train mean loss ≤ 0.00720 và giảm ≥3% so với default v2.3, Holdout cải thiện, đủ 8.640 bước trên mỗi scenario, không có NaN/Inf hoặc bước phạt nặng. TV1 kiểm tra hồi quy controller và benchmark 85 zone. Kết quả Quick-8 dùng để chọn ứng viên đưa sang full validation.

## 7. Sinh biểu đồ và CSV

```powershell
& $py -m optimization.results plot $tpe $cma --output results/v30-analysis
```

Có thể truyền riêng study TPE để xem tiến độ sớm. CLI lấy trial `COMPLETE` từ SQLite hoặc `study.json`. PNG 300 DPI và CSV dùng cùng dữ liệu đã đo. Thư mục phân tích có history, best-so-far, so sánh thời gian và objective hai sampler, mean/CVaR, loss theo scenario/khí hậu, baseline so với best, bảng Top-8 và phân bố tham số của tối đa 20 trial dẫn đầu. fANOVA được tính riêng cho từng sampler có ít nhất 20 trial và năm objective khác nhau. Diễn giải fANOVA theo dữ liệu đã lấy mẫu của study.

## 8. Hai study TPE chạy đồng thời

Phương án này dùng hai study TPE độc lập với seed 42 và 43, mỗi study 100 trial COMPLETE, gồm hai lượt default. Mỗi study học từ lịch sử riêng. Chuỗi tìm kiếm sẽ khác một study 200 trial. Máy hiện có tám lõi CPU, 16 luồng và RAM hệ thống 13,8 GiB. Snapshot worker dùng khoảng 350–510 MiB working set mỗi worker. Hai terminal với bốn worker mỗi terminal tạo tám worker scenario và hai launcher.

Đóng ứng dụng chiếm RAM, cắm sạc và chờ launcher cũ thoát trước khi thay lệnh chạy của study seed 42. Có thể chờ lượt 20 hiện tại kết thúc hoặc Ctrl+C rồi đợi tiến trình thoát. Mỗi terminal chạy từ cùng thư mục repo.

Terminal A chạy tiếp các trial đã có tới tổng 100:

```powershell
$py = '.\results\venv-v30\Scripts\python.exe'
& $py -m optimization.optuna_search --output results/v30-quick8-tpe --seed 42 --workers 4 --trials 100
```

Terminal B tạo study seed 1042 tới tổng 100:

```powershell
$py = '.\results\venv-v30\Scripts\python.exe'
& $py -m optimization.optuna_search --output results/v30-quick8-tpe-seed1042 --seed 1042 --workers 4 --trials 100
```

Lượt bốn worker đã đo khoảng 9–10 phút/trial. Nếu hai study đồng thời giữ được 9–13 phút/trial, mỗi study 100 trial cần khoảng 15–22 giờ. CMA-ES 60 trial với tám worker được ước tính thêm 7–9 giờ nếu mỗi trial mất 7–9 phút. Đây là ngoại suy. Chưa benchmark hai study đồng thời hoặc tám worker trong phiên này. Đo tổng COMPLETE/giờ sau khi cả hai study đều hoàn thành ít nhất một trial để điều chỉnh dự toán.

Khi cả hai đạt 100 COMPLETE, chọn nguồn TPE tốt nhất và chạy CMA-ES:

```powershell
$py = '.\results\venv-v30\Scripts\python.exe'
$a = 'results/v30-quick8-tpe'
$b = 'results/v30-quick8-tpe-seed1042'
$warm = & $py -m optimization.results best-source $a $b
if ($LASTEXITCODE -ne 0) { throw 'Cannot select a compatible TPE source' }
& $py -m optimization.optuna_search --sampler cmaes --output results/v30-quick8-cmaes --tpe-source $warm --seed 142 --sigma 0.15 --workers 8 --trials 60
```

Nếu CMA-ES đã có từ trước, dùng seed, sigma và tâm đã lưu khi resume. Để chọn tâm mới, dùng thư mục CMA-ES mới. Gom ứng viên và biểu đồ từ cả ba nguồn:

```powershell
& $py -m optimization.results status $a $b results/v30-quick8-cmaes
& $py -m optimization.results top8 $a $b results/v30-quick8-cmaes --output results/v30-top8-parallel
& $py -m optimization.results plot $a $b results/v30-quick8-cmaes --output results/v30-analysis-parallel
```

### Hai máy

Máy A chạy study seed 42 tới 100 COMPLETE, máy B chạy seed 1042 tới 100 COMPLETE. Mỗi máy có thể thử workers 6–8 tùy CPU và RAM. Cả hai cần cùng code, Git HEAD, Python, hệ điều hành/kiến trúc runtime và dependency để fingerprint khớp. Do repo có code chưa commit, chuyển snapshot gồm cả .git và các file code hiện tại sang máy B. Dùng Windows x64 và Python 3.12.13 như máy A. Có thể tạo gói source và danh sách phiên bản package như sau:

```powershell
$py = '.\results\venv-v30\Scripts\python.exe'
uv pip freeze --python $py | Set-Content -Encoding UTF8 results/v30-packages.txt
@'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path.cwd()
excluded = {'.venv', 'venv', 'env', 'results', '__pycache__', '.pytest_cache'}
with ZipFile(root / 'results/v30-code.zip', 'w', compression=ZIP_DEFLATED) as bundle:
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if path.is_file() and not excluded.intersection(relative.parts):
            bundle.write(path, relative.as_posix())
'@ | & $py -
```

Chuyển v30-code.zip và v30-packages.txt sang máy B. Giải nén repo vào thư mục trống rồi mở PowerShell tại đó. Thay đường dẫn D:/transfer/v30-packages.txt bằng vị trí thực tế của file nhận được:

```powershell
uv python install 3.12.13
uv venv --python 3.12.13 results/venv-v30
$py = '.\results\venv-v30\Scripts\python.exe'
uv pip install --python $py -r 'D:/transfer/v30-packages.txt'
& $py -m optimization.optuna_search --output results/v30-quick8-tpe-seed1042 --seed 1042 --workers 8 --trials 100
```

Máy A cũng có thể thử workers 8 sau khi launcher bốn worker đã thoát. Khi máy B hoàn thành, chép study.json của B về A tại results/from-machine-b/seed1042.json. Đặt biến $b thành đường dẫn JSON này trong lệnh chọn nguồn, Top-8 và plot. Giữ toàn bộ thư mục study ở máy B để sao lưu và resume. Chạy 60 trial CMA-ES trên một máy sau khi nhận đủ kết quả của cả hai. Công cụ sẽ từ chối gộp nếu fingerprint khác nhau.

## 9. Bàn giao code sau khi dừng ngày 09/12/2026

Hai launcher Optuna và các worker đã được dừng theo yêu cầu TV2. Study seed 42 có 8 trial COMPLETE và 1 FAIL do ngắt. Seed 1042 có 1 FAIL do ngắt, chưa có trial COMPLETE. Cả hai database qua SQLite integrity_check. Tám trial hoàn thành đã được kiểm tra lại toàn bộ config, đủ 8 scenario x 2016 bước, reward hữu hạn và objective/CVaR tính lại khớp. Tổng số bước của các trial COMPLETE là 129.024.

Trial 0 là default v2.3 và đang tốt nhất với objective 0.01812144770425689, mean loss 0.010358856944654304, CVaR20 0.031050363038410352. Bảy ứng viên còn lại có objective cao hơn baseline. Kết quả tạm được xuất tại results/v30-stopped-handoff, gồm bảy ứng viên và baseline đối chứng. Gói results/v30-stopped-results.zip giữ hai checkpoint và các file bàn giao. Thư mục results được Git ignore, nên chuyển gói này riêng nếu cần chia sẻ bằng chứng thí nghiệm.

Rà soát đã sửa việc worker có thể còn chạy sau Ctrl+C và bổ sung kiểm tra lại dữ liệu khi khôi phục trial RUNNING. Các sửa đổi này thay fingerprint thực thi. Sau khi commit/push hoặc pull bản sửa, tạo study mới cho lượt chạy tiếp theo. Hai study đã dừng giữ metadata của đúng code lúc thực nghiệm. Các lệnh status, top8 và plot vẫn đọc được kết quả lịch sử.

Sau sửa, pytest trên test_optuna_search.py, test_online_rls.py và test_supervisory_v2.py đạt 102 ca trong 222,58 giây, gồm các ca latency. Có 15 cảnh báo deprecation từ dependencies. Kiểm tra CLI help, compileall và git diff --check đều đạt. Kiểm tra riêng bằng một worker process thật xác nhận đường KeyboardInterrupt dọn worker trong khoảng 0,32 giây. Phiên rà soát chỉ chạy kiểm thử, các chiến dịch tối ưu đã dừng.

Thành viên nhận code lấy nhánh feat/v30-optuna-cvar, cài môi trường theo mục 1, rồi chạy kiểm tra và lượt Quick-8 mới:

```powershell
git fetch origin
git switch feat/v30-optuna-cvar
$env:UV_PROJECT_ENVIRONMENT = Join-Path (Get-Location) 'results/venv-v30'
uv sync --frozen --python 3.12.13 --no-install-project
$py = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
uv pip install --python $py -r optimization/requirements.txt pytest
& $py -m pytest -q tests/test_optuna_search.py tests/test_online_rls.py
& $py -m optimization.optuna_search --help
$tpe = 'results/v30-team-tpe'
& $py -m optimization.optuna_search --output $tpe --seed 42 --workers 4 --trials 5
```

Tiếp tục cùng thư mục tới 200 COMPLETE, rồi tạo CMA-ES 60 trial:

```powershell
& $py -m optimization.optuna_search --output $tpe --seed 42 --workers 4 --trials 200
$cma = 'results/v30-team-cmaes'
& $py -m optimization.optuna_search --sampler cmaes --output $cma --tpe-source $tpe --seed 142 --sigma 0.15 --workers 4 --trials 60
& $py -m optimization.results top8 $tpe $cma --output results/v30-team-top8
```

TV1 cần chốt lambda RLS hiệu dụng 0.9985 và action timing được ghi nhận bởi test xung. TV3 cần chốt manifest 12 Holdout, chấm baseline và ứng viên trên 30 Train/12 Holdout ở 8640 bước. Gate A/B còn chờ bằng chứng nghiệm thu. Người chạy có thể chọn hai study song song theo mục 8 nếu thống nhất cách phân bổ ngân sách đó.
