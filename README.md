# subgauss-lab

Census exact quy mô nhỏ (thư viện chuẩn thuần, số học hữu tỉ
`Fraction`) của **giá trị kỳ dị cực trị của ma trận ngẫu nhiên
sub-Gaussian**: đuôi trên/dưới của `s_max`, `s_min`, condition number
`kappa = s_max/s_min`, xác suất kỳ dị, và vai trò của kurtosis, phụ
thuộc hàng, bất đẳng hướng cột.

Cảm hứng từ abstract arXiv:2612.40048 — *Sharp tail bounds for the
extreme singular values of sub-Gaussian matrices* (Marcus Webb,
Morgan Lynch-Davies, nộp 23/12/2026): ma trận `m x n` hàng độc lập,
tâm 0, đẳng hướng, sub-Gaussian norm tối đa `K` có cận đuôi với
ngưỡng sắc `sqrt(m) +- K sqrt(n)`, hiệu chỉnh cấp `K log(eK)`, dao
động cấp `K sqrt(log(eK))`, mỗi đuôi xác suất hỏng tối đa
`exp(-t^2/2)`; với `K` cố định, `liminf m/n > K^2` bảo đảm condition
number bị chặn hầu chắc chắn về sau; kèm formalization Lean. Lab này
**chỉ đọc abstract**, không tái lập chứng minh, hằng số hiệu chỉnh
gốc hay bản Lean. Cơ chế được hình thức hoá exact ở quy mô nhỏ:
ma trận phần tử i.i.d. tâm 0 phương sai 1 thuộc bốn luật rời rạc
(Rademacher; sparse `0/+-sqrt(2)`; ba điểm kurtosis 3 kiểu Gaussian;
lệch hai điểm), census trên **ma trận Gram phân biệt** `G = A^T A`
bằng DP theo hàng (đếm nguyên exact — 16x3 chỉ 969 trạng thái Gram
cho `2^48` ma trận), trị riêng qua đa thức đặc trưng exact
(Faddeev–LeVerrier) + dãy Sturm (phân tích squarefree Yun, đếm nghiệm
kèm bội), condition number quyết định exact bằng bracket nhị phân +
resultant cho ca biên, định thức Bareiss nguyên.

Lưu ý chuẩn hoá: ngưỡng `sqrt(m) + sqrt(n)` trong lab ứng với
`K = 1`; hằng số `K` của một luật cụ thể phụ thuộc quy ước
sub-Gaussian norm, nên so sánh với `exp(-t^2/2)` ở đây là so sánh
hình dạng đuôi tại quy mô nhỏ, không phải kiểm chứng định lý.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test, ~4 giây
python3 benchmarks/benchmark.py         # 10 bảng exact, ~48 giây
```

## Phát hiện chính (exact, quy mô nhỏ)

- **Đuôi trên Rademacher nằm rất sâu dưới ngưỡng `K = 1`**: tại điểm
  lưới đầu tiên vượt cạnh `sqrt(m)+sqrt(3)`, `P(s_max > c)` chỉ
  `1/65536` (9x3, `c = 5`), `631/4194304 ≈ 0,000150` (12x3,
  `c = 5,5`), `163669/1073741824 ≈ 0,000152` (16x3, `c = 6`) — thấp
  hơn mốc `exp(-t^2/2) ≈ 0,96` nhiều bậc độ lớn; ngay dưới cạnh
  `0,23` đơn vị xác suất cũng chỉ `0,0054`–`0,0111`. Ở `n = 3` cố
  định phổ tập trung hẳn trong cạnh Marchenko–Pastur:
  `E lambda_max = 13,8954` so cạnh bình phương `22,3923` (9x3),
  `22,4386` so `32,8564` (16x3); đồng thời `E lambda_min >= 4,4922`
  so cạnh dưới bình phương `1,6077` (9x3).
- **Đuôi dưới có cao nguyên đúng bằng xác suất kỳ dị**: với
  Rademacher `n = 3`, `s_min` hoặc bằng 0 hoặc lớn hơn 1, nên
  `P(s_min < c)` không đổi trên `c in (0, 1]` và bằng `P(kỳ dị)`:
  `47/512 ≈ 0,0918` (6x3), `383/32768 ≈ 0,0117` (9x3),
  `3071/2097152 ≈ 0,00146` (12x3). Luật sparse/ba điểm/lệch không có
  cao nguyên này (`P(s_min < 1)` lớn hơn hẳn xác suất kỳ dị).
  Nguyên tử tại `s_min = 2` cũng lớn: `P(s_min < 2) = 0,1170` so
  `P(s_min <= 2) = 0,1729` tại 12x3.
- **Cùng phương sai, kurtosis quyết định độ béo đuôi** (6x3,
  `P(s_max > 4)`): Rademacher (kurtosis 1) `0,000977`, sparse (2)
  `0,041909`, ba điểm (3) `0,116685`, lệch (13/4) `0,115289`; tại
  `c = 4,5` luật lệch vượt lên đầu (`0,028974` so `0,016937` ba
  điểm, `0,002889` sparse, `0` Rademacher). Xác suất kỳ dị không
  đơn điệu theo kurtosis: sparse `0,064942` thấp hơn Rademacher
  `0,091797`, trong khi ba điểm `0,291705` và lệch `0,257954`.
- **Condition number có nguyên tử tại đúng 2 và không đơn điệu theo
  `m` ở quy mô nhỏ** (`n = 3`): `P(kappa = 2) = 3/8` tại `m = 3`
  (phần còn lại `kappa > 3` hoặc kỳ dị — không có `kappa` trong
  `(2, 3]`), `0` tại `m = 4` nhưng `P(kappa > 2)` lại nhảy lên
  `0,906250` từ `0,625000`; sau đó giảm đều `0,531250 / 0,339905 /
  0,181590 / 0,087914` tại `m = 6/9/12/16`, nguyên tử `P(kappa = 2)`
  thu hẹp `0,087891 -> 0,000671`. Đúng tinh thần abstract: tỉ lệ
  `m/n` lớn dần thì kappa bị chặn, nhưng lưới nguyên tạo dao động
  chẵn lẻ mà tiệm cận không thấy.
- **Kỳ dị ma trận dấu vuông**: `1/2, 5/8, 169/256 ≈ 0,6602,
  1343/2048 ≈ 0,6558` tại `n = 2, 3, 4, 5`; thêm hàng dập nhanh:
  `n = 3` từ `0,343750` (4x3) xuống `0,001464` (12x3), `n = 4` từ
  `0,370117` (5x4) xuống `0,048970` (8x4).
- **Cột trực giao bị cấm bởi số học**: `P(G = mI) = 3/32` (4x3),
  `3/256` (4x4), `5775/262144 ≈ 0,0220` (12x3) nhưng **đúng 0** tại
  6x3 và 9x3 — ba cột dấu trực giao từng cặp cần `4 | m` ở các cỡ
  này. Hạng 1 (mọi hàng bằng nhau sai khác dấu):
  `P = 2^{-(m-1)(n-1)}` khớp census (`1/1024` tại 6x3).
- **Lưới dấu bắt gần hết `lambda_max`**: max trên `x in {+-1}^n` của
  `x^T G x / n` luôn đạt ít nhất `3/4 lambda_max` trong census
  `n = 3` (`m = 6, 9, 12`: xác suất 1), đạt `7/8` với xác suất
  `≈ 0,971–0,976` và `15/16` với `0,619–0,786` tăng theo `m` —
  cơ chế epsilon-net đứng sau các chứng minh cận đuôi hoạt động tốt
  ngay ở lưới thô nhất.
- **Mô-men exact khớp công thức mọi luật**: `E tr G = mn`,
  `E det G = m!/(m-n)!` (`24` tại 4x3 cho cả bốn luật), còn
  `E tr G^2` tách theo kurtosis: `72 / 84 / 96 / 99` tại 4x3.
- **Phụ thuộc và bất đẳng hướng phá vỡ bức tranh**: hàng tương quan
  hoàn toàn cho hạng 1 và kỳ dị với xác suất 1; nhân đôi 3 hàng
  thành 6 hàng làm `P(s_max > 4)` nhảy từ `1/1024` lên `1/16`
  (64 lần); co giãn cột `(1,1,2)` đẩy `P(s_max > 5)` lên `39/64`
  và `(1,2,3)` cho `s_max > 7` chắc chắn tại 6x3 — đẳng hướng và
  độc lập hàng là giả thiết chịu lực, không phải trang trí.

Bắt/sửa trong lúc làm: phân tích squarefree bản đầu đếm bội nghiệm
sai (`(x-2)^3` cho 6 thay vì 3) — viết lại thuật toán Yun; đếm Sturm
tại điểm là nghiệm tính cả nghiệm đó vào phía `<` — trừ bội exact
tại điểm, việc này đổi `P(s_min < 2)` tại 12x3 từ `0,1729` (sai,
gồm nguyên tử tại 2) thành `0,1170`.

## Cấu trúc

- `subgauss/model.py` — census Gram DP, đa thức đặc trưng/Sturm,
  đuôi exact, kappa exact (bracket + resultant), mô-men, lưới dấu,
  mô hình phụ thuộc/bất đẳng hướng.
- `tests/test_model.py` — 22 test đối chiếu brute-force, công thức
  đóng và giá trị census đã biết.
- `benchmarks/benchmark.py` — 10 bảng exact.

## English summary

Exact small-scale census of extreme singular values of random
matrices with centred unit-variance discrete entries (Rademacher,
sparse, three-point, skewed), inspired by the abstract of
arXiv:2612.40048 on sharp sub-Gaussian tail bounds. Dynamic
programming over distinct Gram matrices with exact integer counts,
eigenvalues via exact characteristic polynomials and Sturm sequences,
condition numbers decided exactly by bisection brackets plus a
resultant test. Findings: Rademacher upper tails sit orders of
magnitude below the K=1 edge at n=3; the lower tail has a plateau
equal to the singularity probability; kurtosis orders tail fatness
at fixed variance; the condition number has an atom at exactly 2
and is non-monotone in m at small sizes; sign nets always capture
at least 3/4 of lambda_max for n=3; row dependence and column
scaling destroy the isotropic picture. Standard library only.

MIT License.
