# Dữ liệu: Waste-30 Clean

## 1. Nguồn và phiên bản

| mục | giá trị |
|---|---|
| Dataset | Kaggle `cunity/waste30-clean` |
| Ngày tải | 2026-12-12 (qua `kagglehub`) |
| `manifest.csv` MD5 | `46d5bd5439ab579a5ec8af4735aa52d9` |
| Số ảnh | 10.448 ảnh PNG, RGB, 256×256 |
| Số lớp | 30 lớp, giữ nguyên tên lớp của bộ gốc *Recyclable and Household Waste Classification* (alistairking) |
| Miền (domain) | core: `default` 4.075, `real_world` 3.891; train-only: `external` 2.116, `worn` 181, `stylized` 153, `restored` 32 |

Tải về (không cần tài khoản Kaggle với dataset công khai):

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('cunity/waste30-clean'))"
# rồi chuyển thư mục tải được thành data/raw/waste30-clean/ (có manifest.csv ở gốc)
```

Thư mục `data/raw/` không đưa vào git. Mọi thứ ở `data/splits/` được sinh lại được từ dữ liệu gốc (xem mục 5).

## 2. Giấy phép

* Ảnh core (`alistairking/...`, 7.966 ảnh) và ảnh suy ra từ đó (`restored`, `worn`) **không có `license_note`
  trong manifest**: theo điều khoản của dataset gốc trên Kaggle.
* Ảnh `external` có `license_note` riêng từng nguồn, gồm CC0, CC BY 2.0/4.0, CC BY-SA, ODbL, MIT,
  **CC BY-NC-SA 4.0** (`realwaste_balance`, 619 ảnh) và *"original image rights vary"* (`trashbox`, 339 ảnh).
* Vì có nguồn phi thương mại và nguồn chưa rõ quyền, chỉ dùng cho học tập, nghiên cứu. Không phát hành lại ảnh;
  model và báo cáo phải ghi nguồn.

## 3. Kết quả kiểm tra (`tools/audit_data.py`, chi tiết: `reports/data_audit/REPORT.md`)

**Toàn vẹn: đạt.**
* Không thiếu file và không có file thừa.
* Mọi ảnh đều đọc được và đúng định dạng PNG.
* Không có ảnh động, ảnh có EXIF xoay hay ảnh trong suốt.
* Số ảnh theo lớp × miền khớp `report/class_counts.csv`.
* `split_policy` khớp với miền.
* Không có ảnh trùng hệt, kể cả trùng byte lẫn trùng điểm ảnh.

**Các vấn đề tìm thấy và cách xử lý:**

1. **`group_id` không dùng được để gom ảnh trùng.** Mỗi ảnh có một `group_id` riêng (10.448 nhóm, mỗi nhóm
   1 ảnh), trong khi bộ dữ liệu vẫn còn nhiều ảnh gần trùng.
   → Tự gom cụm ảnh trùng (mục 4).
2. **Còn nhiều ảnh gần trùng.** Có 939 cặp nối (1.251 ảnh, 494 cụm, cụm lớn nhất 22 ảnh):
   * 191 cụm vắt qua cả `default` lẫn `real_world`;
   * 47 cụm nối ảnh core với ảnh train-only;
   * 564 cặp chỉ phát hiện được nhờ khớp điểm ảnh, CNN một mình sẽ bỏ sót.

   Dạng hay gặp nhất là cùng một ảnh stock bị cắt khác khung, thêm thanh watermark (alamy, shutterstock,
   dreamstime), thêm viền đen, lật ngang, bị ghép vào ảnh khác (ảnh pin, collage), hoặc là cùng mẫu sản phẩm
   đổi màu.
   → Cả cụm luôn nằm chung một tập.
3. **Cặp ảnh trùng mang hai nhãn khác nhau.** Có 52 cặp nối như vậy (44 nhờ khớp điểm ảnh, 8 chỉ nhờ CNN).
   Không tự quyết được, vì khớp điểm ảnh trên sản phẩm trơn (cốc trắng, lọ thủy tinh) vẫn cao giữa hai ảnh
   khác nhau, nên từng cặp được xem tay; kết luận ở `data/splits/cross_label_review.csv`:
   * 23 cặp là cùng một ảnh mang hai nhãn (`conflict`), ví dụ lon vừa là `aluminum_food_cans` vừa là
     `steel_food_cans`, hộp vừa là `cardboard_boxes` vừa là `cardboard_packaging`.
     → 42 ảnh liên quan bị loại khỏi mọi tập (`reason = label_conflict`).
   * 29 cặp là hai vật thể khác nhau chỉ trông giống nhau (`ok`), ví dụ cốc giấy và cốc xốp, chai và lọ thủy
     tinh. → Giữ cả hai (vẫn chung cụm).

   Cặp khác nhãn chưa được xem, hoặc có nhãn đã đổi so với lúc xem, bị loại cho chắc
   (`reason = label_conflict_unreviewed`).
4. **Nhãn đáng ngờ.** Linear probe trên đặc trưng ResNet-50 ImageNet (out-of-fold, accuracy 0,824) gắn cờ
   21 ảnh, danh sách ở `reports/data_audit/label_suspects.csv`. Ví dụ:
   * ảnh bìa sách *Clothing of the World* mang nhãn `clothing`;
   * chồng cốc giấy kraft đựng súp có nắp mang nhãn `plastic_cup_lids`.

   → **Không tự sửa nhãn.** Giữ nguyên để kết quả so sánh được với bộ gốc, và ghi lại như một giới hạn.
5. **67 ảnh đã được đổi nhãn so với thư mục gốc.** Nhiều nhất là `aluminum_food_cans → aluminum_soda_cans`
   (25 ảnh). Dùng nhãn trong manifest.
6. **Mất cân bằng lớp ở phần core.** `clothing` chỉ có 85 ảnh core (val/test mỗi tập 12 ảnh). Lớp này dựa vào
   480 ảnh train-only. Tiếp theo là `aluminum_food_cans` (155) và `steel_food_cans` (162).
   → Báo cáo macro-F1 và khoảng tin cậy bootstrap, không chỉ accuracy.
7. **Watermark và viền.** Thanh watermark của trang ảnh stock xuất hiện ở cả `default` lẫn `real_world` và có
   thể thành "đường tắt" cho model. Cần kiểm tra bằng Grad-CAM.
8. **RealWaste đã nằm trong ảnh train-only** (`realwaste_balance` 619 ảnh, `realwaste` 127 ảnh), nên không
   dùng RealWaste làm tập test ngoài được.
9. **9 ảnh gần như trơn** (độ lệch chuẩn mức xám < 8). Đã xem, đều là ảnh sản phẩm trắng trên nền trắng hợp lệ,
   nên giữ lại.
10. **131 ảnh `external` có ICC profile nhúng** (Display P3, Adobe RGB, ...). Loader bỏ qua profile và coi mọi
    ảnh là sRGB, nên các ảnh này lệch màu nhẹ. Đây đều là ảnh train-only, nên không ảnh hưởng val/test.

## 4. Gom cụm ảnh trùng (`src/wastenet/data/dedup.py`)

Mọi cặp ứng viên đều được khớp điểm ảnh (125.256 cặp: pHash ≤ 10, hoặc nằm trong 15 láng giềng CNN gần nhất),
không đặt mức sàn cosine: ảnh ghép (ảnh pin, collage) có cosine với ảnh gốc thấp tới 0,43, và mức sàn 0,80
trước đây đã bỏ sót các bản sao loại này. Hai ảnh được nối nếu thuộc một trong hai trường hợp:
* **Cùng ảnh gốc.** Khớp điểm ảnh NCC ≥ 0,92 và nổi bật so với "nền" ít nhất 0,08. Với cặp có cosine < 0,70
  (nội dung tổng thể đã khác nhiều) mà pHash > 8, mức nổi bật phải từ 0,30. Hoặc NCC ≥ 0,97 với cosine ≥ 0,85.
* **Rất giống nhau.** Cosine đặc trưng ResNet-50 ≥ 0,92 và hơn nền ít nhất 0,06, hoặc cosine ≥ 0,97.

Cách tính các thành phần:
* **NCC**: lấy vùng giữa của ảnh này dò trên ảnh kia ở tỉ lệ 0,6–2×, có co giãn lệch trục và lật ngang, trên
  ảnh đã lọc dải tần.
* **Nền của một ảnh**: cosine tới láng giềng thứ 10, và trung vị NCC tới các láng giềng hạng 9–11.

Lý do phải chuẩn hoá theo nền: ảnh sản phẩm trơn (cốc xốp trắng, lọ thủy tinh) giống nhau theo cả hai độ đo
dù là ảnh khác nhau. Nếu dùng ngưỡng tuyệt đối, chúng bị nối thành chuỗi cụm 40–89 ảnh. Mọi ngưỡng đều được
chọn bằng cách xem ảnh ghép các cặp sát ngưỡng (`reports/data_audit/sheets/`).

**Giới hạn đã biết:** vẫn còn 72 cặp nghi trùng nằm ở hai tập khác nhau (`data/splits/residual_pairs.csv`),
đều là cặp cùng nhãn của sản phẩm trơn (cốc xốp, giày, lọ thủy tinh, hộp carton, cốc giấy), loại ảnh mà không
phương pháp tự động nào phân biệt chắc chắn được.

## 5. Chia dữ liệu (`tools/make_splits.py`, chi tiết: `data/splits/SPLIT.md`)

* **Chỉ ảnh core vào val/test**, chia 70/15/15, phân tầng theo (lớp × miền), giữ nguyên cụm, seed 42. Cụm lớn
  được xếp trước.
* **Ảnh train-only vào train**, trừ 10 ảnh trùng với ảnh val/test (`reason = near_duplicate_of_eval`).
* **Kết quả** (loại 42 ảnh mâu thuẫn nhãn và 10 ảnh trùng với val/test):

| tập | train | val | test | loại |
|---|---|---|---|---|
| số ảnh | 8.048 | 1.178 | 1.170 | 52 |

* Tỉ lệ test theo từng lớp nằm trong khoảng 14,1–15,0%.
* Train, đánh giá và notebook Kaggle đều kiểm tra MD5 của `split.csv` (`e7eacc2d85995dc78eccf056a0f49476`,
  ghi trong `configs/base.yaml`) và từ chối chạy nếu file khác.

Sinh lại toàn bộ:

```bash
make audit    # ~20 phút trên Mac M-series (8 tiến trình, lần đầu lâu hơn vì phải trích đặc trưng ResNet-50)
make splits   # tạo data/splits/split.csv, SPLIT.md, split_summary.json, residual_pairs.csv
```

Nếu audit báo còn cặp khác nhãn chưa xem (`reports/data_audit/cross_label_pairs.csv`, ảnh ghép
`reports/data_audit/sheets/cross_label_pairs.png`), xem từng cặp và ghi kết luận vào
`data/splits/cross_label_review.csv` trước khi chạy `make splits`.

Nếu sinh lại cho ra MD5 khác (đổi dữ liệu hay đổi quy tắc), phải cập nhật `data.split_md5` và train lại
**mọi** lần chạy.
