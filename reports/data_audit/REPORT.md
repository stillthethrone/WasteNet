# Báo cáo kiểm tra dữ liệu Waste-30 Clean

Sinh tự động bởi `tools/audit_data.py`. manifest.csv MD5: `46d5bd5439ab579a5ec8af4735aa52d9`. Tổng 10448 ảnh.

## 1. Kết quả các phép kiểm tra

| level | check | message |
|---|---|---|
| WARN | group_id_singleton | group_id của dataset là duy nhất cho từng ảnh, nên không gom được ảnh gần trùng nào; chia dữ liệu phải dùng cụm trùng của dup_links.csv |
| WARN | near_duplicates | 755 cặp trùng/gần trùng (1049 ảnh, 426 cụm) mà group_id không gom; 166 cụm vắt qua default và real_world |
| WARN | extra_leak | 34 cụm nối ảnh train-only với ảnh core (ảnh train-only phải bỏ nếu ảnh core cùng cụm vào val/test) |
| WARN | label_conflict | 21 cặp khớp điểm ảnh (cùng một ảnh gốc) nhưng khác nhãn |
| INFO | columns | Cột không có trong README: ['root'] (giá trị: root=['package']) |
| INFO | relabel | 67 ảnh có nhãn khác thư mục gốc (đã đổi nhãn) |
| INFO | group_size | 10448 nhóm; kích thước: 1 ảnh: 10448 nhóm |
| INFO | group_domain | 0 nhóm trải trên nhiều miền |
| INFO | group_mix | 0 nhóm có cả ảnh core lẫn ảnh train-only (nếu nhóm rơi vào val/test thì ảnh train-only của nhóm phải bỏ) |
| INFO | alpha | 0 ảnh có kênh trong suốt, 0 ảnh có >1% điểm ảnh trong suốt (loader ghép lên nền trắng) |
| INFO | flat | 9 ảnh gần như trơn (độ lệch chuẩn mức xám < 8), xem `sheets/flat.png` |
| INFO | label_probe | 25 ảnh có nhãn đáng ngờ (p(nhãn) < 0,05 và model tự tin > 0,7 vào lớp khác); cần xem tay, không tự động sửa |
| OK | unique_path | 0 đường dẫn lặp lại |
| OK | label_set | Đủ và đúng 30 lớp |
| OK | domain_set | 6 miền hợp lệ |
| OK | split_policy | 0 dòng có split_policy không khớp miền (core phải là any, còn lại train_only) |
| OK | files_exist | 0 file trong manifest không có trên đĩa |
| OK | orphans | 0 ảnh trên đĩa không có trong manifest |
| OK | domain_folder | 0 ảnh core có miền khác thư mục default/real_world |
| OK | group_label | 0 nhóm ảnh trùng chứa nhiều nhãn khác nhau |
| OK | license | 0 ảnh ngoài alistairking thiếu license_note |
| OK | class_counts | Số ảnh theo lớp × miền khớp report/class_counts.csv |
| OK | decode | 0 ảnh không đọc được |
| OK | magic | 0 file đuôi .png nhưng nội dung không phải PNG |
| OK | n_frames | 0 ảnh động nhiều khung |
| OK | exif_orientation | 0 ảnh có EXIF xoay |
| OK | small | 0 ảnh có cạnh ngắn < 128 px |
| OK | dup_bytes | 0 ảnh trong 0 cụm trùng hệt; 0 cụm nằm ở nhiều group_id (có thể rò rỉ) |
| OK | dup_pixels | 0 ảnh trong 0 cụm trùng hệt; 0 cụm nằm ở nhiều group_id (có thể rò rỉ) |

## 2. Ảnh

Định dạng: [('PNG', 10448)]. Chế độ màu: [('RGB', 10448)].

| (rộng, cao) | số ảnh |
|---|---|
| (256, 256) | 10448 |

## 3. Ảnh trùng và gần trùng

Quy tắc nối hai ảnh: **cùng ảnh gốc: (cos >= 0.8, NCC >= 0.92 và NCC - nền >= 0.08) hoặc (cos >= 0.85 và NCC >= 0.97); rất giống nhau: (cos >= 0.92 và cos - nền >= 0.06) hoặc cos >= 0.97. cos = cosine đặc trưng ResNet-50, NCC = khớp điểm ảnh, đều xét ảnh lật ngang**. Cặp ứng viên: pHash <= 10 (gồm ảnh lật) và 15 láng giềng gần nhất theo cosine ResNet-50 (>= 0.8). Ảnh nối với nhau, trực tiếp hoặc qua ảnh khác, tạo thành một cụm; khi chia dữ liệu, cả cụm phải nằm chung một tập. Ngưỡng được chọn bằng cách xem ảnh ghép các cặp sát ngưỡng (giải thích chi tiết trong `src/wastenet/data/dedup.py`).

| chỉ số | giá trị |
|---|---|
| cặp nối | 755 |
|   - nối nhờ khớp điểm ảnh (NCC) | 588 |
|     trong đó CNN một mình sẽ bỏ sót | 380 |
|   - chỉ nhờ CNN (rất giống về nội dung) | 167 |
| ảnh nằm trong cụm trùng | 1049 |
| số cụm (>= 2 ảnh) | 426 |
| ảnh không độc lập (= ảnh trong cụm - số cụm) | 623 |
| cụm lớn nhất | 17 |
| cụm >= 10 ảnh | 5 |
| cụm có cả default và real_world | 166 |
| cụm nối ảnh core với ảnh train-only | 34 |
| cụm chứa nhiều nhãn | 23 |

| bằng chứng | cặp nối | core-core | core-extra | extra-extra | khác nhãn |
|---|---|---|---|---|---|
| khớp điểm ảnh (NCC) | 588 | 539 | 41 | 8 | 21 |
| chỉ CNN | 167 | 135 | 3 | 29 | 8 |

Ảnh ghép để kiểm tra ngưỡng: `sheets/dup_links_pixel_borderline.png`, `sheets/dup_links_content_borderline.png`, `sheets/dup_links_pixel_lowcos.png`, `sheets/dup_nonlinks_ncc.png`, `sheets/dup_nonlinks_cos.png`, `sheets/dup_clusters_largest.png`, `sheets/label_conflicts.png`. Danh sách: `dup_links.csv`, `dup_clusters.csv`, `label_conflicts.csv`, `pair_candidates.csv`.

## 4. Linear probe kiểm tra nhãn

Độ chính xác out-of-fold (GroupKFold 5 phần theo cụm trùng): {'all': 0.8258, 'default': 0.8481, 'external': 0.7807, 'real_world': 0.8198, 'restored': 0.9062, 'stylized': 0.7843, 'worn': 1.0}. Đây chỉ là công cụ soát nhãn dùng đặc trưng pretrained, không phải kết quả của đề tài.

Ảnh nhãn đáng ngờ: `sheets/label_suspects.png`, danh sách `label_suspects.csv`.

## 5. Phân bố lớp và cỡ tập dự kiến (ước tính 70/15/15 theo lớp × miền, trước khi gom cụm)

| label | core_default | core_real_world | core_total | extras_train_only | train_est | val_est | test_est | test_real_world_est |
|---|---|---|---|---|---|---|---|---|
| clothing | 62 | 23 | 85 | 480 | 539 | 12 | 14 | 4 |
| aluminum_food_cans | 97 | 63 | 160 | 88 | 200 | 24 | 24 | 10 |
| steel_food_cans | 81 | 86 | 167 | 79 | 196 | 25 | 25 | 13 |
| office_paper | 118 | 54 | 172 | 174 | 295 | 26 | 25 | 8 |
| cardboard_packaging | 77 | 115 | 192 | 143 | 277 | 29 | 29 | 18 |
| cardboard_boxes | 97 | 110 | 207 | 125 | 270 | 31 | 31 | 17 |
| plastic_soda_bottles | 121 | 92 | 213 | 62 | 211 | 32 | 32 | 14 |
| newspaper | 149 | 78 | 227 | 213 | 372 | 34 | 34 | 11 |
| food_waste | 119 | 123 | 242 | 112 | 281 | 36 | 37 | 19 |
| styrofoam_food_containers | 110 | 142 | 252 | 72 | 248 | 37 | 39 | 22 |
| plastic_trash_bags | 111 | 144 | 255 | 54 | 233 | 39 | 37 | 21 |
| styrofoam_cups | 125 | 131 | 256 | 37 | 217 | 39 | 37 | 19 |
| plastic_food_containers | 135 | 129 | 264 | 137 | 321 | 39 | 41 | 20 |
| coffee_grounds | 135 | 132 | 267 | 28 | 214 | 40 | 41 | 20 |
| plastic_shopping_bags | 125 | 146 | 271 | 48 | 238 | 41 | 40 | 22 |
| aerosol_cans | 140 | 134 | 274 | 83 | 275 | 41 | 41 | 20 |
| glass_cosmetic_containers | 156 | 133 | 289 | 32 | 234 | 43 | 44 | 20 |
| paper_cups | 135 | 155 | 290 | 91 | 293 | 43 | 45 | 24 |
| plastic_cup_lids | 140 | 151 | 291 | 46 | 250 | 44 | 43 | 22 |
| plastic_straws | 154 | 141 | 295 | 20 | 227 | 44 | 44 | 21 |
| eggshells | 155 | 149 | 304 | 33 | 245 | 45 | 47 | 23 |
| glass_beverage_bottles | 146 | 160 | 306 | 28 | 242 | 46 | 46 | 24 |
| plastic_detergent_bottles | 163 | 146 | 309 | 64 | 280 | 46 | 47 | 22 |
| tea_bags | 158 | 154 | 312 | 12 | 231 | 47 | 46 | 23 |
| disposable_plastic_cutlery | 160 | 157 | 317 | 12 | 234 | 48 | 47 | 23 |
| glass_food_jars | 164 | 154 | 318 | 8 | 231 | 48 | 47 | 23 |
| plastic_water_bottles | 159 | 163 | 322 | 54 | 279 | 48 | 49 | 25 |
| aluminum_soda_cans | 170 | 168 | 338 | 60 | 297 | 51 | 50 | 25 |
| magazines | 168 | 178 | 346 | 40 | 283 | 52 | 51 | 26 |
| shoes | 245 | 180 | 425 | 47 | 345 | 64 | 63 | 27 |

## 6. Đổi nhãn

| (thư mục gốc, nhãn mới) | số ảnh |
|---|---|
| ('aluminum_food_cans', 'aluminum_soda_cans') | 25 |
| ('plastic_soda_bottles', 'glass_beverage_bottles') | 7 |
| ('plastic_cup_lids', 'paper_cups') | 5 |
| ('plastic_soda_bottles', 'plastic_water_bottles') | 4 |
| ('styrofoam_cups', 'plastic_cup_lids') | 3 |
| ('magazines', 'newspaper') | 2 |
| ('paper_cups', 'plastic_cup_lids') | 2 |
| ('paper_cups', 'styrofoam_cups') | 2 |
| ('plastic_food_containers', 'styrofoam_food_containers') | 2 |
| ('styrofoam_food_containers', 'plastic_food_containers') | 2 |
| ('aerosol_cans', 'aluminum_soda_cans') | 1 |
| ('glass_cosmetic_containers', 'plastic_food_containers') | 1 |
| ('glass_food_jars', 'plastic_food_containers') | 1 |
| ('plastic_cup_lids', 'plastic_food_containers') | 1 |
| ('plastic_cup_lids', 'styrofoam_cups') | 1 |
| ('plastic_food_containers', 'glass_food_jars') | 1 |
| ('plastic_shopping_bags', 'plastic_trash_bags') | 1 |
| ('plastic_soda_bottles', 'aluminum_soda_cans') | 1 |
| ('plastic_trash_bags', 'plastic_shopping_bags') | 1 |
| ('styrofoam_cups', 'paper_cups') | 1 |
| ('styrofoam_cups', 'styrofoam_food_containers') | 1 |
| ('styrofoam_food_containers', 'paper_cups') | 1 |
| ('styrofoam_food_containers', 'disposable_plastic_cutlery') | 1 |

Ảnh ghép theo lớp: `sheets/classes/<lớp>.png`.