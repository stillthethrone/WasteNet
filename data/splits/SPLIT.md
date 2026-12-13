# Chia dữ liệu train/val/test

Sinh bởi `tools/make_splits.py` (seed 42, tỉ lệ [0.7, 0.15, 0.15]). split.csv MD5 `e7eacc2d85995dc78eccf056a0f49476`; manifest MD5 `46d5bd5439ab579a5ec8af4735aa52d9`; dup_links MD5 `5144ca61837083aff3f4df0fff2dd573`; cross_label_review MD5 `bbbbbab7ac53bf1839edf27c34249eb8`.

| tập | số ảnh |
|---|---|
| train | 8048 |
| val | 1178 |
| test | 1170 |
| excluded | 52 |

Ảnh bị loại: label_conflict: 42, near_duplicate_of_eval: 10.
Cụm ảnh trùng (>= 2 ảnh): 494.
Cặp nối khác nhãn: 52 (xem tay: 23 conflict, 29 ok; chưa xem hoặc nhãn đã đổi: 0; dòng review không còn dùng: 0). Kết luận ở `cross_label_review.csv`.
Cặp nghi trùng nhưng không đủ bằng chứng để nối, nằm ở hai tập khác nhau: 72 (xem `residual_pairs.csv`).

## Ảnh core (default + real_world) theo lớp, và ảnh train-only đưa vào train

| lớp | train | val | test | % test | train-only |
|---|---|---|---|---|---|
| aerosol_cans | 192 | 41 | 41 | 15.0 | 83 |
| aluminum_food_cans | 108 | 23 | 23 | 14.9 | 86 |
| aluminum_soda_cans | 237 | 50 | 50 | 14.8 | 60 |
| cardboard_boxes | 143 | 30 | 30 | 14.8 | 123 |
| cardboard_packaging | 132 | 28 | 28 | 14.9 | 141 |
| clothing | 61 | 12 | 12 | 14.1 | 480 |
| coffee_grounds | 188 | 40 | 39 | 14.6 | 28 |
| disposable_plastic_cutlery | 223 | 47 | 47 | 14.8 | 12 |
| eggshells | 214 | 45 | 45 | 14.8 | 32 |
| food_waste | 171 | 36 | 35 | 14.5 | 111 |
| glass_beverage_bottles | 214 | 46 | 46 | 15.0 | 28 |
| glass_cosmetic_containers | 203 | 43 | 43 | 14.9 | 32 |
| glass_food_jars | 224 | 47 | 47 | 14.8 | 8 |
| magazines | 244 | 51 | 51 | 14.7 | 40 |
| newspaper | 161 | 33 | 33 | 14.5 | 211 |
| office_paper | 121 | 26 | 25 | 14.5 | 173 |
| paper_cups | 203 | 43 | 43 | 14.9 | 86 |
| plastic_cup_lids | 204 | 43 | 43 | 14.8 | 44 |
| plastic_detergent_bottles | 217 | 46 | 46 | 14.9 | 64 |
| plastic_food_containers | 186 | 39 | 39 | 14.8 | 136 |
| plastic_shopping_bags | 190 | 41 | 40 | 14.8 | 47 |
| plastic_soda_bottles | 149 | 31 | 30 | 14.3 | 62 |
| plastic_straws | 207 | 44 | 44 | 14.9 | 20 |
| plastic_trash_bags | 181 | 37 | 37 | 14.5 | 53 |
| plastic_water_bottles | 225 | 47 | 47 | 14.7 | 54 |
| shoes | 298 | 64 | 63 | 14.8 | 47 |
| steel_food_cans | 114 | 24 | 23 | 14.3 | 78 |
| styrofoam_cups | 181 | 38 | 37 | 14.5 | 37 |
| styrofoam_food_containers | 178 | 37 | 37 | 14.7 | 71 |
| tea_bags | 220 | 46 | 46 | 14.7 | 12 |
| **tổng** | 5589 | 1178 | 1170 | 14.7 | 2459 |
