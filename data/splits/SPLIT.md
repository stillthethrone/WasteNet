# Chia dữ liệu train/val/test

Sinh bởi `tools/make_splits.py` (seed 42, tỉ lệ [0.7, 0.15, 0.15]). split.csv MD5 `e6929ebdc5e259e9f62e1c4a550d1c2c`; manifest MD5 `46d5bd5439ab579a5ec8af4735aa52d9`; dup_links MD5 `74bd7a0eb6a1077699711ad04e00ce95`.

| tập | số ảnh |
|---|---|
| train | 8055 |
| val | 1176 |
| test | 1169 |
| excluded | 48 |

Ảnh bị loại: label_conflict: 35, near_duplicate_of_eval: 13.
Cụm ảnh trùng (>= 2 ảnh): 426.
Cặp nghi trùng nhưng không đủ bằng chứng để nối, nằm ở hai tập khác nhau: 45 (xem `residual_pairs.csv`).

## Ảnh core (default + real_world) theo lớp, và ảnh train-only đưa vào train

| lớp | train | val | test | % test | train-only |
|---|---|---|---|---|---|
| aerosol_cans | 192 | 41 | 41 | 15.0 | 83 |
| aluminum_food_cans | 109 | 23 | 23 | 14.8 | 86 |
| aluminum_soda_cans | 237 | 50 | 50 | 14.8 | 60 |
| cardboard_boxes | 144 | 30 | 30 | 14.7 | 125 |
| cardboard_packaging | 133 | 28 | 28 | 14.8 | 143 |
| clothing | 61 | 12 | 12 | 14.1 | 480 |
| coffee_grounds | 188 | 40 | 39 | 14.6 | 27 |
| disposable_plastic_cutlery | 223 | 47 | 47 | 14.8 | 12 |
| eggshells | 214 | 45 | 45 | 14.8 | 29 |
| food_waste | 171 | 36 | 35 | 14.5 | 112 |
| glass_beverage_bottles | 214 | 45 | 44 | 14.5 | 28 |
| glass_cosmetic_containers | 203 | 43 | 43 | 14.9 | 32 |
| glass_food_jars | 222 | 47 | 47 | 14.9 | 8 |
| magazines | 244 | 51 | 51 | 14.7 | 40 |
| newspaper | 161 | 33 | 33 | 14.5 | 211 |
| office_paper | 121 | 26 | 25 | 14.5 | 172 |
| paper_cups | 203 | 43 | 43 | 14.9 | 90 |
| plastic_cup_lids | 205 | 43 | 43 | 14.8 | 46 |
| plastic_detergent_bottles | 217 | 46 | 46 | 14.9 | 64 |
| plastic_food_containers | 186 | 39 | 39 | 14.8 | 137 |
| plastic_shopping_bags | 190 | 41 | 40 | 14.8 | 48 |
| plastic_soda_bottles | 149 | 31 | 30 | 14.3 | 62 |
| plastic_straws | 207 | 44 | 44 | 14.9 | 20 |
| plastic_trash_bags | 181 | 37 | 37 | 14.5 | 54 |
| plastic_water_bottles | 225 | 47 | 47 | 14.7 | 53 |
| shoes | 298 | 64 | 63 | 14.8 | 47 |
| steel_food_cans | 114 | 24 | 24 | 14.8 | 79 |
| styrofoam_cups | 178 | 37 | 37 | 14.7 | 37 |
| styrofoam_food_containers | 177 | 37 | 37 | 14.7 | 71 |
| tea_bags | 220 | 46 | 46 | 14.7 | 12 |
| **tổng** | 5587 | 1176 | 1169 | 14.7 | 2468 |
