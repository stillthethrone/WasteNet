"""Danh sách lớp, miền dữ liệu và bảng ánh xạ nhóm rác theo quy định Việt Nam.

Thứ tự lớp được cố định ở đây (không suy ra từ thư mục) để chỉ số nhãn không bao giờ đổi.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

CLASSES: tuple[str, ...] = (
    "aerosol_cans",
    "aluminum_food_cans",
    "aluminum_soda_cans",
    "cardboard_boxes",
    "cardboard_packaging",
    "clothing",
    "coffee_grounds",
    "disposable_plastic_cutlery",
    "eggshells",
    "food_waste",
    "glass_beverage_bottles",
    "glass_cosmetic_containers",
    "glass_food_jars",
    "magazines",
    "newspaper",
    "office_paper",
    "paper_cups",
    "plastic_cup_lids",
    "plastic_detergent_bottles",
    "plastic_food_containers",
    "plastic_shopping_bags",
    "plastic_soda_bottles",
    "plastic_straws",
    "plastic_trash_bags",
    "plastic_water_bottles",
    "shoes",
    "steel_food_cans",
    "styrofoam_cups",
    "styrofoam_food_containers",
    "tea_bags",
)
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# Miền "core" (ảnh gốc alistairking còn lại sau làm sạch) được phép vào val/test.
CORE_DOMAINS: tuple[str, ...] = ("default", "real_world")
# Miền bổ sung chỉ dùng để train (split_policy = train_only).
EXTRA_DOMAINS: tuple[str, ...] = ("external", "stylized", "worn", "restored")
ALL_DOMAINS: tuple[str, ...] = CORE_DOMAINS + EXTRA_DOMAINS


@lru_cache(maxsize=1)
def load_vn_groups() -> dict:
    """Bảng ánh xạ 30 lớp sang 3 nhóm chất thải rắn sinh hoạt (Luật BVMT 2020, khoản 1 Điều 75)."""
    text = resources.files("wastenet").joinpath("resources/waste_groups_vn.json").read_text("utf-8")
    return json.loads(text)


def class_to_group() -> dict[str, int]:
    """Lớp -> mã nhóm (1, 2, 3) mặc định dùng cho chỉ số "accuracy theo nhóm"."""
    return {c: int(v["group"]) for c, v in load_vn_groups()["classes"].items()}
