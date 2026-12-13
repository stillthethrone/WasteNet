# Lệnh tắt cho các bước thường dùng. Ví dụ: make train RUN=D SEED=1
PY ?= python
RUN ?= A
SEED ?= 0
DATA ?= data/raw/waste30-clean

.PHONY: help test lint audit splits smoke train eval-val benchmark

help:
	@echo "make test       - chạy pytest"
	@echo "make lint       - ruff"
	@echo "make audit      - kiểm tra dữ liệu, ghi reports/data_audit/ và data/splits/dup_links.csv"
	@echo "make splits     - tạo data/splits/split.csv"
	@echo "make smoke      - chạy thử train vài bước trên dữ liệu thật"
	@echo "make train      - train RUN=<P|A|B1|B|C|D|E> SEED=<k>"
	@echo "make eval-val   - đánh giá mọi seed của RUN trên val"
	@echo "make benchmark  - tham số, MACs, độ trễ của mọi lần chạy"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tools tests app

audit:
	$(PY) -I tools/audit_data.py --root $(DATA) --out reports/data_audit

splits:
	$(PY) -I tools/make_splits.py --root $(DATA)

smoke:
	$(PY) tools/train.py --config configs/runs/smoke.yaml --max-steps 3 --out outputs/smoke

train:
	$(PY) tools/train.py --config configs/runs/$(RUN).yaml --seed $(SEED)

eval-val:
	$(PY) tools/evaluate.py --split val --data-root $(DATA) --run outputs/$(RUN)/seed*

benchmark:
	$(PY) tools/benchmark.py --configs configs/runs/P.yaml configs/runs/A.yaml configs/runs/B1.yaml \
		configs/runs/B.yaml configs/runs/C.yaml configs/runs/D.yaml configs/runs/E.yaml --device cpu --threads 4
