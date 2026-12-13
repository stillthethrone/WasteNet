# WasteNet: Ứng dụng CNN trong phân loại rác

Đề tài so sánh có kiểm soát giữa ResNet-18 (baseline) và các biến thể CNN cải tiến có attention, **đều train
từ đầu** trên Waste-30 Clean (30 lớp). Kết quả được quy về 3 nhóm rác theo khoản 1 Điều 75 Luật Bảo vệ môi
trường 2020. Mỗi lần chạy chỉ đổi một yếu tố, để biết chính xác cải tiến nào có tác dụng.

| lần chạy | thay đổi so với lần trước | tham số | GMACs |
|---|---|---|---|
| P | CNN thuần 18 lớp, **không** nối tắt | 11,02 M | 1,79 |
| **A** | ResNet-18 chuẩn (baseline; trùng khớp torchvision) | 11,19 M | 1,81 |
| B1 | A + stem 3 conv 3×3 | 11,21 M | 2,05 |
| B | B1 + SiLU | 11,21 M | 2,05 |
| C | B + Squeeze-and-Excitation | 11,30 M | 2,05 |
| D | B + CBAM | 11,30 M | 2,05 |
| E | ResNet-18 **pretrained** ImageNet, fine-tune (tham chiếu, không so trực tiếp) | 11,19 M | 1,81 |

(`python tools/benchmark.py --configs configs/runs/*.yaml`; MACs chỉ đếm conv và linear.)

## Cấu trúc

```
WasteNet/
├── configs/            base.yaml + runs/{P,A,B1,B,C,D,E,smoke}.yaml (kế thừa base, ghi đè bằng --set)
├── data/
│   ├── README.md       data card: nguồn, giấy phép, kết quả kiểm tra, chính sách chia
│   ├── raw/            dữ liệu gốc (không đưa vào git)
│   └── splits/         split.csv (cố định, có MD5), dup_links.csv, cross_label_review.csv (cặp khác nhãn đã
│                       xem tay), SPLIT.md, split_summary.json
├── src/wastenet/
│   ├── classes.py      30 lớp (thứ tự cố định) + ánh xạ 3 nhóm rác Việt Nam
│   ├── resources/      waste_groups_vn.json (căn cứ pháp lý, lớp dễ nhầm)
│   ├── data/           io (đọc ảnh thống nhất), transforms, dataset, dedup (ảnh trùng), splits
│   ├── models/         WasteNet (P/A/B1/B/C/D) + torchvision ResNet-18 (E)
│   ├── engine/         train (AMP, warmup + cosine, resume), evaluate, optim
│   ├── metrics.py      accuracy, macro-F1, theo lớp/miền/nhóm, top-k, ECE, temperature scaling
│   ├── stats.py        McNemar, bootstrap ghép cặp theo cụm
│   ├── gradcam.py      Grad-CAM
│   └── inference.py    Predictor cho demo
├── tools/              audit_data, make_splits, train, evaluate, compare, benchmark, gradcam
├── app/app.py          demo Gradio
├── notebooks/          kaggle_train.ipynb
├── reports/            data_audit/ (báo cáo kiểm tra dữ liệu), kết quả so sánh
└── tests/              pytest (model, dữ liệu, chia tập, metrics, thống kê, train→đánh giá)
```

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # thêm ".[app]" nếu chạy demo
make test                        # 49 test, khoảng 10 giây trên CPU
```

Dữ liệu: xem [data/README.md](data/README.md). `data/splits/split.csv` đã có sẵn trong repo; **không cần chạy
lại** bước kiểm tra và chia dữ liệu.

## Quy trình thí nghiệm

1. **Chọn learning rate trên A, chỉ dùng val.** Thử 3 giá trị, 1 seed:
   ```bash
   for lr in 3e-4 1e-3 3e-3; do
     python tools/train.py --config configs/runs/A.yaml --seed 0 --set optim.lr=$lr --tag lr$lr
   done
   ```
   Chọn giá trị có `best_val_macro_f1` cao nhất, ghi vào `optim.lr` trong `configs/base.yaml`, và giữ nguyên
   cho P, B1, B, C, D (E có lr riêng vì là fine-tune).
2. **Train mọi lần chạy với 3 seed** (0, 1, 2), trên Kaggle dùng `notebooks/kaggle_train.ipynb`:
   ```bash
   python tools/train.py --config configs/runs/D.yaml --seed 1
   ```
   Kết quả nằm ở `outputs/<run>/seed<k>/`: `best.pt`, `last.pt`, `history.csv`, `config.yaml`, `env.json`,
   `calibration.json`, `eval/val_*`. Bị ngắt giữa chừng thì chạy lại với `--resume`; train từ chối tiếp tục
   nếu cấu hình khác với lần chạy đang có trong thư mục (cấu hình mới cần `--tag` hoặc `--out` riêng).
3. **Phân tích trên val** (đánh giá lại, Grad-CAM, ma trận nhầm lẫn). Mọi quyết định chốt ở bước này.
4. **Đánh giá test đúng một lần**, khi đã chốt hết:
   ```bash
   python tools/evaluate.py --split test --data-root data/raw/waste30-clean --run outputs/*/seed*
   ```
   Lần thứ hai sẽ bị từ chối (cần `--force`). Mọi lần đánh giá đều ghi vào `eval_log.jsonl`. `--data-root` cần
   cho lần chạy train trên Kaggle, vì `config.yaml` của chúng ghi đường dẫn ảnh trên Kaggle.
5. **So sánh và báo cáo:**
   ```bash
   python tools/compare.py --runs outputs/{P,A,B1,B,C,D,E} --baseline A --split test
   python tools/compare.py --runs outputs/{B,C} --baseline B --split test     # riêng tác dụng của SE (C = B + SE)
   python tools/benchmark.py --configs configs/runs/{P,A,B1,B,C,D,E}.yaml --device cpu --threads 4
   python tools/gradcam.py --runs outputs/A/seed0 outputs/D/seed0 --split test --only-wrong \
     --data-root data/raw/waste30-clean
   ```
   `compare.py` ghi `reports/compare_<split>_vs_<baseline>.md` (kèm hai file CSV) và báo cáo:
   * mean ± std qua 3 seed;
   * McNemar và bootstrap ghép cặp theo cụm ảnh trùng (hiệu macro-F1, khoảng tin cậy 95%) so với baseline, cho
     từng seed và cho ensemble 3 seed. So với A là hiệu cộng dồn (stem, SiLU, attention); muốn biết riêng SE
     giúp bao nhiêu thì so C với B, vì C = B + SE;
   * p-value đã hiệu chỉnh Holm cho các so sánh ensemble.
6. **Demo:** `python app/app.py --run outputs/D/seed0`. Demo hiển thị top-5 lớp, nhóm rác theo luật kèm ghi
   chú, cảnh báo khi xác suất (đã hiệu chỉnh nhiệt độ) dưới ngưỡng, và Grad-CAM.

## Nguyên tắc để kết quả đáng tin

* **Một cách chia dữ liệu duy nhất.** Chia theo cụm ảnh trùng; MD5 được kiểm tra mỗi lần chạy.
* **Không nhìn tập test** trước bước 4. Mọi lựa chọn (lr, epoch tốt nhất, ngưỡng) đều dựa trên val.
* **So sánh công bằng.** Cùng pipeline, cùng tiền xử lý (mean/std ImageNet cho mọi model), cùng số epoch, cùng
  siêu tham số. Chỉ đổi đúng một yếu tố mỗi lần chạy.
* **Ghi lại đủ để tái lập:** config đã ghép, môi trường (phiên bản, GPU, git commit), seed, MD5 dữ liệu.
* **Báo cáo độ không chắc chắn.** Dùng 3 seed, khoảng tin cậy và kiểm định. Ưu tiên macro-F1 vì lớp không cân
  bằng.

## Lệnh tắt (`make help`)

`make test`, `make lint`, `make audit`, `make splits`, `make smoke`, `make train RUN=A SEED=0`,
`make eval-val RUN=A`, `make benchmark`.

## Tài liệu tham khảo chính

* He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
* He et al., *Bag of Tricks for Image Classification with CNNs*, CVPR 2019 (stem ResNet-C).
* Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018. Woo et al., *CBAM*, ECCV 2018.
* Ramachandran et al., *Searching for Activation Functions*, 2017 (SiLU/Swish).
* Selvaraju et al., *Grad-CAM*, ICCV 2017. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
* Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, 1998.
* Barz & Denzler, *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*, J. Imaging 2020.
* Luật Bảo vệ môi trường 2020 (72/2020/QH14), khoản 1 Điều 75; hướng dẫn kỹ thuật kèm Công văn
  9368/BTNMT-KSONMT (2023).
