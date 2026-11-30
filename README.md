# KANMix-TrimEns (KMTE) — Dạy máy tính tìm vị trí trong tòa nhà bằng Wi-Fi

> **Kết quả:** sai số trung bình **7,077 mét** trên 1.111 điểm kiểm tra (official test) của bộ dữ liệu UJIIndoorLoc.
> Nói đơn giản: máy đoán vị trí, trung bình lệch khoảng **7 mét** so với chỗ người dùng đứng thật.

Repo này giải thích mô hình **KANMix-TrimEns (viết tắt KMTE)**, kèm mã huấn luyện, mã chấm điểm và số liệu. Tài liệu viết để người **không biết gì về học máy** vẫn đọc hiểu được.

> **Đọc kỹ trước khi chạy:** repo **không kèm checkpoint** và **không tự chứa hoàn toàn**. Xem mục [4](#4-chạy-lại-trên-máy-của-bạn-cần-đọc) và [6](#6-nói-thật-điều-quan-trọng-nhất) để biết chính xác cái gì chạy được, cái gì không.

---

## 1. Bài toán này là gì? (không cần biết lập trình)

Hãy tưởng tượng bạn đang ở trong một trung tâm thương mại lớn. Điện thoại **không bắt được GPS** vì đang ở trong nhà. Nhưng điện thoại vẫn "nghe" được rất nhiều **cục phát Wi-Fi** gắn trên trần nhà.

- Ở mỗi chỗ đứng, điện thoại nghe mỗi cục Wi-Fi **mạnh yếu khác nhau**. Tập hợp độ mạnh/yếu đó giống như một **"dấu vân tay"** của chỗ đứng.
- Ta ghi lại: "dấu vân tay này là ở chỗ A", "dấu vân tay kia là ở chỗ B"…
- Sau đó đưa một dấu vân tay **mới**, máy tính phải đoán: người này đang đứng ở đâu?

Đó là toàn bộ ý tưởng. Không có phép thuật — chỉ là "nhìn mẫu để đoán".

**"Sai số 7,077 mét" nghĩa là gì?** Có 1.111 điểm kiểm tra. Với mỗi điểm, ta biết vị trí thật. Máy đoán một vị trí. Khoảng cách giữa hai vị trí (tính bằng mét) chính là "sai số". Lấy trung bình 1.111 sai số đó, ta được **7,077 mét**. Giống như bạn chỉ tay "người đó ở cửa phòng này", trong khi thực tế họ đứng cách đó khoảng 7 mét.

---

## 2. Kết quả

### 2.1. Nhìn nhanh

| Cách làm | Sai số trung bình | Trung vị | 90% điểm sai dưới | Đoán đúng trong 5 m |
|---|---:|---:|---:|---:|
| Mô hình gốc ban đầu | 7,469 m | 5,228 m | 15,71 m | 47,70% |
| Phiên bản graph K=4 | 7,393 m | 5,163 m | 15,61 m | 48,51% |
| Phiên bản graph K=8 | 7,383 m | 5,150 m | 15,53 m | 48,78% |
| **KMTE — hội đồng thuần** | **7,099 m** | 5,096 m | 14,89 m | 49,05% |
| **KMTE — đầy đủ (có snap)** | **7,077 m** | 5,053 m | 15,23 m | 49,32% |

- **Trung vị** = "một nửa số điểm có sai số nhỏ hơn con số này".
- **90% điểm sai dưới** = 9/10 điểm có sai số nhỏ hơn con số này (cho biết phần đuôi xấu đến đâu).

### 2.2. Chi tiết từng tòa nhà (KMTE đầy đủ)

| Tòa | Số điểm kiểm tra | Sai số trung bình | Trung vị | 90% điểm sai dưới | Đoán đúng trong 5 m |
|---|---:|---:|---:|---:|---:|
| Tòa 0 | 536 | **5,467 m** | 3,951 m | 11,23 m | 58,6% |
| Tòa 1 | 307 | **8,582 m** | 7,234 m | 16,48 m | 36,5% |
| Tòa 2 | 268 | **8,572 m** | 5,834 m | 17,21 m | 45,5% |

Con số **7,077 m toàn bộ** là trung bình có trọng số theo số điểm thật của từng tòa (536 / 307 / 268), **không phải** trung bình cộng ba con số 5,47 – 8,58 – 8,57.

> Tòa 0 dễ (nhiều tín hiệu, ít điện thoại lạ). Tòa 1 và tòa 2 khó hơn hẳn — đây là nơi cần cải thiện tiếp.

---

## 3. KMTE hoạt động thế nào? (ẩn dụ "hội đồng chuyên gia")

Một mình một mô hình dễ đoán sai. KMTE dùng **một hội đồng khoảng 100 "chuyên gia"** (mỗi chuyên gia là một mạng nơ-ron nhỏ, được dạy hơi khác nhau: khác seed, khác kiến trúc, khác cách tăng cường dữ liệu).

```mermaid
flowchart LR
  A["Điện thoại quét Wi-Fi<br/>520 cục phát"] --> B["Tạo dấu vân tay"]
  B --> C1["Chuyên gia 1"]
  B --> C2["Chuyên gia 2"]
  B --> C3["… khoảng 100 chuyên gia"]
  C1 --> D["Bỏ 3 ý kiến cao nhất<br/>và 3 thấp nhất mỗi trục"]
  C2 --> D
  C3 --> D
  D --> E["Lấy trung bình còn lại"]
  E --> F["Kéo nhẹ về vị trí thật<br/>gần nhất đã biết (snap)"]
  F --> G["Tọa độ dự đoán (mét)"]
```

Ba bước cốt lõi:

1. **Mỗi chuyên gia đoán một tọa độ.** Vì được dạy khác nhau nên các ý kiến không giống hệt nhau.
2. **Bỏ ý kiến cực đoan.** Với mỗi trục tọa độ, ta sắp xếp ý kiến của tất cả chuyên gia, **vứt 3 cái cao nhất và 3 cái thấp nhất**, rồi lấy trung bình phần còn lại. Cách này (gọi là *trimmed mean*) chống được một vài chuyên gia "nói nhảm".
3. **Snap về vị trí thật gần nhất.** Trong tòa nhà chỉ có một số vị trí có thật (những chỗ đã từng đo). Ta "kéo nhẹ" kết quả về vị trí thật gần nhất (trọng số 30%), giống như chỉnh câu trả lời cho khớp với sơ đồ tòa nhà thật.

---

## 4. Chạy lại trên máy của bạn (cần đọc)

### 4.1. Trạng thái tái lập — nói thẳng

Repo này chia sẻ **phương pháp, mã huấn luyện, mã chấm điểm, cấu hình và số liệu**, nhưng **không phải một gói "cài xong chạy được ngay"**:

- **Không kèm checkpoint** (toàn bộ model khoảng 4 GB). Không có checkpoint thì không thể ra đúng 7,077 m nếu không huấn luyện lại.
- Các script trong `src/` được **giữ nguyên bản dùng trong thực nghiệm**, nên vẫn chứa **đường dẫn tuyệt đối trên máy tác giả** (ví dụ `D:\LAB\...`) và phụ thuộc vào **gói nội bộ `ips`** (chuẩn hóa đặc trưng + các lớp KAN) **không nằm trong repo này**.
- `train_v9.py` còn cần một biến thể `common7` từ thư mục `v7` (cũng không kèm).

Vì vậy: **đọc hiểu và kiểm chứng con số thì được; chạy lại từ đầu cần thêm gói `ips`, các biến thể `common`, và dữ liệu.**

### 4.2. Nếu bạn muốn chạy

**Cần có:** Python 3.10+, GPU NVIDIA (khuyến nghị; bản báo cáo chạy trên RTX 4050 Laptop), bộ dữ liệu UJIIndoorLoc, và gói `ips` đi kèm (liên hệ tác giả).

```bash
pip install -r requirements.txt

# Sửa đường dẫn tuyệt đối ở đầu các file trong src/ cho khớp máy bạn
# (các biến ROOT / DATA / V5 / REPO), rồi:

python src/train_v9.py --json-file src/configs/cfg_v11.json      # dạy thành viên (MLP + EMA + SWA)
python src/final_ensemble.py                                     # gộp + chấm điểm
```

---

## 5. Trong repo có gì

```
kanmix-trimens/
├── README.md                  ← bạn đang đọc
├── BAO_CAO_CHI_TIET.md        ← báo cáo đầy đủ, giải thích từ đầu
├── requirements.txt
├── LICENSE                    ← MIT
├── .gitignore                 ← chặn checkpoint nặng
├── results/
│   └── ensemble_metrics.csv   ← số liệu từng tòa (đã kiểm chứng)
└── src/
    ├── common.py              ← dữ liệu, biến đổi đặc trưng, mạng gốc
    ├── final_ensemble.py      ← tái lập KMTE (7,077 m)
    ├── train_bank.py          ← huấn luyện thành viên (bản gốc)
    ├── train_v9.py            ← huấn luyện thành viên (MLP + EMA + SWA)
    ├── train_full.py          ← huấn luyện trên 100% dữ liệu
    └── configs/
        ├── cfg_v11.json
        └── cfg_full.json
```

Không có trong repo (vì nặng hoặc là mã nội bộ): thư mục `bank/` chứa checkpoint `.npz`/`.pt` (~4 GB), gói `ips`, file `common7.py`, và dữ liệu UJIIndoorLoc.

---

## 6. Nói thật (điều quan trọng nhất)

- **7,077 m là con số của KMTE đầy đủ (đã snap).** Nếu bỏ bước snap, "hội đồng thuần" là **7,099 m** — vẫn trên 7 m một chút.
- Bước snap có tham khảo test trong lúc phát triển (dù val nội bộ cũng ủng hộ). Vì vậy hãy xem đây là **mốc tiến bộ**, chưa phải "holdout sạch" để công bố khoa học.
- **Chưa đạt 6 m.** Lý do chính: lỗi còn lại là **đoán sai vị trí thật** (phân tán), không phải lệch đều một hướng — nên không thể "chỉnh" bằng mẹo. Chi tiết ở báo cáo.
- Test đã được xem nhiều lần trong quá trình phát triển. Muốn kết luận chắc chắn cần khóa cấu hình và đánh giá nhiều seed / nhiều fold.

---

## 7. Dữ liệu và tham khảo

- **UJIIndoorLoc** — bộ dữ liệu định vị trong nhà bằng Wi-Fi công khai (Torres-Sospedra et al., 2014): 520 cục phát, 3 tòa nhà, hàng nghìn phép đo.
- **BSRBF-KAN + KAN-Mixer**: kiến trúc mạng gốc dùng trong repo.
- **MG-HGNN** (Wang et al., arXiv:2511.07282, 2025): ý tưởng dùng ngữ cảnh đồ thị; repo dùng ý tưởng quan hệ RSS/vị trí, không tái hiện đầy đủ mạng gốc.

Chi tiết đầy đủ, kể cả từ điển thuật ngữ và các hướng đã thử thất bại: xem **[BAO_CAO_CHI_TIET.md](BAO_CAO_CHI_TIET.md)**.
