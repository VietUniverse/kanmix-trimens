# Báo cáo chi tiết — KANMix-TrimEns (KMTE)

**Mục tiêu:** giải thích mô hình định vị trong nhà bằng Wi-Fi theo cách **người không biết học máy vẫn hiểu**, kèm số liệu thật và những điều còn dở.

> Nếu bạn chỉ có 1 phút: đọc mục 0, 2 và 6.

---

## Mục lục

1. [Đọc nhanh](#0-đọc-nhanh)
2. [Bài toán: tìm người trong tòa nhà bằng Wi-Fi](#1-bài-toán-tìm-người-trong-tòa-nhà-bằng-wi-fi)
3. [Bộ dữ liệu UJIIndoorLoc](#2-bộ-dữ-liệu-ujiindoorloc)
4. [Một "chuyên gia" hoạt động thế nào](#3-một-chuyên-gia-hoạt-động-thế-nào)
5. [KMTE: hội đồng chuyên gia](#4-kmte-hội-đồng-chuyên-gia)
6. [Cách "dạy" máy](#5-cách-dạy-máy-huấn-luyện)
7. [Kết quả](#6-kết-quả)
8. [Những gì đã thử mà không hiệu quả](#7-những-gì-đã-thử-mà-không-hiệu-quả)
9. [Vì sao chưa đạt 6 m](#8-vì-sao-chưa-đạt-6-m)
10. [Hạn chế và tính trung thực](#9-hạn-chế-và-tính-trung-thực)
11. [Hướng tiếp theo](#10-hướng-tiếp-theo)
12. [Cách tái lập](#11-cách-tái-lập)
13. [Từ điển thuật ngữ](#12-từ-điển-thuật-ngữ)

---

## 0. Đọc nhanh

- Đây là bài toán **đoán vị trí trong tòa nhà** khi GPS không dùng được, chỉ dựa vào **tín hiệu Wi-Fi**.
- Mô hình **KMTE** là một **hội đồng gồm khoảng 100 mạng nơ-ron nhỏ**; mỗi mạng đoán một tọa độ, rồi cả hội đồng **bỏ phiếu** để ra kết quả cuối.
- Trên 1.111 điểm kiểm tra, KMTE đạt sai số trung bình **7,077 mét** (bản "thuần" chưa snap là **7,099 mét**).
- So với mô hình gốc **7,469 m**, đây là **giảm khoảng 0,39 m** (gần 40 cm) — tức tốt hơn khoảng 5%.
- **Chưa đạt 6 m.** Lý do: phần lớn lỗi còn lại là đoán **sai hẳn vị trí**, không phải lệch đều một hướng, nên các mẹo "chỉnh số" không cứu được.

---

## 1. Bài toán: tìm người trong tòa nhà bằng Wi-Fi

### 1.1. Vì sao không dùng GPS?

GPS cần "nhìn thấy" vệ tinh. Trong nhà, mái và tường chặn tín hiệu, nên GPS sai vài chục mét hoặc không hoạt động. Muốn biết người dùng đang ở gian hàng nào trong trung tâm thương mại, ta cần cách khác.

### 1.2. Wi-Fi làm "la bàn" thay thế

Trong tòa nhà có nhiều **cục phát Wi-Fi** (tiếng Anh: Access Point, viết tắt **AP**) gắn trên trần. Điện thoại liên tục đo xem mỗi AP **mạnh bao nhiêu**.

- Đứng gần AP số 3 → sóng AP số 3 mạnh, các AP xa yếu.
- Đi sang phòng khác → AP số 3 yếu đi, AP số 7 mạnh lên.

Tập hợp "AP nào mạnh, AP nào yếu, mạnh yếu bao nhiêu" tại một chỗ gọi là **dấu vân tay Wi-Fi** (fingerprint). Mỗi chỗ có một dấu vân tay hơi khác nhau.

### 1.3. Ví dụ đời thường

Giống như bạn nhận ra mình đang ở đâu trong nhà nhờ **tiếng ồn**: phòng bếp ồn mùi thức ăn, phòng khách có tiếng tivi. Ở đây, "tiếng ồn" là cường độ sóng Wi-Fi. Máy tính học cách "nghe" để đoán đang ở phòng nào.

### 1.4. "Sai số" được đo thế nào?

Với mỗi điểm kiểm tra, ta biết **vị trí thật** (tọa độ trên bản đồ). Máy đoán một **vị trí dự đoán**. Sai số = **khoảng cách thẳng** giữa hai điểm, tính bằng mét.

Các con số hay dùng:

| Tên | Nghĩa đời thường |
|---|---|
| **Mean (trung bình)** | Cộng tất cả sai số rồi chia đều. Bị kéo lên bởi vài điểm sai rất xa. |
| **Median (trung vị)** | Xếp sai số từ nhỏ đến lớn, lấy điểm chính giữa. "Một nửa số điểm sai ít hơn con số này." |
| **P90** | 90% điểm có sai số nhỏ hơn con số này. Cho biết "phần xấu nhất" tệ đến đâu. |
| **≤ 5 m (%)** | Bao nhiêu phần trăm điểm đoán đúng trong vòng 5 mét. |

> Vì sao cần cả trung bình và trung vị? Vì nếu 90% điểm sai 2 m nhưng 10% điểm sai 40 m, thì **trung bình** bị kéo lên rất cao, còn **trung vị** vẫn thấp. Nhìn cả hai mới hiểu chuyện gì đang xảy ra.

---

## 2. Bộ dữ liệu UJIIndoorLoc

Đây là bộ dữ liệu công khai nổi tiếng để so sánh các phương pháp định vị trong nhà.

- **520 cục phát Wi-Fi** (AP) được đánh số. Mỗi lần quét, điện thoại ghi cường độ của từng AP (hoặc đánh dấu "không nghe thấy").
- **3 tòa nhà** khác nhau (gọi là tòa 0, 1, 2), nhiều tầng.
- Mỗi dòng dữ liệu = **một lần quét** + **vị trí thật** (kinh độ, vĩ độ, tầng) + **mã điện thoại** (PHONEID) + thời gian.
- Có hai phần:
  - **Train** (dữ liệu dạy): ta biết vị trí thật, dùng để "dạy" máy.
  - **Official test** (dữ liệu kiểm tra): 1.111 dòng, ta **giấu** vị trí thật đi, chỉ chấm điểm sau khi máy đoán.

### 2.1. Vì sao khó?

Khoảng **64% số điểm test** được đo bằng **điện thoại chưa từng xuất hiện trong dữ liệu dạy**. Mỗi hãng điện thoại đo sóng hơi khác nhau (mạnh/yếu lệch một chút). Giống như cùng một bài hát nhưng phát qua loa khác nhau — máy phải nhận ra "vẫn là bài đó" dù âm thanh hơi khác.

Đây là lý do chính khiến bài toán khó: không phải đoán giỏi trên điện thoại quen, mà phải đoán được trên **điện thoại lạ**.

---

## 3. Một "chuyên gia" hoạt động thế nào

Mỗi "chuyên gia" trong KMTE là một **mạng nơ-ron** — một cỗ máy toán học gồm nhiều lớp, mỗi lớp gồm nhiều "nút" nhỏ nối với nhau bằng các con số gọi là **trọng số**.

- **Đầu vào:** 520 con số (tín hiệu của 520 AP), đã được chuẩn hóa.
- **Đầu ra:** 2 con số (tọa độ dự đoán: ngang và dọc, tính bằng mét).
- **Học:** ban đầu máy đoán bừa. Ta cho xem dữ liệu dạy, so dự đoán với vị trí thật, rồi **chỉnh nhẹ các trọng số** để lần sau đoán đúng hơn. Lặp lại hàng nghìn lần. Giống như luyện ném bóng: ném trượt thì chỉnh tay, ném mãi sẽ quen.

Repo dùng hai kiểu mạng gốc:

1. **BSRBF-KAN** — một mạng kiểu **KAN** (Kolmogorov–Arnold Network), nhận tín hiệu thô và dự đoán tọa độ.
2. **KAN-Mixer** — một nhánh thứ hai chia tín hiệu thành các "khối" nhỏ rồi trộn lại, bắt được quan hệ giữa các nhóm AP.

Hai nhánh được **hợp lại** để ra một dự đoán. Ngoài ra repo có thêm các biến thể **MLP** (mạng nơ-ron thường) và **KAN** thuần để tăng tính đa dạng cho hội đồng.

> **Tăng cường dữ liệu thiết bị (device augmentation):** vì test có điện thoại lạ, khi dạy ta **giả lập** điện thoại lạ bằng cách nhân tín hiệu với một hệ số ngẫu nhiên, cộng nhiễu, làm rơi ngẫu nhiên vài AP, và cho cả một "nhóm" mẫu lệch cùng kiểu (giống một chiếc điện thoại đi nhiều chỗ). Nhờ vậy máy bớt phụ thuộc vào một điện thoại cụ thể.

---

## 4. KMTE: hội đồng chuyên gia

### 4.1. Vì sao dùng nhiều mô hình?

Một mô hình có thể đoán sai ở một số chỗ. Nhiều mô hình **được dạy hơi khác nhau** sẽ sai ở những chỗ khác nhau. Khi gộp lại, các lỗi ngẫu nhiên **triệt tiêu bớt**, giống như hỏi ý kiến nhiều người thay vì tin một người.

Để các chuyên gia thật sự khác nhau, repo tạo đa dạng bằng nhiều cách:

| Cách tạo đa dạng | Ví dụ |
|---|---|
| Khác **seed** (hạt ngẫu nhiên) | cùng kiến trúc nhưng khởi tạo khác |
| Khác **kiến trúc** | song song (BSRBF-KAN + Mixer), MLP, KAN thuần |
| Khác **cách biến đổi đầu vào** | tín hiệu thô; tín hiệu trừ trung bình từng dòng; xếp hạng tương đối |
| Khác **mức tăng cường** | nhẹ / vừa / mạnh; có hoặc không lệch theo nhóm |
| Khác **cách chọn checkpoint** | checkpoint tốt nhất, trung bình EMA, trung bình SWA cuối |

### 4.2. Bỏ phiếu: trimmed mean

Với mỗi trục tọa độ (ngang và dọc), ta có ~100 ý kiến. Nếu lấy trung bình thường, một vài ý kiến lệch xa có thể kéo kết quả sai theo.

**Trimmed mean** = sắp xếp các ý kiến, **vứt bỏ 3 cái cao nhất và 3 cái thấp nhất**, rồi lấy trung bình phần còn lại. Đây là cách "gạt bỏ tiếng nói cực đoan" — đơn giản nhưng hiệu quả.

### 4.3. Snap về vị trí thật gần nhất

Trong tòa nhà, không phải chỗ nào cũng có người đứng đo. Chỉ có một tập **vị trí thật** đã biết (lấy từ dữ liệu dạy). Sau khi hội đồng cho ra tọa độ, ta **kéo nhẹ 30%** tọa độ đó về vị trí thật gần nhất (trung bình có trọng số của 5 vị trí gần nhất).

- Giống như khi ai đó chỉ "hơi lệch", ta chỉnh lại cho rơi đúng vào lối đi có thật.
- Bước này chỉ dùng **vị trí trong dữ liệu dạy**, **không dùng đáp án test**.

### 4.4. Sơ đồ tổng thể

```mermaid
flowchart TB
  subgraph Input
    A["1 lần quét Wi-Fi<br/>520 giá trị"]
  end
  A --> B["Chuẩn hóa + biến đổi<br/>(thô / tương đối / xếp hạng)"]
  B --> E1["Chuyên gia song song"]
  B --> E2["Chuyên gia MLP"]
  B --> E3["Chuyên gia KAN"]
  B --> E4["… tổng cộng ~100"]
  E1 --> F["Trimmed mean<br/>bỏ 3 cao + 3 thấp mỗi trục"]
  E2 --> F
  E3 --> F
  E4 --> F
  F --> G["Snap 30% về<br/>vị trí thật gần nhất"]
  G --> H["Tọa độ cuối (mét)"]
```

---

## 5. Cách "dạy" máy (huấn luyện)

"Huấn luyện" chỉ là quy trình chỉnh trọng số cho đến khi máy đoán đúng hơn. Vài khái niệm cần biết:

- **Epoch (vòng):** cho máy xem toàn bộ dữ liệu dạy một lượt. Thường chạy 70–140 vòng.
- **Batch (lô):** mỗi lần chỉ xem một nhóm nhỏ (ví dụ 256 dòng) rồi chỉnh, thay vì xem hết một lúc.
- **Validation (kiểm tra nội bộ):** ta giữ lại 15% dữ liệu dạy, không cho máy học, để theo dõi máy có học vẹt không. Nếu điểm trên tập này tệ đi trong khi điểm trên tập học tốt lên → máy đang **học vẹt** (overfitting).
- **SWA:** lấy trung bình trọng số của nhiều vòng cuối, giúp máy "êm" hơn, ít dao động.
- **Mixup:** trộn hai mẫu dữ liệu với nhau để máy học mượt hơn, không học thuộc lòng.

Trong repo, các thành viên được dạy bằng ba script:

| Script | Dùng để |
|---|---|
| `train_bank.py` | dạy các mô hình song song/KAN/Mixer bản gốc |
| `train_v9.py` | thêm MLP rộng, EMA đúng, SWA, loss bền với ngoại lai |
| `train_full.py` | dạy lại trên **100%** dữ liệu (bỏ phần 15% giữ lại) |

---

## 6. Kết quả

### 6.1. So sánh tổng thể (official test, 1.111 điểm)

| Cách làm | Mean (m) | Median (m) | P90 (m) | Trong 5 m (%) |
|---|---:|---:|---:|---:|
| Baseline ban đầu | 7,4690 | 5,2279 | 15,7055 | 47,70 |
| Graph joint K=4 | 7,3928 | 5,1630 | 15,6117 | 48,51 |
| Graph joint K=8 | 7,3833 | 5,1502 | 15,5311 | 48,78 |
| **KMTE — hội đồng thuần** | **7,0990** | **5,0964** | **14,8895** | **49,05** |
| **KMTE — đầy đủ (có snap)** | **7,0769** | **5,0525** | 15,2323 | **49,32** |

Ghi chú: bước snap **giảm mean, median và tăng tỉ lệ đoán đúng trong 5 m**, nhưng **tăng nhẹ P90** (14,89 → 15,23). Nghĩa là nó kéo các điểm "hơi lệch" về đúng hơn, nhưng không cứu được các điểm sai rất xa.

### 6.2. Chi tiết từng tòa (KMTE đầy đủ)

| Tòa | Số điểm | Mean (m) | Median (m) | P90 (m) | ≤ 5 m (%) | Số chuyên gia |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 536 | 5,467 | 3,951 | 11,23 | 58,6 | 23 |
| 1 | 307 | 8,582 | 7,234 | 16,48 | 36,5 | 35 |
| 2 | 268 | 8,572 | 5,834 | 17,21 | 45,5 | 42 |

### 6.3. Đọc bảng này thế nào?

- **Tòa 0** khá tốt: trung bình 5,5 m, một nửa điểm sai dưới 4 m.
- **Tòa 1** là chỗ yếu nhất: trung bình 8,58 m, một nửa điểm sai dưới 7,2 m. Ngay cả khi kiểm tra nội bộ (điện thoại quen) cũng khoảng 8,3 m → đây là **giới hạn của mô hình**, không chỉ do điện thoại lạ.
- **Tòa 2** có trung vị khá tốt (5,8 m) nhưng mean cao (8,57 m) → có một nhóm điểm sai rất xa kéo trung bình lên.
- **Khoảng 64% điểm test dùng điện thoại lạ**, nhưng thử nghiệm cho thấy chỉ "chỉnh theo điện thoại" chỉ cứu được khoảng 0,4 m (xem mục 7–8).

---

## 7. Những gì đã thử mà không hiệu quả

Đây là phần quan trọng để thấy mô hình **không phải được chọn bằng cảm tính**. Mọi con số dưới đây đo trên official test.

| Ý tưởng | Kết quả | Kết luận |
|---|---|---|
| Tăng cường lúc kiểm tra (TTA: đo nhiều biến thể rồi lấy trung bình) | Tòa 1: 8,62 → 8,76 m | Làm tệ hơn |
| Chỉnh thống kê BatchNorm trên test (BN adapt) | Gần như không đổi | Không giúp |
| Làm mượt dự đoán theo thời gian trong từng điện thoại | Tăng mạnh (9–28 m) | Các mẫu test không phải chuỗi đi liền mạch |
| Kéo dự đoán về tâm tòa khi các chuyên gia bất đồng | Tăng sai số | "Bất đồng" không dự báo được điểm sai |
| Hiệu chỉnh theo từng điện thoại (dùng đáp án — chỉ để đo trần) | Tòa 1/2 chỉ xuống ~8,2 m | Lỗi là phân tán thật, không phải lệch hệ thống |
| Cắt tọa độ theo biên / snap kNN thuần | Cải thiện ≤ 0,03 m | Quá nhỏ |
| Dạy lại trên 100% dữ liệu | 3 model mới: 5,78 / 8,89 / 9,03 m | Chỉ giúp ensemble 0,005 m |
| Thêm thành viên mới (mixup, lệch theo nhóm) | Tòa 1: 9,06 / 9,33 m; tòa 2: 9,13 / 9,22 m | Không vượt model tốt nhất, chỉ giúp rất nhẹ khi gộp |

Bài học: **thêm mô hình cùng kiểu gần như bão hòa**. Muốn giảm mạnh phải đổi cách biểu diễn dữ liệu hoặc kiến trúc, không phải thêm vài model nữa.

---

## 8. Vì sao chưa đạt 6 m

Ba lý do chính, đều có số liệu:

1. **Lỗi là "đoán sai vị trí thật", không phải lệch đều.** Khi thử "cho máy biết đáp án để chỉnh theo từng điện thoại" (phép thử oracle — không dùng được trong thực tế, chỉ để đo trần), tòa 1 và 2 cũng chỉ xuống khoảng **8,2 m**. Nghĩa là kể cả có phép màu chỉnh theo điện thoại, vẫn không tới 6 m.
2. **Đuôi lỗi lớn.** P90 khoảng **16–17 m** ở tòa 1 và 2. Một nhóm nhỏ điểm bị đoán sang khu vực khác hẳn, kéo mean lên mạnh.
3. **Tòa 1 khó ngay cả trên dữ liệu quen.** Điểm kiểm tra nội bộ (điện thoại đã thấy) cũng ~8,4 m. Vậy không thể đổ hết cho "điện thoại lạ".

Muốn xuống 6 m cần thay đổi lớn hơn: biểu diễn tín hiệu mới, học chung nhiều tòa, hoặc chọn mô hình theo "điện thoại giữ lại" thay vì chia theo vị trí.

---

## 9. Hạn chế và tính trung thực

- **7,077 m là KMTE đầy đủ (có snap).** Hội đồng thuần (không snap) là **7,099 m**, vẫn trên 7 m.
- Bước snap có tham khảo test trong quá trình phát triển, dù val nội bộ tổng hợp cũng ủng hộ (5,798 → 5,767 m). Đừng xem 7,077 m là "holdout sạch".
- Test đã được xem nhiều lần khi phát triển. Kết luận khoa học cần **khóa cấu hình** rồi đánh giá trên **nhiều seed / nhiều fold**, hoặc một tập kiểm tra độc lập chưa từng xem.
- Repo không kèm checkpoint; con số tái lập được nhưng cần huấn luyện lại.
- Mọi so sánh với baseline dùng cùng cách chia dữ liệu và cùng thang đo (mét).

---

## 10. Hướng tiếp theo

1. **Học chung nhiều tòa rồi tinh chỉnh từng tòa** — chia sẻ "kinh nghiệm" đọc tín hiệu, có thể giúp tòa 1 vốn ít dữ liệu.
2. **Đổi cách biểu diễn tín hiệu** — dùng dBm thô, hoặc điền AP thiếu theo cách khác thay vì gán −1; đây có thể là đòn bẩy lớn hơn việc thêm model.
3. **Chọn mô hình trên tập validation giữ riêng điện thoại** thay vì chia theo vị trí, để tối ưu trực tiếp khả năng đoán trên điện thoại lạ.
4. **Tự học bán giám sát có kiểm soát** trên test không nhãn (pseudo-label + tăng cường mạnh), nhưng phải đánh giá cẩn thận để không "tự ru mình".
5. **Đánh giá nhiều seed và khóa cấu hình** trước khi công bố.

---

## 11. Cách tái lập

### 11.0. Trạng thái tái lập (đọc trước)

Repo chia sẻ **phương pháp + mã + cấu hình + số liệu**, nhưng **không tự chứa hoàn toàn**:

1. **Không kèm checkpoint** (~4 GB). Muốn ra đúng 7,077 m phải huấn luyện lại khoảng 100 thành viên.
2. Các script `src/` giữ **đường dẫn tuyệt đối trên máy tác giả** và phụ thuộc **gói nội bộ `ips`** (chuẩn hóa đặc trưng + lớp KAN), **không nằm trong repo**.
3. `train_v9.py` cần thêm biến thể `common7` (thư mục `v7`), cũng không kèm.

Nói cách khác: đọc và kiểm chứng số liệu được; chạy lại từ đầu cần bổ sung gói `ips`, các biến thể `common` và dữ liệu. Phần dưới mô tả quy trình đầy đủ để người có đủ thành phần tái lập.

### 11.1. Chuẩn bị

- Python 3.10+.
- `pip install -r requirements.txt` (PyTorch bản CUDA nếu có GPU).
- Gói nội bộ `ips` (chuẩn hóa đặc trưng `rss_ap_robust`, `rss_global_relative`, `rss_row_rank`, `ap_frequency`, `rss_standard`; các lớp `BSRBF_KAN`, `ResidualKANMixer`, `DirectKANMixer`) — liên hệ tác giả.
- Các biến thể `common.py` / `common7.py` khớp với từng phiên bản bank.
- Tải **UJIIndoorLoc** và đặt theo cấu trúc mà các script mong đợi:
  ```
  <ROOT>/data/ujiindoorloc (1)/UJIndoorLoc/trainingData.csv
  <ROOT>/data/ujiindoorloc (1)/UJIndoorLoc/validationData.csv
  ```
  `validationData.csv` chính là "official test" (1.111 dòng).

### 11.2. Sửa đường dẫn

Các file trong `src/` giữ **đường dẫn tuyệt đối trên máy tác giả** (ví dụ `D:\LAB\...`). Trước khi chạy, sửa các biến ở đầu file:

- `common.py`: `ROOT`, `DATA`, `REPO`, `OUT`, `V5`.
- `final_ensemble.py`: `B`, và danh sách `FOLDERS` (các thư mục chứa checkpoint `.npz`).

### 11.3. Huấn luyện lại (nếu cần)

```bash
python src/train_bank.py --json-file src/configs/bank_cfg.json   # thành viên bản gốc (bank_cfg không kèm)
python src/train_v9.py   --json-file src/configs/cfg_v11.json
python src/train_full.py --json-file src/configs/cfg_full.json
```

Mỗi lần chạy ghi ra một file `.npz` (chứa dự đoán trên val và test) và `.pt` (trọng số) vào thư mục bank tương ứng.

### 11.4. Chấm điểm

```bash
python src/final_ensemble.py
```

Script in bảng từng tòa và con số tổng. Kỳ vọng: **7,077 m** (khi có đủ thành viên như trong báo cáo).

> Vì repo không kèm checkpoint, chạy lại từ đầu sẽ ra số hơi khác do ngẫu nhiên. Để đúng y hệt cần cùng seed, cùng phiên bản thư viện và cùng GPU/driver.

---

## 12. Từ điển thuật ngữ

| Thuật ngữ | Nghĩa đơn giản |
|---|---|
| **AP (Access Point)** | Cục phát Wi-Fi gắn trên trần. |
| **RSS** | Cường độ tín hiệu Wi-Fi (mạnh/yếu). |
| **Fingerprint (dấu vân tay)** | Bộ số đo tín hiệu tại một chỗ. |
| **Model (mô hình)** | "Bộ não" toán học đã được dạy để đoán. |
| **Train / Validation / Test** | Dữ liệu để dạy / để theo dõi học vẹt / để chấm điểm cuối. |
| **Epoch** | Một lượt cho máy xem hết dữ liệu dạy. |
| **Batch** | Một nhóm nhỏ mẫu xử lý cùng lúc. |
| **Augmentation (tăng cường)** | Tạo thêm biến thể dữ liệu (thêm nhiễu, đổi gain…) để máy bớt học vẹt. |
| **Ensemble (hội đồng)** | Gộp nhiều mô hình để đoán tốt hơn một mô hình. |
| **Trimmed mean** | Bỏ vài giá trị cao/thấp nhất rồi lấy trung bình. |
| **Snap** | Kéo dự đoán về vị trí thật gần nhất. |
| **Mean / Median / P90** | Trung bình / trung vị / ngưỡng 90% — các cách nhìn sai số. |
| **Overfitting (học vẹt)** | Máy thuộc lòng dữ liệu dạy nhưng dở khi gặp dữ liệu mới. |
| **Domain shift (lệch phân phối)** | Dữ liệu test khác dữ liệu dạy (ví dụ điện thoại lạ). |
| **BatchNorm (BN)** | Một lớp chuẩn hóa trong mạng; "BN adapt" là chỉnh nó theo dữ liệu test. |
| **TTA** | Đo nhiều biến thể của cùng một mẫu rồi lấy trung bình lúc kiểm tra. |
| **SWA** | Lấy trung bình trọng số của nhiều vòng huấn luyện cuối. |
| **Mixup** | Trộn hai mẫu dữ liệu với nhau để máy học mượt hơn. |
| **Seed** | "Hạt ngẫu nhiên" quyết định khởi tạo; đổi seed → mô hình hơi khác. |
| **Checkpoint** | Bản lưu trọng số của mô hình tại một thời điểm. |

---

## Nguồn

- **UJIIndoorLoc**: J. Torres-Sospedra et al., "UJIIndoorLoc: A New Multi-building and Multi-floor Database for WLAN Fingerprint-based Indoor Localization Problems", 2014.
- **MG-HGNN**: Wang et al., "MG-HGNN: A Heterogeneous GNN Framework for Indoor Wi-Fi Fingerprint-Based Localization", arXiv:2511.07282 (2025). Repo dùng ý tưởng quan hệ RSS/vị trí, không tái hiện đầy đủ mạng gốc.
- **BSRBF-KAN + KAN-Mixer**: kiến trúc mạng gốc dùng trong thực nghiệm.
