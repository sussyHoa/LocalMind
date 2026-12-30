# LocalMind — AI Hỏi Đáp Tài Liệu Offline 100% Cho Android

<p align="center">
  <strong>Trợ lý AI chạy cục bộ hoàn toàn trên điện thoại Android (không cần Internet, không gửi dữ liệu lên máy chủ).</strong><br/>
  Hỗ trợ ghi chú Markdown, đọc tài liệu PDF/TXT/MD song ngữ <strong>Tiếng Việt / English</strong>, trích dẫn nguồn bấm được và đo tốc độ tok/s ngay trên máy.
</p>

<p align="center">
  <a href="https://github.com/sussyHoa/LocalMind/releases/download/v1.0.0/LocalMind-v1.0.2-arm64.apk">
    <img src="https://img.shields.io/badge/Tải_APK_Android-v1.0.2_(12.6_MB)-2563EB?style=for-the-badge&logo=android&logoColor=white" alt="Tải LocalMind Android APK"/>
  </a>
  <img src="https://img.shields.io/badge/Android-8.0+_(arm64--v8a)-10B981?style=for-the-badge" alt="Android 8.0+ arm64-v8a"/>
  <img src="https://img.shields.io/badge/Offline-100%25_Private-111827?style=for-the-badge" alt="100% Offline"/>
</p>

---

## Cài đặt siêu nhanh (3 bước)

1. **Tải và cài App (`12.64 MB`):** Vào trang [**Releases → v1.0.0**](https://github.com/sussyHoa/LocalMind/releases/latest), bấm tải **`LocalMind-v1.0.2-arm64.apk`** và cài lên điện thoại Android 64-bit (`arm64-v8a`).
2. **Tải gói AI ngay trong App (1 chạm):** Mở **LocalMind** → tab **Model** → bấm **Tải xuống** gói khuyên dùng **`LocalMind-0.6B`** (**`378 MB`**). Tổng cả app + AI chỉ **~391 MB**.
   - App có thanh tiến trình `%`, tốc độ `MB/s`, nút **Hủy tải**, tự nối lại khi rớt mạng và **tự kiểm tra SHA-256** trước khi kích hoạt.
3. **Bật Chế độ máy bay & dùng offline 100%:** Chuyển sang tab **Kho tri thức** để tạo ghi chú hoặc nhập PDF/MD/TXT, rồi hỏi đáp ở tab **Trò chuyện** với nút **Dừng**, chế độ Tiếng Việt/English và trích dẫn nguồn bấm được.

---

## So sánh các gói Model (bấm tải trực tiếp trong App)

| Model | Dung lượng | RAM tối thiểu | Nguồn tải | Điểm F1 (`test.jsonl`) | Tốc độ PC (`llama-bench`) | Gợi ý |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| **LocalMind-0.6B v1 ★** *(tự train)* | **378 MB** | 3.5 GB | GitHub Release `v1.0.0` | **54.6%** (Lang **99.5%**, Citations **64.2%**) | **88.3 tok/s** | **Mặc định / khuyên dùng**, chạy mượt cả máy RAM 4 GB |
| **LocalMind-1.7B v2** *(tự train)* | **1.03 GB** | 5.5 GB | GitHub Release `v1.0.0` | **68.1%** (Lang **99.5%**, Citations **90.9%**) | **33.1 tok/s** | Chất lượng RAG & trích dẫn cao nhất cho máy RAM 6–16 GB |
| **Qwen3-0.6B Base** | 378 MB | 3.5 GB | Hugging Face | — | — | Bản gốc để đối chiếu |
| **Qwen3-4B Q4_K_M** | 2.33 GB | 11 GB | Hugging Face | — | — | Flagship RAM 12–16 GB+ |

*Ghi chú: Điểm đánh giá đo trên tập kiểm thử độc lập 208 mẫu (`test.jsonl`: `vi_qa`, `en_qa`, `cross_lingual`, `abstention`). Tốc độ PC đo bằng `llama-bench.exe` trên CPU để tham khảo giữa hai kích cỡ; tốc độ thực tế trên điện thoại (vd. OPPO Find X9 / Dimensity 9500) đo trực tiếp bằng nút **Benchmark** trong app.*

---

## Tính năng nổi bật

- **Riêng tư 100% offline:** Toàn bộ suy luận LLM (`llama.cpp` JNI biên dịch Release `-O3` cho `arm64-v8a`) và kho tri thức SQLite FTS4 đều chạy trên điện thoại.
- **Tối ưu đa phân khúc RAM:** Tự nhận diện cấu hình 4 GB / 6–8 GB / 12–16 GB+, kèm **Dev Tier Simulator** để giả lập phân khúc phần cứng.
- **Trải nghiệm tải & quản lý model gọn nhẹ:** APK chỉ **`12.64 MB`** (đã bật R8 + bỏ thư viện thừa), hiển thị tiến trình tải nền (Android 14/15 foreground service), kiểm tra SHA-256 chặt chẽ và magic header `GGUF`, 1 chạm **Dùng ngay / Xóa**.
- **An toàn bộ nhớ:** Khóa đồng bộ JNI khi dừng sinh chữ / xóa chat / giải phóng model, stream UTF-8 chuẩn tiếng Việt không vỡ chữ.

### Giới hạn hiện tại (v1.0.0)
- Tìm kiếm RAG hiện dùng **SQLite FTS4** (theo từ khóa chuẩn hóa tiếng Việt); vector embedding ngữ nghĩa ONNX chưa được tích hợp để giữ APK nhỏ nhẹ (`12.64 MB`).
- Lịch sử trò chuyện chưa lưu vĩnh viễn vào DB sau khi tắt hẳn app; tài liệu PDF dạng ảnh scan chưa hỗ trợ OCR offline.

---

## Cấu trúc mã nguồn

```text
LocalMind/
├── shared/   # Hợp đồng dùng chung giữa ML & Android (prompt, chunking, manifest schema)
├── ml/       # Python/PyTorch QLoRA, export GGUF Q4_K_M, eval & MLflow
└── app/      # Android thuần (Kotlin + Jetpack Compose + Room/FTS4 + llama.cpp JNI)
```

### Build nhanh cho lập trình viên

**ML pipeline (`ml/`):**
```powershell
uv --directory ml run --no-sync pytest -q
uv --directory ml run --no-sync localmind-ml train-qlora --config configs/qwen3_0_6b_qlora_v1.yaml
```

**Android app (`app/`):**
- Cần JDK 17, Android SDK 35, NDK `27.2.12479018`, CMake `3.22.1`, và mã nguồn `llama.cpp` tag `b13801` đặt tại `app/app/src/main/cpp/llama.cpp`.
- Để ký Release APK, đặt biến môi trường `LOCALMIND_KEYSTORE_PATH`, `LOCALMIND_KEYSTORE_PASS`, `LOCALMIND_KEY_ALIAS`, `LOCALMIND_KEY_PASS`.
```powershell
Set-Location app
.\gradlew.bat testDebugUnitTest :app:assembleRelease --no-daemon
```

---

## English Summary

**LocalMind** is a 100% offline, privacy-first Android RAG assistant powered by `llama.cpp` (`arm64-v8a`, Release `-O3`) and self-trained bilingual Vietnamese/English Qwen3 QLoRA models (`LocalMind-0.6B` **378 MB** default & `LocalMind-1.7B v2` **1.03 GB** optional). The signed R8-shrunk APK is only **12.64 MB** — install it from [Releases](https://github.com/sussyHoa/LocalMind/releases/latest), tap **Download** inside the **Model** tab (SHA-256 verified with foreground progress), switch on Airplane Mode, and chat with your Markdown notes and PDFs locally.
