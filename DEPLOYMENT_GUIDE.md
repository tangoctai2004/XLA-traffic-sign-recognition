# Hướng dẫn Deploy Hệ thống Nhận diện Biển báo Giao thông

Tài liệu này hướng dẫn bạn cách đưa ứng dụng Streamlit từ máy cá nhân lên mạng (Internet) miễn phí bằng **Streamlit Community Cloud**.

---

## Bước 1: Chuẩn bị Project

Trước khi đưa lên mạng, bạn cần đảm bảo các file cấu hình đã sẵn sàng.

1.  **Cập nhật `requirements.txt`**: 
    Đảm bảo file `requirements.txt` sử dụng `opencv-python-headless` thay vì `opencv-python` để tránh lỗi thư viện hệ thống trên server Linux.
    ```text
    streamlit
    opencv-python-headless
    ultralytics
    scikit-image
    numpy
    pillow
    ```

2.  **Tạo file `.gitignore`**:
    Tạo một file tên là `.gitignore` trong thư mục gốc để tránh upload các file không cần thiết:
    ```text
    __pycache__/
    .DS_Store
    test_images/
    ```

---

## Bước 2: Đưa Code lên GitHub

Streamlit Cloud sẽ đọc code trực tiếp từ GitHub của bạn.

1.  **Tạo Repository**:
    *   Truy cập [github.com](https://github.com/) và tạo một Repository mới (ví dụ: `traffic-sign-recognition`).
    *   Để ở chế độ **Public**.

2.  **Upload Code** (Sử dụng Terminal/Command Prompt tại thư mục project):
    ```bash
    # Khởi tạo git
    git init

    # Thêm tất cả file vào hàng chờ (trừ những file trong .gitignore)
    git add .

    # Commit đầu tiên
    git commit -m "Initial commit: Traffic Sign Recognition App"

    # Kết nối với repo trên GitHub (Thay URL bằng URL repo của bạn)
    git remote add origin https://github.com/USERNAME/REPO_NAME.git

    # Đẩy code lên
    git branch -M main
    git push -u origin main
    ```

---

## Bước 3: Deploy lên Streamlit Community Cloud

1.  Truy cập [share.streamlit.io](https://share.streamlit.io/).
2.  Đăng nhập bằng tài khoản **GitHub**.
3.  Nhấn nút **"Create app"**.
4.  Điền thông tin:
    *   **Repository**: Chọn repo bạn vừa tạo.
    *   **Branch**: `main`.
    *   **Main file path**: `app.py`.
5.  Nhấn **"Deploy!"**.

---

## Bước 4: Kiểm tra và Chia sẻ

*   Quá trình cài đặt sẽ mất khoảng 2-5 phút trong lần đầu tiên.
*   Khi thấy giao hiện ứng dụng hiện ra, bạn có thể copy đường dẫn (URL) ở thanh địa chỉ để gửi cho thầy cô hoặc bạn bè.
*   **Lưu ý**: Nếu bạn thay đổi code ở máy máy tính, chỉ cần `git commit` và `git push` lên GitHub, trang web sẽ tự động cập nhật theo bản mới nhất.

---

## Các lỗi thường gặp (Troubleshooting)

*   **ModuleNotFoundError**: Kiểm tra lại xem thư viện đó đã có trong `requirements.txt` chưa.
*   **Model not found**: Đảm bảo file `best.pt` đã được push lên GitHub.
*   **Lỗi hiển thị ảnh**: Đảm bảo thư mục `templates/` chứa các ảnh mẫu đã được upload đầy đủ.
