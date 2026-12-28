# NheKey-hand

Một model nhận dạng chữ viết tay Trung, Nhật, Hàn cho NheKey: MLP int8, một file `hand.bin` (khoảng 5 MB), app đọc bằng mmap.

1. Đẩy repo này lên GitHub với tên `NheKey-hand`, để public. Việc train tự bắt đầu.
2. Hết khoảng 300 phút mà chưa xong, workflow lưu tiến độ và tự gọi lượt tiếp theo (tối đa 12 lượt).
3. Dừng khi mọi ngôn ngữ đạt top1 90% và top5 98% (chữ giả lập), hoặc khi không còn tiến bộ. Lúc đó `hand.bin` lên Releases.
4. Chạy lại Build APK của NheKey: nó tự tải `hand.bin` mới nhất.

Dữ liệu: Make Me a Hanzi (Trung), KanjiVG (kana và kanji, CC BY-SA 3.0), còn Hangul được ghép từ các jamo tự vẽ
trong `data.py`. Xem giấy phép trước khi phát hành. top1/top5 trong log là trên chữ **giả lập**.
Kana nhỏ (ぁ, っ, ゃ) khó phân biệt với kana thường vì model không xét kích thước.
