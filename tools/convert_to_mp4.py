"""
Đổi video (.avi, .mov, .mkv, ...) sang .mp4 H.264 để mở được trong trình duyệt.

Cách dùng (Windows PowerShell / CMD):
    pip install imageio-ffmpeg
    python tools/convert_to_mp4.py "D:\\YawDD\\Mirror\\Female_mirror"

Kết quả nằm trong thư mục con "mp4" bên cạnh video gốc. Video gốc giữ nguyên.
Có thể truyền 1 file hoặc 1 thư mục; thêm --out để chọn thư mục đích.
"""
import argparse
import subprocess
import sys
from pathlib import Path

EXTS = {".avi", ".mov", ".mkv", ".wmv", ".flv", ".mpg", ".mpeg", ".m4v", ".3gp", ".mp4"}


def ffmpeg_path():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("Thiếu ffmpeg. Chạy:  pip install imageio-ffmpeg  rồi chạy lại script.")


def convert(ff, src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-vf", "scale='min(960,iw)':-2",   # giữ tối đa 960 px ngang cho nhẹ
        "-g", "12",                        # keyframe dày để app tua từng khung nhanh
        "-an", "-movflags", "+faststart",
        str(dst),
    ]
    return subprocess.run(cmd).returncode == 0


def main():
    ap = argparse.ArgumentParser(description="Đổi video sang mp4 H.264 cho DriveGuard")
    ap.add_argument("input", help="file video hoặc thư mục chứa video")
    ap.add_argument("--out", help="thư mục đích (mặc định: <thư mục gốc>/mp4)")
    a = ap.parse_args()

    src = Path(a.input)
    if not src.exists():
        sys.exit(f"Không tìm thấy: {src}")
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit("Không có file video nào trong thư mục này.")
    out_dir = Path(a.out) if a.out else (src.parent if src.is_file() else src) / "mp4"

    ff = ffmpeg_path()
    ok = 0
    for i, f in enumerate(files, 1):
        dst = out_dir / (f.stem + ".mp4")
        print(f"[{i}/{len(files)}] {f.name} -> {dst}")
        if convert(ff, f, dst):
            ok += 1
        else:
            print("   lỗi khi đổi file này, bỏ qua")
    print(f"Xong {ok}/{len(files)} file. Kết quả trong: {out_dir}")


if __name__ == "__main__":
    main()
