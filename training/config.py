"""Cấu hình chung cho phần chuẩn bị dữ liệu và mô hình."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
YAWDD = PROJECT / "DATASET_YawDD"
LANDMARKER = PROJECT / "models" / "face_landmarker.task"   # cùng file mô hình với web app
DATA = ROOT / "data"                # không đưa lên mạng (ảnh mặt người, giấy phép YawDD)
CROPS = DATA / "crops"
VIDEOS_CSV = DATA / "videos.csv"
FRAMES_CSV = DATA / "frames.csv"

# Trích khung
SAMPLE_FPS = 5          # số khung lấy mỗi giây video
CROP_SIZE = 160         # cạnh ảnh mặt (px); YawDD 640x480 nên mặt không lớn hơn nhiều
CROP_SCALE = 1.35       # nới khung vuông quanh mặt

# Cửa sổ thời gian
WINDOW = 8              # 8 khung ở 5 fps = 1.6 s
CALIB_SEC = 3.0         # 3 s đầu làm mốc cá nhân, giống web app
BASE_FRAMES = 4         # số khung mốc lấy ra trong 3 s đầu

# Chia tập theo NGƯỜI
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

# Chuẩn hoá ImageNet (backbone pretrained)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
