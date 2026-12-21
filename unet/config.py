from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT.parent

IMAGE_SIZE = 572
OUTPUT_SIZE = 388

IN_CHANNELS = 3
NUM_CLASSES = 2

BATCH_SIZE = 1
NUM_WORKERS = 0

# Adam. На GPU DataSphere этого хватает, чтобы кривые пошли за несколько эпох.
LEARNING_RATE = 1e-4
# Запасной вариант, если карта весов статьи не считается. Основной лосс — w_c + w0.
CLASS_WEIGHTS = (1.0, 3.0)
NUM_EPOCHS = 15
# True — подхватить checkpoint_last.pt и продолжить с той же эпохи.
RESUME = True
WARM_START = False
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
SUBSET_SIZE = None
SEED = 42
# Три независимых сплита и три прогона. Один seed — и разбиение, и инициализация.
RUN_SEEDS = (42, 21, 7)
NUM_RUNS = 3
EXPERIMENT_NAME = "paper_aug"

IMAGE_DIR = PROJECT_DIR / "data" / "Pets" / "images"
MASK_DIR = PROJECT_DIR / "data" / "Pets" / "trimaps"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"

APPLY_AUGMENTATION = True
WEIGHT_W0 = 10.0
WEIGHT_SIGMA = 5.0
USE_AMP = False
LOG_EVERY = 50

MIN_IMAGE_DIM = 128
MAX_IMAGE_DIM = 1024

# Аугментации только на train, как в train_ures / статье U-Net.
ELASTIC_GRID = 3
ELASTIC_SIGMA = 10.0
AUG_ROTATION_DEG = 15.0
AUG_SHIFT = 0.1
AUG_BRIGHTNESS = 0.1
AUG_CONTRAST = 0.1
