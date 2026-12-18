"""Configuración centralizada y validaciones de experimentos."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT_DIR / "data" / "prepared"
EXPERIMENTS_ROOT = ROOT_DIR / "experiments"
RESULTS_ROOT = ROOT_DIR / "results"

MODEL_SPECS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
}

VALID_DATASETS = ("goemotions", "unified_emotions")
VALID_TASKS = ("sentiments", "positive_emotions", "negative_emotions")
VALID_ARCHS = tuple(MODEL_SPECS.keys())

DATASET_DEFAULTS = {
    "goemotions": {
        "max_length": 64,
        "lr_grid": [1e-5, 2e-5, 3e-5, 5e-5],
    },
    "unified_emotions": {
        "max_length": 128,
        "lr_grid": [2e-5, 3e-5, 5e-5, 7e-5],
    },
}

SEEDS_SEARCH = [42, 43]
SEEDS_FINAL = [42, 43, 44, 45, 46]


def lr_tag(lr: float) -> str:
    mant, exp = f"{float(lr):.2e}".split("e")
    return f"{mant.rstrip('0').rstrip('.')}e{int(exp)}"


@dataclass
class ExperimentConfig:
    dataset: str
    task: str
    arch: str
    learning_rate: float = 2e-5
    seed: int = 42
    epochs: int = 8
    batch_size: int = 32
    grad_accum: int = 1
    max_length: Optional[int] = None
    weight_decay: float = 0.01
    warmup_steps: int = 300
    lr_scheduler_type: str = "cosine"
    early_stopping_patience: int = 2
    selection_metric: str = "f1_macro"
    pos_weight_cap: float = 50.0
    pad_to_multiple_of: int = 8
    use_class_weights: bool = True
    save_model: bool = False
    keep_checkpoints: bool = False
    force_rerun: bool = False
    smoke_test: bool = False
    smoke_samples: int = 64
    output_root: Path = field(default_factory=lambda: EXPERIMENTS_ROOT)
    data_root: Path = field(default_factory=lambda: DATA_ROOT)

    def __post_init__(self):
        if self.dataset not in VALID_DATASETS:
            raise ValueError(f"Dataset inválido '{self.dataset}'. Válidos: {VALID_DATASETS}")
        if self.task not in VALID_TASKS:
            raise ValueError(f"Tarea inválida '{self.task}'. Válidas: {VALID_TASKS}")
        if self.arch not in VALID_ARCHS:
            raise ValueError(f"Arquitectura inválida '{self.arch}'. Válidas: {VALID_ARCHS}")
        if self.max_length is None:
            self.max_length = DATASET_DEFAULTS[self.dataset]["max_length"]
        if self.max_length <= 0:
            raise ValueError(f"max_length debe ser > 0, recibido {self.max_length}")
        if self.epochs <= 0:
            raise ValueError(f"epochs debe ser > 0, recibido {self.epochs}")
        if self.batch_size <= 0 or self.grad_accum <= 0:
            raise ValueError("batch_size y grad_accum deben ser > 0")
        if self.batch_size % self.grad_accum != 0:
            raise ValueError(
                f"batch_size ({self.batch_size}) debe ser divisible por grad_accum ({self.grad_accum})"
            )
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate debe ser > 0, recibido {self.learning_rate}")
        self.output_root = Path(self.output_root)
        self.data_root = Path(self.data_root)

    @property
    def model_id(self) -> str:
        return MODEL_SPECS[self.arch]

    @property
    def run_id(self) -> str:
        prefix = "smoke_" if self.smoke_test else ""
        return f"{prefix}{self.dataset}_{self.task}_{self.arch}_lr{lr_tag(self.learning_rate)}_s{self.seed}"

    @property
    def dataset_dir(self) -> Path:
        return self.data_root / self.dataset / self.task

    @property
    def exp_dir(self) -> Path:
        return self.output_root / self.dataset / self.task

    @property
    def out_dir(self) -> Path:
        return self.exp_dir / "outputs"

    @property
    def ckpt_dir(self) -> Path:
        return self.exp_dir / "checkpoints" / self.run_id

    @property
    def models_dir(self) -> Path:
        return self.exp_dir / "models" / self.run_id

    def to_dict(self) -> dict:
        d = asdict(self)
        d["model_id"] = self.model_id
        d["run_id"] = self.run_id
        d["output_root"] = str(self.output_root)
        d["data_root"] = str(self.data_root)
        return d
