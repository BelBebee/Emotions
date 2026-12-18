"""Trazabilidad de ejecución y callbacks de seguridad."""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from transformers import TrainerCallback


class PipelineTracker:
    def __init__(self, run_id: str, output_dir: Path):
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = time.time()
        self.stages = {}
        self.artifacts = {}
        self.metrics = {}
        self.status = "INITIALIZED"

    def start_stage(self, stage_name: str):
        print(f"[{datetime.now():%H:%M:%S}] Iniciando: {stage_name}")
        self.stages[stage_name] = {
            "status": "RUNNING",
            "start": time.time(),
            "duration_s": None,
            "error": None,
        }

    def complete_stage(self, stage_name: str, summary: dict = None):
        if stage_name in self.stages:
            duration = round(time.time() - self.stages[stage_name]["start"], 2)
            self.stages[stage_name]["status"] = "COMPLETED"
            self.stages[stage_name]["duration_s"] = duration
            if summary:
                self.stages[stage_name]["summary"] = summary
            print(f"[{datetime.now():%H:%M:%S}] Completado: {stage_name} ({duration}s)")

    def fail_stage(self, stage_name: str, error: Exception):
        if stage_name in self.stages:
            duration = round(time.time() - self.stages[stage_name]["start"], 2)
            self.stages[stage_name]["status"] = "FAILED"
            self.stages[stage_name]["duration_s"] = duration
            self.stages[stage_name]["error"] = str(error)
        self.status = "FAILED"
        self.save_summary()
        raise error

    def record_artifact(self, name: str, path: str | Path):
        self.artifacts[name] = str(path)

    def record_metrics(self, metrics: dict):
        self.metrics.update(metrics)

    def save_summary(self) -> Path:
        total_time = round(time.time() - self.start_time, 2)
        summary = {
            "run_id": self.run_id,
            "overall_status": self.status if self.status == "FAILED" else "SUCCESS",
            "total_duration_s": total_time,
            "timestamp": datetime.now().isoformat(),
            "stages": self.stages,
            "artifacts": self.artifacts,
            "metrics": self.metrics,
        }
        summary_path = self.output_dir / f"{self.run_id}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return summary_path


class NaNGuard(TrainerCallback):
    """Detiene el entrenamiento si aparece una pérdida NaN o Inf."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            for key in ("loss", "eval_loss"):
                if key in logs and not np.isfinite(logs[key]):
                    raise RuntimeError(
                        f"{key} no finita en el paso {state.global_step}: {logs[key]}"
                    )
