"""Pipeline común de entrenamiento y evaluación."""

import gc
import inspect
import json
import shutil
import warnings

import numpy as np
import torch
from transformers import AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

from src.config import ExperimentConfig
from src.data_loader import EmotionDataset, PaddingCollator, compute_loss_weights, load_task_data
from src.evaluation import evaluate_and_save, make_compute_metrics, sigmoid, softmax
from src.modeling import all_finite_params, load_model_fp32, restore_best_checkpoint
from src.tracking import NaNGuard, PipelineTracker

warnings.filterwarnings("ignore", message=".*symlinks.*")


class WeightedLossTrainer(Trainer):
    """Trainer unificado con pesos de clase para CrossEntropyLoss o BCEWithLogitsLoss."""

    def __init__(self, problem_type: str, class_weights: torch.Tensor | None = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.problem_type = problem_type
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        w = self._class_weights.to(logits.device) if self._class_weights is not None else None
        if self.problem_type == "multi_label_classification":
            loss = torch.nn.BCEWithLogitsLoss(pos_weight=w)(logits, labels)
        else:
            loss = torch.nn.CrossEntropyLoss(weight=w)(logits, labels)
        return (loss, outputs) if return_outputs else loss


def configure_device() -> tuple[torch.device, bool]:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def build_training_args(cfg: ExperimentConfig, use_fp16: bool) -> TrainingArguments:
    per_device_bs = cfg.batch_size // cfg.grad_accum
    desired = dict(
        output_dir=str(cfg.ckpt_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        warmup_steps=0 if cfg.smoke_test else cfg.warmup_steps,
        learning_rate=float(cfg.learning_rate),
        weight_decay=cfg.weight_decay,
        logging_steps=10 if cfg.smoke_test else 50,
        logging_first_step=True,
        fp16=use_fp16,
        dataloader_num_workers=0,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.selection_metric,
        greater_is_better=True,
        lr_scheduler_type=cfg.lr_scheduler_type,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )
    valid = set(inspect.signature(TrainingArguments.__init__).parameters)
    return TrainingArguments(**{k: v for k, v in desired.items() if k in valid})


def run_single_experiment(cfg: ExperimentConfig) -> dict:
    """Ejecuta un entrenamiento + evaluación completo de forma reproducible."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = cfg.out_dir / f"{cfg.run_id}_predictions.npz"
    if pred_file.exists() and not cfg.force_rerun:
        print(f"[SKIP] Ya existen resultados para {cfg.run_id} (usa --force para sobrescribir).")
        return {"status": "SKIPPED", "run_id": cfg.run_id, "predictions_path": str(pred_file)}

    # Guardar configuración inequívoca de la ejecución
    config_path = cfg.out_dir / f"{cfg.run_id}_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2, ensure_ascii=False)

    tracker = PipelineTracker(run_id=cfg.run_id, output_dir=cfg.out_dir)
    tracker.record_artifact("config", config_path)

    device, use_fp16 = configure_device()
    shutil.rmtree(cfg.ckpt_dir, ignore_errors=True)

    # 1. Datos
    tracker.start_stage("Carga y Validación de Datos")
    try:
        splits, meta = load_task_data(
            cfg.dataset_dir, smoke_test=cfg.smoke_test, smoke_samples=cfg.smoke_samples
        )
        problem_type = meta["problem_type"]
        classes = meta["classes"]
        n_labels = len(classes)
        id2label = meta["id2label"]
        label2id = meta["label2id"]
        tracker.complete_stage("Carga y Validación de Datos", {
            "problem_type": problem_type,
            "n_labels": n_labels,
            "train_rows": len(splits["train"]),
            "val_rows": len(splits["validation"]),
            "test_rows": len(splits["test"]),
        })
    except Exception as e:
        tracker.fail_stage("Carga y Validación de Datos", e)

    # 2. Modelo y Tokenizador
    tracker.start_stage("Tokenización y Carga del Modelo")
    try:
        set_seed(cfg.seed)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
        model = load_model_fp32(cfg.model_id, n_labels, problem_type, id2label, label2id).to(device)
        train_ds = EmotionDataset(splits["train"], tokenizer, cfg.max_length, problem_type, n_labels)
        val_ds = EmotionDataset(splits["validation"], tokenizer, cfg.max_length, problem_type, n_labels)
        test_ds = EmotionDataset(splits["test"], tokenizer, cfg.max_length, problem_type, n_labels)
        collator = PaddingCollator(tokenizer, problem_type, pad_to_multiple_of=cfg.pad_to_multiple_of)
        tracker.complete_stage("Tokenización y Carga del Modelo", {
            "model_id": cfg.model_id,
            "max_length": cfg.max_length,
            "train_at_max_len_pct": round(train_ds.pct_at_max, 2),
        })
    except Exception as e:
        tracker.fail_stage("Tokenización y Carga del Modelo", e)

    # 3. Entrenamiento
    tracker.start_stage("Entrenamiento")
    try:
        class_weights = (
            compute_loss_weights(splits["train"], problem_type, n_labels, cfg.pos_weight_cap)
            if cfg.use_class_weights
            else None
        )
        training_args = build_training_args(cfg, use_fp16)
        trainer = WeightedLossTrainer(
            problem_type=problem_type,
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=make_compute_metrics(problem_type),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience), NaNGuard()],
        )
        train_result = trainer.train()
        restore_best_checkpoint(trainer, n_labels, problem_type, id2label, label2id)
        log_path = cfg.out_dir / f"{cfg.run_id}_log_history.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(trainer.state.log_history, f, default=float, indent=1)
        tracker.record_artifact("log_history", log_path)
        tracker.complete_stage("Entrenamiento", {
            "global_step": train_result.global_step,
            "best_checkpoint": str(trainer.state.best_model_checkpoint),
        })
    except Exception as e:
        tracker.fail_stage("Entrenamiento", e)

    # 4. Guardado opcional del modelo
    if cfg.save_model:
        tracker.start_stage("Guardado de Modelo")
        try:
            assert not all_finite_params(trainer.model), "Pesos no finitos detectados"
            cfg.models_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_model(str(cfg.models_dir))
            tokenizer.save_pretrained(str(cfg.models_dir))
            tracker.record_artifact("model_dir", cfg.models_dir)
            tracker.complete_stage("Guardado de Modelo", {"path": str(cfg.models_dir)})
        except Exception as e:
            tracker.fail_stage("Guardado de Modelo", e)

    # 5. Inferencia y Evaluación (Validación + Test)
    tracker.start_stage("Evaluación Final")
    try:
        vp = trainer.predict(val_ds)
        tp = trainer.predict(test_ds)
        val_logits = vp.predictions[0] if isinstance(vp.predictions, tuple) else vp.predictions
        test_logits = tp.predictions[0] if isinstance(tp.predictions, tuple) else tp.predictions
        act = softmax if problem_type == "single_label_classification" else sigmoid
        val_probs = act(val_logits)
        test_probs = act(test_logits)
        assert np.isfinite(val_probs).all() and np.isfinite(test_probs).all(), "Probabilidades no finitas"

        eval_res = evaluate_and_save(
            out_dir=cfg.out_dir,
            run_id=cfg.run_id,
            problem_type=problem_type,
            classes=classes,
            val_probs=val_probs,
            val_labels=vp.label_ids.astype(int),
            test_probs=test_probs,
            test_labels=tp.label_ids.astype(int),
        )
        tracker.record_artifact("predictions", eval_res["predictions_path"])
        tracker.record_artifact("metrics_csv", eval_res["metrics_csv_path"])
        tracker.record_artifact("confusion_matrix", eval_res["confusion_matrix_path"])
        tracker.record_metrics(eval_res["metrics"])
        tracker.complete_stage("Evaluación Final", eval_res["metrics"])
    except Exception as e:
        tracker.fail_stage("Evaluación Final", e)

    if not cfg.keep_checkpoints:
        shutil.rmtree(cfg.ckpt_dir, ignore_errors=True)

    del model, trainer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tracker.status = "COMPLETED"
    summary_path = tracker.save_summary()
    return {"status": "COMPLETED", "run_id": cfg.run_id, "summary_path": str(summary_path), **eval_res}
