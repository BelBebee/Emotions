"""Carga de modelos en FP32 y restauración segura del mejor checkpoint."""

import torch
from transformers import AutoModelForSequenceClassification


def load_model_fp32(
    model_id: str,
    num_labels: int,
    problem_type: str,
    id2label: dict,
    label2id: dict,
):
    kwargs = dict(
        num_labels=num_labels,
        problem_type=problem_type,
        id2label={int(k): v for k, v in id2label.items()},
        label2id={k: int(v) for k, v in label2id.items()},
    )
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=torch.float32, **kwargs
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, torch_dtype=torch.float32, **kwargs
        )
    assert next(model.parameters()).dtype == torch.float32, "El modelo no está en FP32"
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    assert not bad, f"Pesos no finitos al cargar: {bad[:5]}"
    return model


def all_finite_params(model) -> list[str]:
    return [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]


def restore_best_checkpoint(trainer, num_labels: int, problem_type: str, id2label: dict, label2id: dict):
    """Restaura explícitamente vía from_pretrained (soluciona bug de LayerNorm en transformers v5)."""
    ckpt = trainer.state.best_model_checkpoint
    if not ckpt:
        print("  [WARN] No hay best_model_checkpoint registrado; se usan los pesos finales.")
        return
    try:
        ref = load_model_fp32(ckpt, num_labels, problem_type, id2label, label2id)
        trainer.model.load_state_dict(ref.state_dict(), strict=True)
        del ref
        print(f"  Mejor checkpoint restaurado explícitamente: {ckpt}")
    except Exception as e:
        print(f"  [WARN] Restauración explícita fallida ({type(e).__name__}: {e}); se usa la del Trainer.")
