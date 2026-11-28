"""Sanity gates run automatically after training (G1-G4) and holdout evaluation (G5-G6).

Corn-only revision: G6 compares against outputs/reports/corn/split_lock.json (frozen before training).

See outputs/reports/final_benchmark_plan.md §6.4. A failed *blocking* gate means the result must
not be used as-is (the plan's §9 scenarios say what to do); G3 is the thesis's own 95% target and
is reported, never treated as a bug.
"""

import math
import os

LN2 = math.log(2)
SPLIT_LOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                          "outputs", "reports", "corn", "split_lock.json")


def _gate(passed, detail, blocking=True):
    return {"passed": bool(passed), "blocking": blocking, "detail": detail}


def training_gates(history, val_targets, max_epochs):
    """G1-G4 from a ModelTrainer history and the validation split's labels."""
    vl, va = history["val_loss"], history["val_acc"]
    best = min(range(len(vl)), key=vl.__getitem__)
    best_loss, best_acc = vl[best], va[best]
    shares = [val_targets.count(c) / len(val_targets) for c in (0, 1)]

    near_share = any(abs(best_acc - s) <= 0.01 for s in shares)
    near_ln2 = abs(best_loss - LN2) <= 0.02
    capped = len(vl) >= max_epochs and best + 1 == len(vl)
    target_epoch = next((i + 1 for i, a in enumerate(va) if a >= 0.95), None)

    return {
        "G1_no_collapse": _gate(
            not (near_share or near_ln2),
            f"val acc at best epoch {best_acc:.4f} (class shares {shares[0]:.4f}/{shares[1]:.4f}), "
            f"best val loss {best_loss:.4f} (ln2 = {LN2:.4f})"),
        "G2_learned": _gate(best_loss < 0.20, f"best val loss {best_loss:.4f} (must be < 0.20)"),
        "G3_thesis_target": _gate(
            target_epoch is not None,
            f"first epoch with val acc >= 95%: {target_epoch}" if target_epoch else "never reached 95% val acc",
            blocking=False),
        "G4_not_undertrained": _gate(
            not capped,
            f"{len(vl)} epochs run, best epoch {best + 1}"
            + (" -- hit the epoch cap while still improving (scenario S2)" if capped else "")),
    }


def holdout_gates(y_true, y_pred, test_fingerprint, expected_fingerprint):
    """G5 (both classes recalled) and G6 (same test set as the split frozen before any training)."""
    recalls = []
    for c in (0, 1):
        idx = [i for i, t in enumerate(y_true) if t == c]
        recalls.append(sum(y_pred[i] == c for i in idx) / len(idx) if idx else float("nan"))

    if expected_fingerprint is None:
        same_set, detail = False, "no split lock (run preprocessing --lock-split before training)"
    else:
        same_set = test_fingerprint == expected_fingerprint
        detail = f"fingerprint {'matches' if same_set else 'DIFFERS from'} the split lock"
        if os.path.isfile(SPLIT_LOCK):
            import json
            with open(SPLIT_LOCK, encoding="utf-8") as f:
                reference = json.load(f).get("test_y_true")
            if reference is not None:
                same_labels = list(y_true) == reference
                same_set = same_set and same_labels
                detail += f"; y_true {'matches' if same_labels else 'DIFFERS from'} the lock"

    return {
        "G5_both_classes": _gate(min(recalls) >= 0.80,
                                 f"healthy recall {recalls[0]:.4f}, diseased recall {recalls[1]:.4f} (both >= 0.80)"),
        "G6_same_test_set": _gate(same_set, detail),
    }


def failed_blocking(gate_results):
    return [name for name, g in gate_results.items() if g["blocking"] and not g["passed"]]


def print_gates(label, gate_results):
    for name, g in gate_results.items():
        status = "PASS" if g["passed"] else ("FAIL" if g["blocking"] else "NOTE")
        print(f"  [{status}] {label} {name}: {g['detail']}")
    failed = failed_blocking(gate_results)
    if failed:
        print(f"  GATE FAILURE {label}: {', '.join(failed)} -- see final_benchmark_plan.md section 9 before using this result.")
