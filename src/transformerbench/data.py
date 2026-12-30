"""Load a checksum-verified official training file; split without exact normalized duplicates."""
from pathlib import Path
import hashlib
import re
import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def load_training(path, config):
    path = Path(path)
    digest = sha256_bytes(path.read_bytes())
    if digest != config["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {digest}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != ["text", "category"]:
        raise ValueError("Unexpected source schema")
    if len(frame) != config["expected_rows"] or frame.category.nunique() != config["expected_classes"]:
        raise ValueError("Unexpected row/class count")
    frame = frame.rename(columns={"category": "label"})
    frame["id"] = ["banking77-train:%05d" % i for i in range(len(frame))]
    frame["group"] = frame.text.map(normalized).map(lambda x: sha256_bytes(x.encode("utf-8")))
    if frame.text.map(normalized).eq("").any() or frame.label.eq("").any():
        raise ValueError("Missing text or label")
    # Remove all conflicting normalized duplicates, then retain one identical-label representative.
    conflicts = frame.groupby("group").label.nunique()
    bad_groups = conflicts[conflicts > 1].index
    conflicting_rows = int(frame.group.isin(bad_groups).sum())
    clean = frame.loc[~frame.group.isin(bad_groups)].drop_duplicates("group").copy()
    audit = {"source_rows": len(frame), "conflicting_rows_removed": conflicting_rows,
             "same_label_duplicate_rows_removed": len(frame)-conflicting_rows-len(clean),
             "retained_rows": len(clean), "classes": clean.label.nunique(),
             "source_sha256": digest, "near_duplicate_audit": "pending"}
    return clean, audit


def split_training(frame, config):
    frac = config["fractions"]
    if abs(sum(frac.values()) - 1) > 1e-9 or min(frac.values()) <= 0:
        raise ValueError("Invalid split fractions")
    seed = config["split_seed"]
    def split(f, size):
        return train_test_split(f, test_size=size, random_state=seed, stratify=f.label)
    train, rest = split(frame, 1-frac["train"])
    cal, rest = split(rest, (frac["routing"]+frac["pilot"])/(1-frac["train"]))
    routing, pilot = split(rest, frac["pilot"]/(frac["routing"]+frac["pilot"]))
    parts = {"train": train, "calibration": cal, "routing": routing, "pilot": pilot}
    all_groups = pd.concat(parts.values()).group
    if all_groups.duplicated().any() or len(all_groups) != len(frame):
        raise ValueError("Duplicate groups or lost rows across partitions")
    if any(p.label.nunique() != frame.label.nunique() for p in parts.values()):
        raise ValueError("Class missing from partition")
    return {k: v.sort_values("id").reset_index(drop=True) for k,v in parts.items()}


def split_manifest(parts):
    return [{"id": row.id, "group": row.group, "partition": part}
            for part, frame in parts.items() for row in frame.itertuples()]
