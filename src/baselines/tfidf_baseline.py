#!/usr/bin/env python3
"""Reproducible text classification baseline; synthetic smoke test is NOT research."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def evaluate(frame, seed=42):
    if not {'text', 'label'} <= set(frame.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns")
    frame = frame[['text', 'label']].dropna().copy()
    if frame.empty or frame['label'].nunique() < 2:
        raise ValueError("At least two classes with nonempty data are required")
    labels = frame['label'].value_counts()
    if labels.min() < 2:
        raise ValueError("Each class needs at least two samples for stratified splitting")
    X_train, X_test, y_train, y_test = train_test_split(
        frame['text'].astype(str), frame['label'].astype(str),
        test_size=0.25, stratify=frame['label'].astype(str), random_state=seed
    )
    clf = Pipeline([
        ('vectorizer', TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ('classifier', LogisticRegression(max_iter=1000, random_state=seed))
    ])
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_test)
    return {
        'accuracy': float(accuracy_score(y_test, predictions)),
        'macro_f1': float(f1_score(y_test, predictions, average='macro', zero_division=0)),
        'macro_precision': float(precision_score(y_test, predictions, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_test, predictions, average='macro', zero_division=0)),
        'train_examples': int(len(X_train)),
        'test_examples': int(len(X_test)),
        'seed': int(seed),
        'baseline': 'tfidf-logistic-regression',
    }


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input-csv', type=Path)
    group.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.smoke_test:
        rows = []
        for i in range(40):
            rows.extend([
                {'text': f'bright positive example happy delight token{i}', 'label': 'positive'},
                {'text': f'dark negative example sad disappointment token{i}', 'label': 'negative'},
            ])
        frame = pd.DataFrame(rows)
    else:
        frame = pd.read_csv(args.input_csv)
    results = evaluate(frame, args.seed)
    if args.smoke_test:
        results['warning'] = 'SYNTHETIC SMOKE TEST — NOT SCIENTIFIC DATA'
    output = json.dumps(results, indent=2, sort_keys=True)
    print(output)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
