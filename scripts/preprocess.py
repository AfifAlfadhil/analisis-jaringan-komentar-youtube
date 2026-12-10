"""Create the text-enriched comment file used by NLP stages (BAB III 3.3 Proposal)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src.preprocessing.cleaning import clean_comments


def main() -> None:
    output = config.PREPROCESSING_PROCESSED_DIR / "comments_clean.csv"
    comments = clean_comments(config.RAW_COMMENTS_PATH, output)

    total = len(comments)
    n_sent = int(comments["keep_sentiment"].sum())
    n_topic = int(comments["keep_topic"].sum())
    summary = pd.DataFrame([
        {"kriteria": "Total komentar unik", "jumlah": total, "proporsi": 1.0},
        {"kriteria": "Lolos seleksi sentimen & tokoh (keep_sentiment, >= 2 token)", "jumlah": n_sent, "proporsi": n_sent / max(total, 1)},
        {"kriteria": "Dikeluarkan dari sentimen & tokoh (< 2 token / kosong)", "jumlah": total - n_sent, "proporsi": (total - n_sent) / max(total, 1)},
        {"kriteria": "Lolos seleksi topik BERTopic (keep_topic, >= 3 token & informatif)", "jumlah": n_topic, "proporsi": n_topic / max(total, 1)},
        {"kriteria": "Dikeluarkan dari topik (< 3 token / hanya stopword)", "jumlah": total - n_topic, "proporsi": (total - n_topic) / max(total, 1)},
    ])
    summary_path = config.PREPROCESSING_PROCESSED_DIR / "preprocessing_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Komentar diproses: {total} | keep_sentiment={n_sent} ({n_sent / total:.1%}) | keep_topic={n_topic} ({n_topic / total:.1%})")
    print(f"Tersimpan: {output} dan {summary_path}")


if __name__ == "__main__":
    main()
