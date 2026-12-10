"""
sentiment_analysis.py
=====================
Tahap 8 — Analisis sentimen berbasis 3 LLM Anotator + Fleiss' Kappa + Majority Vote:
  1) Gemini 3.5 Flash (Google)
  2) Llama 3.3 70B Instruct (Meta via Cloudflare Workers AI)
  3) Qwen 3.8 27B (Alibaba via Groq)

Cara pakai:
    python scripts/sentiment_analysis.py --pilot           # uji pilot 150 komentar
    python scripts/sentiment_analysis.py --sample-size 500 # sampel validasi 500 komentar, merata per komunitas
    python scripts/sentiment_analysis.py                   # full run 6.601 komentar
    python scripts/sentiment_analysis.py --annotator 1     # jalankan 1 anotator saja (1|2|3)
    python scripts/sentiment_analysis.py --aggregate-only  # hitung Fleiss' Kappa & Majority Vote dari cache

Input :
    data/processed/preprocessing/comments_clean.csv (filter: keep_sentiment == True)

Output:
    data/processed/sentiment_analysis/llm_cache/annotator_{1,2,3}_*.csv  (checkpoint per batch)
    data/processed/sentiment_analysis/sentiment_predictions.csv
        kolom: comment_id, video_id, author_id, annotator_1_label, annotator_2_label,
               annotator_3_label, sentiment, sentiment_source
    outputs/sentiment_analysis/sentiment_agreement.csv
        kolom: n_comments, fleiss_kappa, percent_agreement, interpretation, meets_target_85
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src.sentiment_analysis import llm_annotator as llm
from src.sentiment_analysis import sentiment as st


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tahap 8: Analisis Sentimen Multi-LLM + Fleiss' Kappa")
    parser.add_argument("--pilot", action="store_true", help="Jalankan uji pilot untuk cek Fleiss' Kappa")
    parser.add_argument("--pilot-size", type=int, default=config.SENTIMENT_SAMPLE_SIZE, help="Jumlah sampel pilot")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Sampel validasi berstrata per komunitas (memuat sampel pilot). Hasil: sample_*.csv")
    parser.add_argument("--with-context", action="store_true",
                        help="Sertakan judul video & komentar induk sebagai konteks. Cache & output terpisah "
                             "(llm_cache/konteks/, prefix konteks_), hasil aktif tidak tertimpa.")
    parser.add_argument("--annotator", type=int, choices=[1, 2, 3], help="Jalankan 1 anotator tertentu saja")
    parser.add_argument("--aggregate-only", action="store_true", help="Hanya agregasi dari cache tanpa panggil API")
    parser.add_argument("--batch-size", type=int, default=None, help="Override ukuran batch per request")
    parser.add_argument("--delay", type=float, default=None, help="Override jeda detik antar batch")
    return parser.parse_args()


CONTEXT_TITLE_CHARS = 150    # panjang maksimal judul video sebagai konteks
CONTEXT_PARENT_CHARS = 200   # panjang maksimal komentar induk sebagai konteks


def load_comments(with_context: bool = False) -> pd.DataFrame:
    path = config.PREPROCESSING_PROCESSED_DIR / "comments_clean.csv"
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}. Jalankan preprocess.py terlebih dahulu.")
    full = pd.read_csv(path, encoding="utf-8-sig", dtype={"comment_id": str, "parent_id": str})
    df = full[full["keep_sentiment"] == True].copy()  # noqa: E712
    df["comment_id"] = df["comment_id"].astype(str)
    df["text_light"] = df["text_light"].fillna("").astype(str)
    cols = ["comment_id", "video_id", "author_id", "text_light"]
    if with_context:
        videos = pd.read_csv(config.RAW_VIDEOS_PATH, encoding="utf-8-sig", usecols=["video_id", "title"])
        titles = dict(zip(videos["video_id"], videos["title"].fillna("").astype(str).str[:CONTEXT_TITLE_CHARS]))
        parents = dict(zip(full["comment_id"].astype(str), full["text_light"].fillna("").astype(str)))
        df["judul_video"] = df["video_id"].map(titles).fillna("")
        df["membalas"] = df["parent_id"].map(lambda p: parents.get(str(p), "")[:CONTEXT_PARENT_CHARS]
                                             if isinstance(p, str) and p else "")
        cols += ["judul_video", "membalas"]
    return df[cols].reset_index(drop=True)


def cache_file_for(annotator: dict) -> Path:
    return config.SENTIMENT_LLM_CACHE_DIR / f"annotator_{annotator['id']}_{annotator['name']}.csv"


def select_pilot_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    n = min(n, len(df))
    return df.sample(n=n, random_state=config.SENTIMENT_SEED).reset_index(drop=True)


SAMPLE_MIN_PER_COMMUNITY = 15   # minimal komentar per komunitas utama di sampel validasi


def select_stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Sampel validasi berstrata per komunitas, memuat seluruh sampel pilot (supaya label pilot terpakai ulang).

    Alokasi: tiap komunitas utama minimal SAMPLE_MIN_PER_COMMUNITY komentar (bila tersedia),
    sisa kuota dibagi proporsional terhadap jumlah komentar. Daftar ID disimpan ke
    data/processed/sentiment_analysis/sentiment_sample_ids.csv dan dipakai ulang pada run berikutnya,
    sehingga resume selalu memakai sampel yang sama.
    """
    ids_path = config.SENTIMENT_PROCESSED_DIR / "sentiment_sample_ids.csv"
    if ids_path.exists():
        saved = pd.read_csv(ids_path, dtype=str, encoding="utf-8-sig")
        if len(saved) == n:
            keep = set(saved["comment_id"])
            print(f"Memakai daftar sampel tersimpan: {ids_path.name} ({n} komentar).")
            return df[df["comment_id"].isin(keep)].reset_index(drop=True)
        print(f"[INFO] {ids_path.name} berisi {len(saved)} komentar, bukan {n}. Sampel baru dibuat.")

    comm_path = config.COMMUNITY_PROCESSED_DIR / "comments_with_community.csv"
    comm = pd.read_csv(comm_path, usecols=["comment_id", "community_id"], dtype=str, encoding="utf-8-sig")
    data = df.merge(comm, on="comment_id", how="left")
    data["community_id"] = data["community_id"].fillna("tanpa_interaksi")

    pilot_ids = set(select_pilot_sample(df, config.SENTIMENT_SAMPLE_SIZE)["comment_id"])
    sizes = data["community_id"].value_counts()
    pilot_n = data[data["comment_id"].isin(pilot_ids)]["community_id"].value_counts().reindex(sizes.index, fill_value=0)
    n = min(n, len(data))
    main = [g for g in sizes.index if re.fullmatch(r"C\d+", str(g))]
    other = [g for g in sizes.index if g not in main]

    # 1) Komunitas utama: proporsional, minimal SAMPLE_MIN_PER_COMMUNITY dan minimal jumlah pilotnya
    target = pd.Series(0, index=sizes.index)
    for g in main:
        prop = round(sizes[g] / sizes.sum() * n)
        target[g] = min(sizes[g], max(prop, SAMPLE_MIN_PER_COMMUNITY, pilot_n[g]))
    # 2) Sisa kuota untuk kelompok "kecil" & "tanpa_interaksi", proporsional terhadap ukurannya
    rest = n - int(target[main].sum())
    if other:
        tot = sizes[other].sum()
        for g in other:
            target[g] = min(sizes[g], max(pilot_n[g], int(rest * sizes[g] / tot)))
        biggest = sizes[other].idxmax()
        target[biggest] = min(sizes[biggest], max(pilot_n[biggest], target[biggest] + n - int(target.sum())))
    # 3) Bila masih lebih dari n (karena batas minimal), kurangi dari komunitas utama terbesar
    for g in sizes[main].sort_values(ascending=False).index.tolist() * 50:
        if target.sum() <= n:
            break
        if target[g] > max(SAMPLE_MIN_PER_COMMUNITY, pilot_n[g]):
            target[g] -= 1

    picked = []
    for g, k in target.items():
        grp = data[data["community_id"] == g]
        have = grp[grp["comment_id"].isin(pilot_ids)]
        rest = grp[~grp["comment_id"].isin(pilot_ids)]
        need = max(0, k - len(have))
        picked.append(have)
        picked.append(rest.sample(n=min(need, len(rest)), random_state=config.SENTIMENT_SEED))
    sample = pd.concat(picked)
    if len(sample) > n:
        print(f"[PERINGATAN] --sample-size {n} terlalu kecil: tiap komunitas utama minimal "
              f"{SAMPLE_MIN_PER_COMMUNITY} komentar + seluruh sampel pilot, sehingga sampel berisi {len(sample)} komentar.")
    sample[["comment_id", "community_id"]].to_csv(ids_path, index=False, encoding="utf-8-sig")
    print(f"Sampel berstrata dibuat: {len(sample)} komentar "
          f"({len(pilot_ids & set(sample['comment_id']))} dari sampel pilot) -> {ids_path.name}")
    print(sample["community_id"].value_counts().sort_index().to_string())
    return sample[df.columns].reset_index(drop=True)


def aggregate_and_save(df: pd.DataFrame, caches: dict[int, dict[str, str]], is_pilot: bool,
                       prefix: str = "pilot_") -> bool:
    """Return False (dan tidak menulis apa pun) bila masih ada label anotator yang pending."""
    annotator_cols = ["annotator_1_label", "annotator_2_label", "annotator_3_label"]

    out = df[["comment_id", "video_id", "author_id"]].copy()
    for idx, col in enumerate(annotator_cols, start=1):
        out[col] = out["comment_id"].map(caches.get(idx, {}))

    missing_counts = {
        col: int((out[col].isna() | (out[col] == llm.PENDING_LABEL)).sum())
        for col in annotator_cols
    }
    if any(missing_counts.values()):
        print("\n[INFO RESUME] Sebagian komentar masih pending / belum teranotasi:")
        for col, cnt in missing_counts.items():
            if cnt:
                print(f"  - {col}: {cnt} komentar pending")
        print("  -> Jalankan ulang perintah yang sama nanti untuk resume khusus yang pending.")
        print("\n[BERHENTI] Prediksi sentimen TIDAK ditulis agar file hasil sebelumnya tidak tertimpa "
              "label kosong. Pastikan API key di .env terisi dan ketiga anotator selesai.")
        return False

    # Resolusi Majority Vote
    sentiment_series, _ = st.resolve_majority_vote(
        out, annotator_cols, tie_breaker=config.SENTIMENT_TIE_BREAKER
    )
    out["sentiment"] = sentiment_series
    out["sentiment_source"] = "llm_majority_vote"

    # Metrik reliabilitas Fleiss' Kappa
    summary = st.compute_agreement_summary(
        out,
        annotator_cols,
        target_kappa=config.SENTIMENT_FLEISS_TARGET,
    )

    prefix = prefix if is_pilot else ("konteks_" if prefix.startswith("konteks") else "")
    if is_pilot:
        pilot_pred_path = config.SENTIMENT_OUTPUT_DIR / f"{prefix}predictions.csv"
        out.to_csv(pilot_pred_path, index=False, encoding="utf-8-sig")

        valid_all = out[out[annotator_cols].isin(st.LABELS).all(axis=1)]
        disagreements = valid_all[valid_all[annotator_cols].nunique(axis=1) > 1].merge(
            df[["comment_id", "text_light"]], on="comment_id", how="left"
        )
        dis_path = config.SENTIMENT_OUTPUT_DIR / f"{prefix}disagreements.csv"
        disagreements.to_csv(dis_path, index=False, encoding="utf-8-sig")
        print(f"\n[{prefix.rstrip('_').upper()}] Prediksi -> {pilot_pred_path} | Tidak kompak ({len(disagreements)} baris) -> {dis_path}")
    else:
        pred_path = config.SENTIMENT_PROCESSED_DIR / ("sentiment_predictions_konteks.csv" if prefix.startswith("konteks")
                                                      else "sentiment_predictions.csv")
        out.to_csv(pred_path, index=False, encoding="utf-8-sig")
        print(f"\nPrediksi sentimen disimpan -> {pred_path} ({len(out)} baris)")

    agr_path = config.SENTIMENT_OUTPUT_DIR / f"{prefix}sentiment_agreement.csv"
    pd.DataFrame([summary]).to_csv(agr_path, index=False, encoding="utf-8-sig")

    print("\n=== HASIL FLEISS' KAPPA ===")
    print(f"Jumlah komentar dievaluasi : {summary['n_comments']}")
    if summary["n_comments"] > 0:
        print(f"Fleiss' Kappa              : {summary['fleiss_kappa']:.4f} ({summary['interpretation']} - Landis & Koch, 1977)")
        print(f"Percent Agreement          : {summary['percent_agreement'] * 100:.2f}%")
        status = "MEMENUHI SYARAT (>= 0.85)" if summary["meets_target_85"] else "BELUM MEMENUHI SYARAT (< 0.85)"
        print(f"Status Target (>= 0.85)    : {status}")
    else:
        print("Fleiss' Kappa belum dapat dihitung (menunggu ketiga anotator memiliki hasil selesai).")
    return True


def main() -> None:
    args = parse_args()
    if args.with_context:
        config.SENTIMENT_LLM_CACHE_DIR = config.SENTIMENT_LLM_CACHE_DIR / "konteks"
        config.SENTIMENT_LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Mode KONTEKS: judul video & komentar induk disertakan. Cache -> {config.SENTIMENT_LLM_CACHE_DIR}")
    df = load_comments(with_context=args.with_context)
    prefix = "pilot_"
    if args.sample_size:
        df = select_stratified_sample(df, args.sample_size)
        prefix = "sample_"
        print(f"Mode SAMPEL VALIDASI aktif: {len(df)} komentar (berstrata per komunitas).")
    elif args.pilot:
        df = select_pilot_sample(df, args.pilot_size)
        print(f"Mode PILOT aktif: {len(df)} komentar sampel acak (seed={config.SENTIMENT_SEED}).")
    else:
        print(f"Mode FULL RUN: {len(df)} komentar (keep_sentiment == True).")

    annotators = config.LLM_ANNOTATORS
    if args.annotator is not None:
        annotators = [a for a in annotators if a["id"] == args.annotator]

    caches: dict[int, dict[str, str]] = {}
    for a in config.LLM_ANNOTATORS:
        caches[a["id"]] = llm.load_cache(cache_file_for(a), include_pending=True)

    if not args.aggregate_only:
        for a in annotators:
            try:
                caches[a["id"]] = llm.annotate_with_llm(
                    df=df,
                    annotator=a,
                    cache_path=cache_file_for(a),
                    batch_size=args.batch_size,
                    request_delay=args.delay,
                )
            except Exception as exc:
                print(
                    f"\n[PERINGATAN] Annotator {a['id']} ({a['name']}) berhenti sementara: {exc}\n"
                    "  -> Melanjutkan proses model anotator lainnya."
                )
                caches[a["id"]] = llm.load_cache(cache_file_for(a), include_pending=True)

    if args.annotator is not None and not args.aggregate_only:
        print(
            f"\nAnnotator {args.annotator} selesai di-cache. "
            "Jalankan annotator lainnya atau jalankan --aggregate-only setelah ketiganya selesai."
        )
        return

    if args.with_context:
        prefix = "konteks_" + prefix
    if not aggregate_and_save(df, caches, is_pilot=bool(args.pilot or args.sample_size), prefix=prefix):
        sys.exit(1)


if __name__ == "__main__":
    main()
