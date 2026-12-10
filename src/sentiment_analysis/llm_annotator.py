"""Multi-LLM batch sentiment annotator with checkpointing and structured JSON output."""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.sentiment_analysis.sentiment import LABELS, normalize_label

PENDING_LABEL = "pending"
GEMINI_503_BACKOFF_SECONDS = (15, 30, 60, 120, 180)
GEMINI_MAX_CONCURRENCY = 1  # Request dikirim sekuensial (1 batch pada satu waktu)


class ServiceUnavailableError(RuntimeError):
    """Raised when an LLM endpoint (e.g. Gemini HTTP 503) stays unavailable after all retries."""


class QuotaExhaustedError(ServiceUnavailableError):
    """Kuota harian/bulanan kunci API habis (tidak ada gunanya menunggu beberapa detik)."""


class AuthError(RuntimeError):
    """API key ditolak (HTTP 401/403)."""


_DAILY_MARKERS = ("per day", "perday", "per_day", "tokens per day", "requests per day", "(tpd)", "(rpd)",
                  "daily", "neurons", "free allocation")


def _is_daily_quota(resp: "requests.Response | None", detail: str) -> bool:
    """Bedakan limit per menit (cukup tunggu sebentar) dari kuota harian habis (ganti kunci)."""
    text = (detail or "").lower()
    if any(m in text for m in _DAILY_MARKERS):
        return True
    wait = _extract_retry_after(resp) if resp is not None else None
    return wait is not None and wait > 120


def split_credentials(annotator: dict[str, Any]) -> list[dict[str, Any]]:
    """Pecah API key (dan base_url) yang dipisah koma menjadi daftar kredensial.

    Contoh .env:
        ANNOTATOR_3_API_KEY=gsk_akunA,gsk_akunB
        ANNOTATOR_2_API_KEY=tokenA,tokenB
        ANNOTATOR_2_BASE_URL=https://.../accounts/<ID_A>/ai/v1,https://.../accounts/<ID_B>/ai/v1
    Bila base_url hanya satu, dipakai untuk semua kunci. Bila jumlahnya sama, dipasangkan berurutan.
    """
    keys = [k.strip() for k in str(annotator.get("api_key", "")).split(",") if k.strip()]
    urls = [u.strip() for u in str(annotator.get("base_url", "")).split(",") if u.strip()]
    if not keys:
        return []
    if len(urls) > 1 and len(urls) != len(keys):
        raise EnvironmentError(
            f"Annotator {annotator['id']} ({annotator['name']}): jumlah BASE_URL ({len(urls)}) harus 1 "
            f"atau sama dengan jumlah API key ({len(keys)})."
        )
    creds = []
    for i, key in enumerate(keys):
        url = urls[i] if len(urls) > 1 else (urls[0] if urls else "")
        creds.append({**annotator, "api_key": key, "base_url": url, "key_index": i + 1, "n_keys": len(keys)})
    return creds

# Prompt FINAL = skenario 1 (dipakai untuk ketiga anotator). Revisi skenario 2 & 3 diuji pada sampel
# dan tidak meningkatkan kappa; lihat arsip/CATATAN.md.
SYSTEM_PROMPT = """Anda adalah anotator ahli analisis sentimen berbahasa Indonesia untuk komentar YouTube terkait wacana Pilpres 2029.

Tugas Anda: klasifikasikan SETIAP komentar ke tepat SATU label: "positif", "netral", atau "negatif".

=== PRINSIP UTAMA (PALING PENTING) ===
A. Nilai SIKAP penulis terhadap tokoh, pasangan, partai, pemerintah, lembaga (mis. survei), atau kondisi politik yang dibicarakan, BUKAN nada kata-katanya.
   Kalimat berbentuk doa/harapan tetap "negatif" bila isinya kritik, misalnya berharap tokoh lengser/kalah, atau mengeluhkan negara rusak, korupsi, dan ketidakadilan.
B. SIKAP DOMINAN: bila satu komentar berisi lebih dari satu sikap, pilih sikap yang menjadi inti pesan.
   - Inti komentar dukungan/pujian, sedangkan sindiran ke pihak lain hanya sampingan -> "positif".
   - Inti komentar kritik/penolakan/ejekan, sedangkan pujian hanya sampingan -> "negatif".
   - Bila benar-benar seimbang, ikuti bagian yang menjadi kesimpulan atau ajakan penulis.
C. Panjang komentar tidak menentukan label. Komentar pendek yang sikapnya jelas mengikuti sikapnya (mis. "luar biasa" -> positif, "ogah" -> negatif).
   "netral" hanya untuk komentar yang memang tidak menunjukkan sikap.

=== PEDOMAN LABEL ===
1. "positif":
   - Dukungan, pujian, harapan baik untuk tokoh/pasangan, doa/aamiin yang mendukung, ajakan memilih, rekomendasi tokoh, atau pembelaan.
   - Nama/nomor tokoh disertai dukungan, pilihan, atau slogan (mis. "X RI 1", "no 2 lah", "mending X", "yang pantas X dan Y").
   - Pujian atau persetujuan pendek yang jelas merujuk tokoh/isu yang dibahas (mis. "mantap", "luar biasa", "setuju banget").
   - Dukungan dengan syarat ringan tanpa hujatan (mis. "semoga X menang asal pemilunya jujur").

2. "negatif":
   - Kritik, penolakan, keluhan, kekecewaan, kemarahan, ejekan, makian, pesimisme, atau ketidakpercayaan terhadap tokoh, pemerintah, partai, survei, atau sistem politik.
   - Harapan agar tokoh lengser/kalah/tidak maju, atau keluhan tentang kondisi negara, walaupun dibungkus doa atau kata "semoga".
   - Sarkasme dan sindiran politik: pujian yang ironis, julukan mengejek, istilah sindiran seperti "konoha", "termul", "omon-omon" -> "negatif".
   - Penolakan atau sindiran dalam bahasa daerah (Jawa, Sunda, dll.) -> "negatif".
   - Pertanyaan retoris yang meremehkan (mis. "emang masih ada yang percaya?") -> "negatif".
   - Penolakan pendek (mis. "ogah", "jelas no", "gak ada selera", "males milih") -> "negatif".

3. "netral":
   - Pertanyaan informatif murni tanpa sindiran.
   - Fakta, analisis, atau prediksi tanpa dukungan maupun serangan.
   - Sikap tidak memihak (mis. "siapa pun yang menang tidak masalah").
   - Hanya menyebut nama tokoh atau angka tanpa sikap, spam, tawa, atau teks yang tidak bermakna/terlalu ambigu.

=== CONTOH KALIBRASI (kalimat rekaan, X dan Y = nama tokoh) ===
- "dukung pak X jadi presiden 2029, semoga amanah" -> "positif"
- "aamiin semoga beliau sehat dan terpilih" -> "positif"
- "luar biasa pak, lanjutkan" -> "positif"
- "tetap pilih X, yang lain cuma pencitraan" -> "positif" (inti: dukungan untuk X)
- "X paling layak, beda sama Y yang cuma janji doang" -> "positif" (inti: dukungan untuk X)
- "semoga cepat lengser biar negara ini nggak makin hancur" -> "negatif" (harapan berisi kritik)
- "X memang ramah, tapi programnya gak ada yang jalan, cuma bisa ngomong" -> "negatif" (inti: kritik)
- "hebat sekali, janji kampanye tinggal kenangan" -> "negatif" (sarkasme)
- "survei bayaran, siapa juga yang percaya" -> "negatif"
- "ogah milih yang itu-itu lagi" -> "negatif"
- "embung milih nu kitu deui" -> "negatif" (Sunda: tidak mau memilih yang seperti itu lagi)
- "emang masih ada yang mau milih dia?" -> "negatif"
- "pemilunya tanggal berapa ya?" -> "netral"
- "kalau lihat survei sekarang, X dan Y yang paling kuat" -> "netral"
- "siapa pun yang menang yang penting rakyat sejahtera" -> "netral"
- "X sama Y" -> "netral" (hanya menyebut nama)
- "pertamax gan" -> "netral" (spam, tidak ada sikap)

=== FORMAT OUTPUT ===
Kembalikan HANYA objek JSON valid tanpa teks tambahan di luar JSON, dengan format:
{"results": [{"comment_id": "<id>", "label": "positif|netral|negatif"}, ...]}
Pastikan SEMUA comment_id dari input muncul tepat satu kali di output."""


CONTEXT_NOTE = (
    "Setiap item memuat \"judul_video\" (judul video tempat komentar ditulis) dan, bila komentar adalah balasan, "
    "\"membalas\" (komentar yang dibalas). Pakai keduanya HANYA sebagai konteks untuk memahami maksud komentar; "
    "label yang diberikan adalah sikap penulis pada \"text\".\n"
)


def _build_user_prompt(batch: list[dict[str, str]]) -> str:
    payload = []
    for item in batch:
        row = {"comment_id": item["comment_id"]}
        for key in ("judul_video", "membalas"):
            if item.get(key):
                row[key] = item[key]
        row["text"] = item["text"]
        payload.append(row)
    has_context = any("judul_video" in r or "membalas" in r for r in payload)
    return (
        (CONTEXT_NOTE if has_context else "")
        + "Klasifikasikan sentimen komentar berikut, kembalikan HANYA JSON `results`:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def _endpoint_url(annotator: dict[str, Any]) -> str:
    base_url = annotator["base_url"].rstrip("/")
    if annotator["provider"].lower() == "gemini":
        return f"{base_url}/models/{annotator['model']}:generateContent"
    return f"{base_url}/chat/completions"


def _sanitize_error_text(text: str, api_key: str) -> str:
    cleaned = text[:300]
    if api_key:
        cleaned = cleaned.replace(api_key, "***")
    return cleaned


def _parse_duration_seconds(raw: str | None) -> float | None:
    """Parse seconds from Retry-After or duration strings like '14.3s', '1m12.5s', '500ms'."""
    if not raw:
        return None
    s = raw.strip().lower()
    try:
        val = float(s)
        return val if val >= 0 else None
    except ValueError:
        pass
    m_min_sec = re.search(r"(?:(\d+(?:\.\d+)?)m)?\s*(\d+(?:\.\d+)?)s\b", s)
    if m_min_sec:
        mins = float(m_min_sec.group(1) or 0.0)
        secs = float(m_min_sec.group(2))
        return mins * 60.0 + secs
    m_ms = re.search(r"(\d+(?:\.\d+)?)ms\b", s)
    if m_ms:
        return float(m_ms.group(1)) / 1000.0
    return None


def _extract_retry_after(resp: requests.Response | None) -> float | None:
    """Extract server-requested wait time (seconds) from HTTP 429 headers or error body."""
    if resp is None:
        return None
    for header in ("Retry-After", "retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        wait = _parse_duration_seconds(resp.headers.get(header))
        if wait is not None and wait > 0:
            return wait
    body = resp.text or ""
    m = re.search(r"try again in\s+((?:\d+(?:\.\d+)?m)?\s*\d+(?:\.\d+)?(?:ms|s))", body, flags=re.IGNORECASE)
    if m:
        return _parse_duration_seconds(m.group(1))
    return None


def _get_runtime_profile(
    annotator: dict[str, Any],
    requested_batch_size: int | None,
    requested_delay: float | None,
) -> dict[str, Any]:
    """Read batch size, delay, text length, and TPM budget from annotator config (with optional CLI override)."""
    batch_size = requested_batch_size if requested_batch_size is not None else int(annotator.get("batch_size", 40))
    min_delay = requested_delay if requested_delay is not None else float(annotator.get("request_delay", 3.0))
    return {
        "batch_size": max(1, batch_size),
        "min_delay": max(0.0, min_delay),
        "tpm_budget": int(annotator.get("tpm_budget", 0)),
        "max_text_chars": int(annotator.get("max_text_chars", 450)),
        "concurrency": GEMINI_MAX_CONCURRENCY,
    }


def _extract_json_object(raw_text: Any) -> Any:
    """Parse JSON dari respons LLM (objek atau array), membuang markdown fence bila ada.

    Beberapa provider (mis. Cloudflare Workers AI) bisa mengembalikan `content` yang sudah
    berupa objek, bukan string; kasus itu langsung dikembalikan apa adanya.
    """
    if isinstance(raw_text, (dict, list)):
        return raw_text
    text = str(raw_text).strip()
    fence = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, flags=re.DOTALL)
    if fence:
        return json.loads(fence.group(1).strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Ambil blok JSON terluar: objek {...} atau array [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = text.find(open_ch), text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("Respons LLM bukan JSON yang valid.")


def _label_pairs(data: Any, depth: int = 0) -> list[tuple[str, Any]]:
    """Ambil pasangan (comment_id, label) dari berbagai bentuk JSON yang lazim dikembalikan LLM.

    Didukung:
      {"results": [{"comment_id": "1", "label": "positif"}, ...]}   (format yang diminta)
      [{"comment_id": "1", "label": "positif"}, ...]                  (array tanpa pembungkus)
      {"result"|"labels"|"data"|"output"|"response": ...}             (nama kunci lain)
      {"results": "<string JSON>"}                                    (JSON di dalam string)
      {"1": "positif", "2": "negatif"}                                (peta id -> label)
      {"comment_id": "1", "label": "positif"}                         (satu objek)
    """
    if depth > 3:
        return []
    if isinstance(data, str):
        try:
            return _label_pairs(_extract_json_object(data), depth + 1)
        except ValueError:
            return []
    if isinstance(data, list):
        pairs = []
        for entry in data:
            if isinstance(entry, dict):
                cid = entry.get("comment_id", entry.get("id"))
                lbl = entry.get("label", entry.get("sentiment", entry.get("sentimen")))
                if cid is not None and lbl is not None:
                    pairs.append((str(cid).strip(), lbl))
        return pairs
    if isinstance(data, dict):
        if "comment_id" in data and ("label" in data or "sentiment" in data):
            return _label_pairs([data], depth + 1)
        for key in ("results", "result", "labels", "data", "output", "response", "annotations"):
            if key in data:
                found = _label_pairs(data[key], depth + 1)
                if found:
                    return found
        # Peta langsung id -> label
        if data and all(isinstance(v, str) for v in data.values()):
            return [(str(k).strip(), v) for k, v in data.items()]
        # Kunci lain yang berisi list objek
        for v in data.values():
            if isinstance(v, (list, dict, str)):
                found = _label_pairs(v, depth + 1)
                if found:
                    return found
    return []


def _parse_batch_response(raw_text: Any, expected_ids: set[str]) -> dict[str, str]:
    data = _extract_json_object(raw_text)
    pairs = _label_pairs(data)
    if not pairs:
        raise ValueError("Format JSON tidak dikenali (tidak ada pasangan comment_id-label).")
    parsed: dict[str, str] = {}
    for cid, raw_label in pairs:
        lbl = normalize_label(raw_label)
        if cid in expected_ids and lbl in LABELS:
            parsed[cid] = lbl
    return parsed


def _call_gemini_api(
    annotator: dict[str, Any],
    user_prompt: str,
    batch_len: int = 10,
    timeout: int = 120,
) -> tuple[str, int]:
    url = _endpoint_url(annotator)
    api_key = annotator["api_key"]
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "maxOutputTokens": min(4096, max(512, batch_len * 45 + 200)),
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    # Some Gemini models reject thinkingBudget=0; retry once without thinkingConfig
    if resp.status_code == 400 and "thinking" in resp.text.lower():
        payload["generationConfig"].pop("thinkingConfig", None)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {body}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        text = "".join(p.get("text", "") for p in parts)
    total_tokens = int(body.get("usageMetadata", {}).get("totalTokenCount", 0) or 0)
    return text, total_tokens


def _call_openai_compatible_api(
    annotator: dict[str, Any],
    user_prompt: str,
    batch_len: int = 20,
    timeout: int = 120,
    json_mode: bool = True,
) -> tuple[str, int]:
    url = _endpoint_url(annotator)
    headers = {
        "Authorization": f"Bearer {annotator['api_key']}",
        "Content-Type": "application/json",
    }
    max_tokens = min(3500, max(512, batch_len * 25 + 250))  # ID pendek -> output ~15 token/komentar
    max_tokens += int(annotator.get("extra_output_tokens", 0))  # ruang tambahan untuk model reasoning
    payload: dict[str, Any] = {
        "model": annotator["model"],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    extra = dict(annotator.get("extra_params") or {})
    payload.update(extra)
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    # Parameter tambahan (mis. reasoning_effort) ditolak provider -> kirim ulang tanpa parameter itu
    if resp.status_code == 400 and extra and any(k in resp.text for k in extra):
        for k in extra:
            payload.pop(k, None)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    # Fallback bila provider/model menolak response_format=json_object
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"API returned no choices: {body}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):  # sebagian model mengembalikan potongan konten
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if not content:
        raise RuntimeError(f"Empty message content from {annotator['name']}: {body}")
    total_tokens = int(body.get("usage", {}).get("total_tokens", 0) or 0)
    return content, total_tokens


# Anotator yang keluarannya rusak dalam mode JSON paksa (mis. Llama di Cloudflare kadang mengembalikan
# '{"results":":[{"}'). Setelah sekali gagal parse, anotator itu dipanggil tanpa response_format
# dan JSON dibaca dari teks biasa oleh parser yang toleran.
_NO_JSON_MODE: set[str] = set()


def call_llm_batch(
    annotator: dict[str, Any],
    batch: list[dict[str, str]],
    max_retries: int = 5,
    base_backoff: float = 3.0,
    return_usage: bool = False,
) -> dict[str, str] | tuple[dict[str, str], int]:
    """Send a batch of comments sequentially (concurrency=1) with retry + backoff + Retry-After.

    - HTTP 503 (Gemini): backoff 15, 30, 60, 120, 180 detik + random jitter, maks 5 retry.
    - HTTP 429 (Groq/dll): patuhi `Retry-After` / waktu tunggu server (+ margin), fallback exponential backoff.
    - Logging endpoint & model ID tanpa pernah mencetak API key.
    """
    provider = annotator["provider"].lower()
    endpoint = _endpoint_url(annotator)
    model_id = annotator["model"]
    # comment_id YouTube panjang (26-50 karakter) dan harus diulang di output -> boros output token.
    # Kirim ID pendek per batch ("1", "2", ...), lalu petakan kembali ke comment_id asli.
    local_to_real = {str(i): item["comment_id"] for i, item in enumerate(batch, start=1)}
    local_batch = [{**item, "comment_id": local} for local, item in zip(local_to_real, batch)]
    expected_ids = set(local_to_real)
    user_prompt = _build_user_prompt(local_batch)

    last_error: Exception | None = None
    last_status: int = 0
    for retry_idx in range(max_retries + 1):
        try:
            if provider == "gemini":
                raw_text, total_tokens = _call_gemini_api(annotator, user_prompt, batch_len=len(batch))
            elif provider == "openai_compatible":
                raw_text, total_tokens = _call_openai_compatible_api(
                    annotator, user_prompt, batch_len=len(batch),
                    json_mode=annotator["name"] not in _NO_JSON_MODE and annotator.get("json_mode", True))
            else:
                raise ValueError(f"Provider tidak dikenal: {provider} (pakai 'gemini' atau 'openai_compatible')")
            try:
                parsed_local = _parse_batch_response(raw_text, expected_ids)
                if not parsed_local:
                    raise ValueError("Tidak ada label valid yang berhasil diparse dari respons LLM.")
            except (ValueError, json.JSONDecodeError) as parse_exc:
                if provider == "openai_compatible" and annotator["name"] not in _NO_JSON_MODE:
                    _NO_JSON_MODE.add(annotator["name"])
                    print(f"  [info] {annotator['name']}: keluaran mode JSON rusak, "
                          "percobaan berikutnya tanpa response_format (JSON dibaca dari teks).")
                # Tampilkan potongan respons mentah supaya format yang salah mudah dilihat
                snippet = re.sub(r"\s+", " ", str(raw_text))[:220]
                raise ValueError(f"{parse_exc} | potongan respons: {snippet!r}") from parse_exc
            parsed = {local_to_real[k]: v for k, v in parsed_local.items()}
            return (parsed, total_tokens) if return_usage else parsed
        except requests.HTTPError as exc:
            last_error = exc
            status = exc.response.status_code if exc.response is not None else 0
            last_status = status
            detail = _sanitize_error_text(
                exc.response.text if exc.response is not None else str(exc),
                annotator.get("api_key", ""),
            )
            if status in (401, 403) or "organization_restricted" in (detail or "").lower():
                raise AuthError(
                    f"[{annotator['name']}] Autentikasi gagal (HTTP {status}) | "
                    f"endpoint={endpoint} | model={model_id}\nDetail: {detail}"
                ) from exc
            # Cek pesan error LENGKAP (detail di atas dipotong 300 karakter; info "PerDay" Gemini ada di akhir)
            full_text = exc.response.text if exc.response is not None else str(exc)
            if status == 429 and _is_daily_quota(exc.response, full_text):
                raise QuotaExhaustedError(
                    f"[{annotator['name']}] Kuota harian habis (HTTP 429) | model={model_id}\nDetail: {detail}"
                ) from exc
            if retry_idx >= max_retries:
                break
            if status == 503:
                base_wait = GEMINI_503_BACKOFF_SECONDS[min(retry_idx, len(GEMINI_503_BACKOFF_SECONDS) - 1)]
                jitter = random.uniform(1.0, 5.0)
                wait = base_wait + jitter
                print(
                    f"  [retry {retry_idx + 1}/{max_retries}] {annotator['name']} HTTP 503 | "
                    f"model={model_id} | endpoint={endpoint}\n"
                    f"    Detail: {detail}\n"
                    f"    Tunggu {wait:.1f}s (base {base_wait}s + jitter {jitter:.1f}s)..."
                )
            elif status == 429:
                server_wait = _extract_retry_after(exc.response)
                if server_wait is not None:
                    jitter = random.uniform(1.0, 3.0)
                    wait = server_wait + jitter
                    reason = f"Retry-After server {server_wait:.1f}s + jitter {jitter:.1f}s"
                else:
                    base_wait = GEMINI_503_BACKOFF_SECONDS[min(retry_idx, len(GEMINI_503_BACKOFF_SECONDS) - 1)]
                    jitter = random.uniform(1.0, 5.0)
                    wait = base_wait + jitter
                    reason = f"exponential backoff {base_wait}s + jitter {jitter:.1f}s"
                print(
                    f"  [retry {retry_idx + 1}/{max_retries}] {annotator['name']} HTTP 429 | "
                    f"model={model_id} | endpoint={endpoint}\n"
                    f"    Detail: {detail}\n"
                    f"    Tunggu {wait:.1f}s ({reason})..."
                )
            else:
                base_wait = base_backoff * (2 ** retry_idx)
                jitter = random.uniform(0.5, 3.0)
                wait = base_wait + jitter
                print(
                    f"  [retry {retry_idx + 1}/{max_retries}] {annotator['name']} HTTP {status} | "
                    f"model={model_id} | endpoint={endpoint}\n"
                    f"    Detail: {detail}\n"
                    f"    Tunggu {wait:.1f}s..."
                )
            time.sleep(wait)
        except Exception as exc:
            last_error = exc
            if retry_idx >= max_retries:
                break
            wait = base_backoff * (retry_idx + 1) + random.uniform(0.5, 2.5)
            print(
                f"  [retry {retry_idx + 1}/{max_retries}] {annotator['name']} error | "
                f"model={model_id} | endpoint={endpoint}: {exc}. Tunggu {wait:.1f}s..."
            )
            time.sleep(wait)

    if last_status in (503, 429):
        raise ServiceUnavailableError(
            f"[{annotator['name']}] HTTP {last_status} masih gagal setelah {max_retries} kali retry "
            f"(model={model_id}, endpoint={endpoint})."
        ) from last_error
    raise RuntimeError(
        f"[{annotator['name']}] Gagal setelah {max_retries} kali retry "
        f"(model={model_id}, endpoint={endpoint}): {last_error}"
    ) from last_error


def load_cache(cache_path: Path, include_pending: bool = False) -> dict[str, str]:
    """Load cached comment_id -> label mapping from checkpoint CSV.

    Secara default hanya mengembalikan komentar yang sudah berhasil dilabeli
    (positif/netral/negatif), sehingga komentar `pending` akan otomatis dicoba ulang saat resume.
    """
    if not cache_path.exists():
        return {}
    df = pd.read_csv(cache_path, dtype=str, encoding="utf-8-sig")
    if "comment_id" not in df or "label" not in df:
        return {}
    cache: dict[str, str] = {}
    for cid, lbl in zip(df["comment_id"], df["label"]):
        if not cid or pd.isna(cid):
            continue
        raw = str(lbl).strip().lower() if lbl is not None and not pd.isna(lbl) else ""
        if raw == PENDING_LABEL:
            if include_pending:
                cache[str(cid)] = PENDING_LABEL
            continue
        norm = normalize_label(raw)
        if norm in LABELS:
            cache[str(cid)] = norm
    return cache


def save_cache(cache_path: Path, cache: dict[str, str], model_name: str) -> None:
    """Persist checkpoint CSV atomically (menyimpan label berhasil maupun status pending)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        [
            {
                "comment_id": cid,
                "label": lbl,
                "status": PENDING_LABEL if lbl == PENDING_LABEL else "ok",
                "model": model_name,
            }
            for cid, lbl in cache.items()
        ]
    )
    tmp_path = cache_path.with_suffix(".tmp.csv")
    out.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    tmp_path.replace(cache_path)


def annotate_with_llm(
    df: pd.DataFrame,
    annotator: dict[str, Any],
    cache_path: Path,
    batch_size: int | None = None,
    request_delay: float | None = None,
) -> dict[str, str]:
    """Annotate all rows in `df` sequentially (concurrency=1) with per-batch CSV checkpointing.

    - Komentar yang sudah berhasil di cache tidak dikirim ulang.
    - Komentar yang sebelumnya `pending` atau belum ada otomatis diproses ulang saat resume.
    - Jika HTTP 503 tetap gagal setelah 5 retry, komentar yang tersisa ditandai `pending`,
      disimpan ke CSV, dan proses dilanjutkan ke anotator berikutnya tanpa crash.
    """
    if not annotator.get("api_key") or "masukkan_api_key" in annotator["api_key"].lower():
        raise EnvironmentError(
            f"API key untuk Annotator {annotator['id']} ({annotator['name']}) belum diisi di .env."
        )
    creds = split_credentials(annotator)
    key_pos = 0
    annotator = creds[0]

    profile = _get_runtime_profile(annotator, batch_size, request_delay)
    eff_batch_size = profile["batch_size"]
    eff_min_delay = profile["min_delay"]
    tpm_budget = profile["tpm_budget"]
    max_text_chars = profile["max_text_chars"]
    endpoint = _endpoint_url(annotator)

    full_cache = load_cache(cache_path, include_pending=True)
    completed_ids = {cid for cid, lbl in full_cache.items() if lbl in LABELS}
    target_ids = [str(cid) for cid in df["comment_id"]]
    todo_df = df[~df["comment_id"].astype(str).isin(completed_ids)].copy()

    done_before = sum(1 for cid in target_ids if cid in completed_ids)
    pending_before = sum(1 for cid in target_ids if full_cache.get(cid) == PENDING_LABEL)
    print(
        f"\n[Annotator {annotator['id']}: {annotator['name']} | model={annotator['model']}]\n"
        f"  endpoint={endpoint} | concurrency={profile['concurrency']} | "
        f"batch_size={eff_batch_size} | min_delay={eff_min_delay:.1f}s"
        + (f" | tpm_budget={tpm_budget}" if tpm_budget else "")
        + (f" | kunci API: {len(creds)}" if len(creds) > 1 else "")
        + f"\n  Selesai: {done_before}/{len(df)} | Pending (resume): {pending_before} | Akan diproses: {len(todo_df)}"
    )

    def next_key(reason: Exception) -> bool:
        """Pindah ke kunci berikutnya. False bila semua kunci sudah dicoba."""
        nonlocal key_pos, annotator
        if key_pos + 1 >= len(creds):
            return False
        key_pos += 1
        annotator = creds[key_pos]
        first_line = str(reason).splitlines()[0]
        print(f"  [GANTI KUNCI] {first_line}\n  -> Memakai kunci #{annotator['key_index']}/{len(creds)} "
              f"(endpoint={_endpoint_url(annotator)}).")
        return True
    if todo_df.empty:
        return full_cache

    records = []
    for row in todo_df.to_dict("records"):
        rec = {"comment_id": str(row["comment_id"]), "text": str(row["text_light"])[:max_text_chars]}
        for key in ("judul_video", "membalas"):  # konteks opsional (--with-context)
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                rec[key] = val.strip()
        records.append(rec)

    total_batches = (len(records) + eff_batch_size - 1) // eff_batch_size
    for idx in range(0, len(records), eff_batch_size):
        batch_num = idx // eff_batch_size + 1
        batch = records[idx : idx + eff_batch_size]
        t0 = time.monotonic()
        try:
            while True:
                try:
                    parsed, tokens_used = call_llm_batch(annotator, batch, max_retries=5, return_usage=True)
                    break
                except (QuotaExhaustedError, AuthError) as exc:
                    if not next_key(exc):
                        if isinstance(exc, AuthError):
                            raise
                        raise ServiceUnavailableError(f"Semua kunci ({len(creds)}) kuota hariannya habis. "
                                                      f"{str(exc).splitlines()[0]}") from exc
            full_cache.update(parsed)

            # Retry missing items in smaller sub-batch once if LLM skipped any IDs
            missing = [item for item in batch if item["comment_id"] not in parsed]
            if missing:
                print(f"  Batch {batch_num}: {len(missing)} komentar terlewat, mengulang khusus yang terlewat...")
                time.sleep(eff_min_delay)
                try:
                    retry_parsed, retry_tokens = call_llm_batch(
                        annotator, missing, max_retries=5, return_usage=True
                    )
                    tokens_used += retry_tokens
                    full_cache.update(retry_parsed)
                except ServiceUnavailableError as exc:
                    for item in missing:
                        if full_cache.get(item["comment_id"]) not in LABELS:
                            full_cache[item["comment_id"]] = PENDING_LABEL
                    save_cache(cache_path, full_cache, annotator["model"])
                    print(f"  [PENDING] {exc} Komentar yang terlewat ditandai pending; lanjut ke anotator lain.")
                    return full_cache

            # Any IDs still missing after sub-batch retry are marked pending so next resume retries them
            for item in batch:
                if full_cache.get(item["comment_id"]) not in LABELS:
                    full_cache[item["comment_id"]] = PENDING_LABEL

            save_cache(cache_path, full_cache, annotator["model"])
            done_now = sum(1 for cid in target_ids if full_cache.get(cid) in LABELS)
            pending_now = sum(1 for cid in target_ids if full_cache.get(cid) == PENDING_LABEL)
            tok_info = f" | tokens={tokens_used}" if tokens_used else ""
            print(
                f"  Batch {batch_num}/{total_batches} tersimpan{tok_info} -> "
                f"{done_now}/{len(df)} selesai (pending: {pending_now})."
            )
            if batch_num < total_batches:
                elapsed = time.monotonic() - t0
                wait_sec = eff_min_delay
                if tpm_budget > 0 and tokens_used > 0:
                    needed_for_tpm = (tokens_used / tpm_budget) * 60.0 - elapsed
                    wait_sec = max(wait_sec, needed_for_tpm)
                if wait_sec > 0:
                    time.sleep(wait_sec)
        except ServiceUnavailableError as exc:
            # Mark failed batch and remaining unannotated items as pending, save immediately, continue pipeline
            for item in records[idx:]:
                if full_cache.get(item["comment_id"]) not in LABELS:
                    full_cache[item["comment_id"]] = PENDING_LABEL
            save_cache(cache_path, full_cache, annotator["model"])
            done_now = sum(1 for cid in target_ids if full_cache.get(cid) in LABELS)
            pending_now = sum(1 for cid in target_ids if full_cache.get(cid) == PENDING_LABEL)
            print(
                f"  [PENDING] {exc}\n"
                f"  -> {done_now} selesai & {pending_now} ditandai 'pending' di {cache_path.name}.\n"
                f"  -> Melanjutkan proses model anotator lainnya (jalankan ulang nanti untuk resume)."
            )
            return full_cache

    return full_cache
