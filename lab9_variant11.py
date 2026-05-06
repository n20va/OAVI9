from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile

matplotlib.use("Agg")
plt.rcParams["font.family"] = "DejaVu Sans"

VARIANT = 11
LAB_TITLE = "Анализ шума"

FS = 22050
NOISE_ONLY_SECONDS = 0.5
TARGET_SNR_DB = 6.0

WINDOW = "hann"
N_PER_SEG = 2048
N_OVERLAP = 1536

DELTA_T = 0.1
DELTA_F = 50.0
TOP_MOMENTS = 12

FILTER_NAME = "НЧ-фильтр Баттерворта"
LOWPASS_ORDER = 6
LOWPASS_CUTOFF_HZ = 5000.0

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SRC_DIR = BASE_DIR / "src"
REPORT_PATH = BASE_DIR / "report.md"


@dataclass
class EnergyMoment:
    rank: int
    time_sec: float
    f_low: float
    f_high: float
    energy: float


def ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def adsr_envelope(n: int, fs: int, attack: float, decay: float, sustain_level: float, release: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float64) * sustain_level
    a = int(round(attack * fs))
    d = int(round(decay * fs))
    r = int(round(release * fs))

    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a, endpoint=False)

    d_start = min(a, n)
    d_end = min(a + d, n)
    if d_end > d_start:
        env[d_start:d_end] = np.linspace(1.0, sustain_level, d_end - d_start, endpoint=False)

    if r > 0 and r < n:
        rel_start = n - r
        env[rel_start:] = np.linspace(env[rel_start], 0.0, n - rel_start, endpoint=False)

    env[-1] = 0.0
    return env


def synth_note(freq: float, duration: float, fs: int) -> np.ndarray:
    """Пианино-подобная нота: ударная атака, затухание и несколько гармоник."""
    n = int(round(duration * fs))
    t = np.arange(n, dtype=np.float64) / fs

    harmonics = [1.0, 0.55, 0.32, 0.20, 0.12, 0.08]
    phases = [0.0, 0.3, 0.7, 1.1, 1.7, 2.0]
    y = np.zeros(n, dtype=np.float64)
    for i, (amp, phase) in enumerate(zip(harmonics, phases), start=1):
        # Высокие гармоники затухают быстрее, как у фортепиано.
        decay = np.exp(-t * (1.3 + 0.35 * i))
        y += amp * decay * np.sin(2.0 * np.pi * i * freq * t + phase)

    hammer_click = 0.018 * np.exp(-t * 120.0) * np.sin(2.0 * np.pi * 2800.0 * t)
    env = adsr_envelope(n, fs, attack=0.006, decay=0.16, sustain_level=0.30, release=0.18)
    return (y * env + hammer_click).astype(np.float64)


def synth_chord(freqs: list[float], duration: float, fs: int, weights: list[float] | None = None) -> np.ndarray:
    if weights is None:
        weights = [1.0] * len(freqs)
    notes = [w * synth_note(f, duration, fs) for f, w in zip(freqs, weights)]
    y = np.sum(notes, axis=0)
    peak = np.max(np.abs(y))
    if peak > 1e-12:
        y = y / peak
    return y.astype(np.float64)


def build_clean_track(fs: int) -> np.ndarray:
    # Пауза в начале нужна для оценки шума в "тишине".
    parts: list[np.ndarray] = [np.zeros(int(round(NOISE_ONLY_SECONDS * fs)), dtype=np.float64)]

    # Фортепианный фрагмент по мотиву П. И. Чайковского "Танец феи Драже"
    # из балета "Щелкунчик". Это не короткий тестовый сигнал, а отрывок
    # длительностью около двух минут для полноценной лабораторной обработки.
    theme = [
        ([1318.51, 659.25], 0.22),
        ([1174.66, 587.33], 0.22),
        ([1046.50, 523.25], 0.22),
        ([987.77, 493.88], 0.22),
        ([1046.50, 523.25], 0.30),
        ([1174.66, 587.33], 0.30),
        ([1318.51, 659.25], 0.42),
        ([1567.98, 783.99], 0.34),
        ([1396.91, 698.46], 0.24),
        ([1318.51, 659.25], 0.24),
        ([1174.66, 587.33], 0.28),
        ([1046.50, 523.25], 0.48),
        ([987.77, 493.88], 0.24),
        ([1046.50, 523.25], 0.24),
        ([1174.66, 587.33], 0.28),
        ([1318.51, 659.25], 0.60),
    ]
    continuation = [
        ([1760.00, 880.00], 0.24),
        ([1567.98, 783.99], 0.24),
        ([1396.91, 698.46], 0.24),
        ([1318.51, 659.25], 0.34),
        ([1174.66, 587.33], 0.24),
        ([1318.51, 659.25], 0.24),
        ([1396.91, 698.46], 0.28),
        ([1567.98, 783.99], 0.50),
        ([1318.51, 659.25], 0.22),
        ([1174.66, 587.33], 0.22),
        ([1046.50, 523.25], 0.30),
        ([987.77, 493.88], 0.44),
    ]
    bass_cycle = [
        [164.81, 196.00, 261.63],  # E minor-like
        [146.83, 196.00, 246.94],  # D/B coloring
        [130.81, 196.00, 261.63],  # C major-like
        [174.61, 220.00, 293.66],
    ]

    gap_short = np.zeros(int(round(0.025 * fs)), dtype=np.float64)
    gap_phrase = np.zeros(int(round(0.22 * fs)), dtype=np.float64)

    target_music_seconds = 120.0
    current_music_seconds = 0.0
    phrase_no = 0
    while current_music_seconds < target_music_seconds:
        phrase = theme if phrase_no % 2 == 0 else continuation
        transpose = [1.0, 2 ** (-2 / 12), 2 ** (3 / 12), 2 ** (-5 / 12)][phrase_no % 4]
        tempo = [1.00, 0.96, 1.04, 0.92][phrase_no % 4]
        phrase_gain = [0.82, 0.74, 0.88, 0.78][phrase_no % 4]

        for i, (freqs, d) in enumerate(phrase):
            duration = d * tempo
            if current_music_seconds + duration > target_music_seconds:
                duration = max(0.08, target_music_seconds - current_music_seconds)
            tfreqs = [f * transpose for f in freqs]
            right = synth_chord(tfreqs, duration, fs, weights=[0.85, 0.35])
            bass_freqs = [f * transpose for f in bass_cycle[(phrase_no + i // 2) % len(bass_cycle)]]
            if i % 2 == 0:
                bass = synth_chord(bass_freqs, duration, fs, weights=[0.36, 0.24, 0.18])
                note = phrase_gain * (0.78 * right + 0.30 * bass)
            else:
                note = phrase_gain * 0.82 * right
            parts.append(note)
            parts.append(gap_short)
            current_music_seconds += duration + (gap_short.size / fs)
            if current_music_seconds >= target_music_seconds:
                break

        parts.append(gap_phrase)
        current_music_seconds += gap_phrase.size / fs
        phrase_no += 1

    parts.append(np.zeros(int(round(0.50 * fs)), dtype=np.float64))
    clean = np.concatenate(parts)
    peak = np.max(np.abs(clean))
    if peak > 1e-12:
        clean = 0.95 * clean / peak
    return clean.astype(np.float64)

def add_white_noise(signal_clean: np.ndarray, target_snr_db: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # Оцениваем мощность только на активной части сигнала.
    active = np.abs(signal_clean) > 1e-4
    if np.any(active):
        p_signal = float(np.mean(signal_clean[active] ** 2))
    else:
        p_signal = float(np.mean(signal_clean**2) + 1e-12)

    p_noise = p_signal / (10.0 ** (target_snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(p_noise), size=signal_clean.shape).astype(np.float64)
    noisy = signal_clean + noise
    peak = np.max(np.abs(noisy))
    if peak > 1.0:
        noisy = noisy / peak
    return noisy.astype(np.float64), noise


def float_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return np.rint(x * 32767.0).astype(np.int16)


def write_wav(path: Path, data: np.ndarray, fs: int) -> None:
    wavfile.write(str(path), fs, float_to_int16(data))


def stft_power(x: np.ndarray, fs: int, nperseg: int, noverlap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, z = signal.stft(
        x,
        fs=fs,
        window=WINDOW,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    p = np.abs(z) ** 2
    return f, t, p


def power_to_db(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, eps))


def plot_spectrogram(f: np.ndarray, t: np.ndarray, p_db: np.ndarray, out_path: Path, title: str) -> None:
    f_plot = f.copy()
    if f_plot.size > 0 and f_plot[0] <= 0:
        f_plot[0] = max(1e-3, f_plot[1] * 0.5 if f_plot.size > 1 else 1.0)

    plt.figure(figsize=(10.5, 4.6))
    plt.pcolormesh(t, f_plot, p_db, shading="auto", cmap="magma")
    plt.yscale("log")
    plt.ylim(20.0, f_plot.max())
    plt.title(title)
    plt.xlabel("Время, с")
    plt.ylabel("Частота, Гц (лог. шкала)")
    cb = plt.colorbar()
    cb.set_label("Мощность, dB")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_waveforms(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    fs: int,
    out_path: Path,
) -> None:
    # Для двухминутного сигнала уменьшаем число точек только на графике,
    # сами WAV-файлы и расчеты остаются полноразмерными.
    max_points = 18000
    step = max(1, int(np.ceil(clean.size / max_points)))
    idx = np.arange(0, clean.size, step)
    t = idx.astype(np.float64) / fs
    plt.figure(figsize=(12, 5.2))
    plt.plot(t, noisy[idx], linewidth=0.8, alpha=0.8, label="Зашумленный")
    plt.plot(t, denoised[idx], linewidth=0.9, alpha=0.85, label="После фильтрации")
    plt.plot(t, clean[idx], linewidth=0.8, alpha=0.65, label="Эталон (чистый)")
    plt.xlabel("Время, с")
    plt.ylabel("Амплитуда")
    plt.title("Сравнение сигналов во временной области")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def compute_snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    noise = test - reference
    p_ref = float(np.mean(reference**2))
    p_noise = float(np.mean(noise**2))
    return 10.0 * np.log10((p_ref + 1e-15) / (p_noise + 1e-15))


def estimate_noise_rms(noisy: np.ndarray, fs: int, seconds: float) -> float:
    n = max(1, int(round(seconds * fs)))
    seg = noisy[:n]
    return float(np.sqrt(np.mean(seg**2)))


def find_high_energy_moments(
    x: np.ndarray,
    fs: int,
    delta_t: float,
    delta_f: float,
    top_k: int,
) -> list[EnergyMoment]:
    hop = int(round(delta_t * fs))
    nperseg = max(4096, hop * 2)
    nperseg = min(nperseg, len(x) - 1 if len(x) > 1 else 2)
    if nperseg <= hop:
        nperseg = min(len(x), max(hop + 1, 512))
    noverlap = max(0, nperseg - hop)

    f, t, p = stft_power(x, fs, nperseg=nperseg, noverlap=noverlap)

    band_edges = np.arange(0.0, fs / 2.0 + delta_f, delta_f)
    if band_edges[-1] < fs / 2.0:
        band_edges = np.append(band_edges, fs / 2.0)

    band_energy = np.zeros((len(band_edges) - 1, len(t)), dtype=np.float64)
    for bi in range(len(band_edges) - 1):
        low = band_edges[bi]
        high = band_edges[bi + 1]
        if bi == len(band_edges) - 2:
            mask = (f >= low) & (f <= high)
        else:
            mask = (f >= low) & (f < high)
        if np.any(mask):
            band_energy[bi, :] = p[mask, :].sum(axis=0)

    flat_indices = np.argsort(band_energy.ravel())[::-1]
    taken: list[tuple[int, int]] = []
    moments: list[EnergyMoment] = []

    # Исключаем почти одинаковые точки (близкие по времени и частоте).
    for idx in flat_indices:
        if len(moments) >= top_k:
            break
        bi = int(idx // band_energy.shape[1])
        ti = int(idx % band_energy.shape[1])

        close = False
        for tb, tt in taken:
            if abs(tb - bi) <= 1 and abs(tt - ti) <= 1:
                close = True
                break
        if close:
            continue

        taken.append((bi, ti))
        moments.append(
            EnergyMoment(
                rank=len(moments) + 1,
                time_sec=float(t[ti]),
                f_low=float(band_edges[bi]),
                f_high=float(band_edges[bi + 1]),
                energy=float(band_energy[bi, ti]),
            )
        )

    return moments


def save_moments_csv(path: Path, moments: list[EnergyMoment]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["rank", "time_sec", "f_low_hz", "f_high_hz", "energy"])
        for m in moments:
            writer.writerow([m.rank, f"{m.time_sec:.6f}", f"{m.f_low:.2f}", f"{m.f_high:.2f}", f"{m.energy:.8e}"])


def write_report(
    duration_sec: float,
    noisy_snr_db: float,
    denoised_snr_db: float,
    noise_rms: float,
    moments: list[EnergyMoment],
) -> None:
    lines: list[str] = []
    lines.append("# Лабораторная работа №9")
    lines.append("## Анализ шума")
    lines.append("")
    lines.append(f"### Вариант {VARIANT}")
    lines.append("")
    lines.append("### Исходные данные")
    lines.append("- Формат дорожки: WAV, моно")
    lines.append("- Тип дорожки: синтезированный фортепианный отрывок по мотиву П. И. Чайковского «Танец феи Драже»")
    lines.append(f"- Частота дискретизации: `{FS}` Гц")
    lines.append(f"- Длительность: `{duration_sec:.3f}` с")
    lines.append("- Спектрограмма: STFT с окном Ханна")
    lines.append(f"- Параметры STFT: `nperseg={N_PER_SEG}`, `noverlap={N_OVERLAP}`")
    lines.append(
        f"- Шумоподавление: {FILTER_NAME}, порядок `{LOWPASS_ORDER}`, частота среза `{LOWPASS_CUTOFF_HZ:.0f}` Гц"
    )
    lines.append(f"- Поиск максимумов энергии: `Δt={DELTA_T} с`, `Δf={int(DELTA_F)} Гц`")
    lines.append("")
    lines.append("### Формулы")
    lines.append("")
    lines.append("Кратковременное преобразование Фурье:")
    lines.append("")
    lines.append("```text")
    lines.append("X(m, k) = Σ x[n] * w[n - mR] * exp(-j 2π k n / N)")
    lines.append("```")
    lines.append("")
    lines.append("Спектрограмма мощности:")
    lines.append("")
    lines.append("```text")
    lines.append("P(m, k) = |X(m, k)|^2")
    lines.append("P_dB(m, k) = 10 * log10(P(m, k))")
    lines.append("```")
    lines.append("")
    lines.append("Оценка отношения сигнал/шум:")
    lines.append("")
    lines.append("```text")
    lines.append("SNR = 10 * log10( P_signal / P_noise )")
    lines.append("```")
    lines.append("")
    lines.append("Низкочастотная фильтрация:")
    lines.append("")
    lines.append("```text")
    lines.append("y[n] = LPF_Butterworth(x[n], f_c)")
    lines.append("```")
    lines.append("")
    lines.append("### 1. Подготовка сигнала")
    lines.append("")
    lines.append("- Эталонная (чистая) дорожка: `src/clean_reference.wav`")
    lines.append("- Зашумленная дорожка: `src/noisy_input.wav`")
    lines.append("- Восстановленная дорожка: `src/denoised_output.wav`")
    lines.append("- Временные формы сигналов: `src/waveforms_compare.png`")
    lines.append("")
    lines.append("![wave](src/waveforms_compare.png)")
    lines.append("")
    lines.append("### 2. Спектрограммы до и после подавления шума")
    lines.append("")
    lines.append("| До фильтрации | После фильтрации |")
    lines.append("|:-------------:|:----------------:|")
    lines.append("| ![sp_noisy](src/spectrogram_noisy.png) | ![sp_denoised](src/spectrogram_denoised.png) |")
    lines.append("")
    lines.append("### 3. Оценка уровня шума и качества подавления")
    lines.append("")
    lines.append("| Показатель | Значение |")
    lines.append("|:----------|---------:|")
    lines.append(f"| Оценка RMS шума (по начальному фрагменту {NOISE_ONLY_SECONDS:.1f} c) | `{noise_rms:.6f}` |")
    lines.append(f"| SNR до фильтрации | `{noisy_snr_db:.3f}` dB |")
    lines.append(f"| SNR после фильтрации | `{denoised_snr_db:.3f}` dB |")
    lines.append(f"| Прирост SNR | `{(denoised_snr_db - noisy_snr_db):.3f}` dB |")
    lines.append("")
    lines.append("### 4. Моменты времени с наибольшей энергией")
    lines.append("")
    lines.append(f"Поиск выполнен по окрестности `Δt={DELTA_T} с` и полосам `Δf={int(DELTA_F)} Гц`.")
    lines.append("")
    lines.append("| № | Время, с | Полоса, Гц | Энергия |")
    lines.append("|--:|---------:|-----------:|--------:|")
    for m in moments:
        lines.append(f"| {m.rank} | {m.time_sec:.3f} | {m.f_low:.0f}..{m.f_high:.0f} | {m.energy:.6e} |")
    lines.append("")
    lines.append("- Полная таблица: `src/high_energy_moments.csv`")
    lines.append("")
    lines.append("### Вывод")
    lines.append(
        "Для варианта 11 выполнен анализ шумовой аудиодорожки с фортепианным отрывком по мотиву П. И. Чайковского: построены спектрограммы STFT с окном Ханна, "
        "оценен уровень шума, применено шумоподавление НЧ-фильтром Баттерворта и выполнено сравнение качества по SNR. "
        "Также найдены временные интервалы и частотные полосы с максимальной энергией при заданных шагах Δt и Δf."
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_clean_dir(RESULTS_DIR)
    ensure_clean_dir(SRC_DIR)

    rng = np.random.default_rng(20260506 + VARIANT)

    clean = build_clean_track(FS)
    noisy, _ = add_white_noise(clean, TARGET_SNR_DB, rng)
    b_lpf, a_lpf = signal.butter(LOWPASS_ORDER, LOWPASS_CUTOFF_HZ / (FS / 2.0), btype="low")
    denoised = signal.filtfilt(b_lpf, a_lpf, noisy).astype(np.float64)

    # Приводим уровень денойз-сигнала для корректного сравнения.
    peak = max(1e-12, np.max(np.abs(denoised)))
    if peak > 1.0:
        denoised = denoised / peak

    noisy_snr_db = compute_snr_db(clean, noisy)
    denoised_snr_db = compute_snr_db(clean, denoised)
    noise_rms = estimate_noise_rms(noisy, FS, NOISE_ONLY_SECONDS)

    f_n, t_n, p_n = stft_power(noisy, FS, N_PER_SEG, N_OVERLAP)
    f_d, t_d, p_d = stft_power(denoised, FS, N_PER_SEG, N_OVERLAP)

    plot_spectrogram(f_n, t_n, power_to_db(p_n), RESULTS_DIR / "spectrogram_noisy.png", "Спектрограмма до шумоподавления")
    plot_spectrogram(
        f_d, t_d, power_to_db(p_d), RESULTS_DIR / "spectrogram_denoised.png", "Спектрограмма после шумоподавления"
    )
    plot_waveforms(clean, noisy, denoised, FS, RESULTS_DIR / "waveforms_compare.png")

    moments = find_high_energy_moments(denoised, FS, DELTA_T, DELTA_F, TOP_MOMENTS)
    save_moments_csv(RESULTS_DIR / "high_energy_moments.csv", moments)

    write_wav(RESULTS_DIR / "clean_reference.wav", clean, FS)
    write_wav(RESULTS_DIR / "noisy_input.wav", noisy, FS)
    write_wav(RESULTS_DIR / "denoised_output.wav", denoised, FS)

    summary = {
        "variant": VARIANT,
        "sample_rate_hz": FS,
        "duration_sec": round(clean.size / FS, 6),
        "noise_only_sec": NOISE_ONLY_SECONDS,
        "target_snr_db": TARGET_SNR_DB,
        "filter": {
            "name": FILTER_NAME,
            "order": LOWPASS_ORDER,
            "cutoff_hz": LOWPASS_CUTOFF_HZ,
        },
        "estimated_noise_rms": noise_rms,
        "snr_before_db": noisy_snr_db,
        "snr_after_db": denoised_snr_db,
        "snr_gain_db": denoised_snr_db - noisy_snr_db,
        "delta_t_sec": DELTA_T,
        "delta_f_hz": DELTA_F,
        "top_moments": [
            {
                "rank": m.rank,
                "time_sec": m.time_sec,
                "f_low_hz": m.f_low,
                "f_high_hz": m.f_high,
                "energy": m.energy,
            }
            for m in moments
        ],
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_report(
        duration_sec=clean.size / FS,
        noisy_snr_db=noisy_snr_db,
        denoised_snr_db=denoised_snr_db,
        noise_rms=noise_rms,
        moments=moments,
    )

    shutil.copytree(RESULTS_DIR, SRC_DIR, dirs_exist_ok=True)

    print("Лабораторная работа №9 выполнена.")
    print(f"Вариант: {VARIANT}")
    print(f"Частота дискретизации: {FS} Гц")
    print(f"Фильтр: {FILTER_NAME}, порядок={LOWPASS_ORDER}, fc={LOWPASS_CUTOFF_HZ:.0f} Гц")
    print(f"SNR до фильтрации: {noisy_snr_db:.3f} dB")
    print(f"SNR после фильтрации: {denoised_snr_db:.3f} dB")
    print(f"Прирост SNR: {(denoised_snr_db - noisy_snr_db):.3f} dB")
    print(f"Результаты: {RESULTS_DIR}")
    print(f"Отчет: {REPORT_PATH}")


if __name__ == "__main__":
    main()
