\
\
\
\


from pathlib import Path
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_path = script_dir.parent / "FFT_Python" / "sine_wave_10MHz_128.dat"
    plots_dir = script_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    gold_path = script_dir / "out.gold_N128.dat"
    summary_path = script_dir / "benchmark_results.txt"

    if not data_path.is_file():
        raise FileNotFoundError(f"Input signal file not found: {data_path}")


    signal = np.loadtxt(data_path, dtype=np.float64)
    n_samples = len(signal)
    if n_samples != 128:
        raise ValueError(f"Expected 128 samples, got {n_samples}")


    fs = 128e6
    t = np.arange(n_samples) / fs
    freqs = np.fft.fftfreq(n_samples, d=1.0 / fs)


    t0 = time.perf_counter()
    fft_result = np.fft.fft(signal)
    single_call_s = time.perf_counter() - t0

    magnitude = np.abs(fft_result)
    half_n = n_samples // 2
    pos_freqs_mhz = freqs[:half_n] / 1e6
    pos_mag = magnitude[:half_n]
    peak_bin = int(np.argmax(pos_mag))
    peak_freq_mhz = float(pos_freqs_mhz[peak_bin])
    peak_mag = float(pos_mag[peak_bin])


    neg_peak_bin = int(np.argmax(magnitude[half_n:]) + half_n)
    neg_peak_mag = float(magnitude[neg_peak_bin])


    with gold_path.open("w", encoding="utf-8", newline="\n") as fp:
        for i in range(n_samples):
            fp.write(f"{i}\t{fft_result[i].real:.8f}\t{fft_result[i].imag:.8f}\n")


    fig1, ax1 = plt.subplots(figsize=(9, 4.2))
    ax1.plot(
        t * 1e6,
        signal,
        color="#1f77b4",
        linewidth=1.6,
        marker="o",
        markersize=3.2,
        label="Input signal (N = 128)",
    )
    ax1.set_title(
        "Time-Domain Input Signal (sine_wave_10MHz_128.dat, clean)\n"
        "Fs = 128 MHz, 5 cycles in 128 samples (1.0 us window)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Time (us)", fontsize=10)
    ax1.set_ylabel("Amplitude", fontsize=10)
    ax1.set_xlim(0, t[-1] * 1e6 * 1.02)
    ax1.set_ylim(-1.18, 1.18)
    ax1.grid(True, linestyle="--", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)
    fig1.tight_layout()
    time_plot_path = plots_dir / "time_domain_signal.png"
    fig1.savefig(time_plot_path, dpi=300)
    plt.close(fig1)


    fig2, ax2 = plt.subplots(figsize=(9, 4.6))
    markerline, stemlines, baseline = ax2.stem(
        pos_freqs_mhz,
        pos_mag,
        linefmt="#1f77b4",
        markerfmt="o",
        basefmt="#666666",
    )
    plt.setp(markerline, markersize=4.0, color="#0d4f8b")
    plt.setp(stemlines, linewidth=1.3, color="#1f77b4")
    ax2.plot(
        pos_freqs_mhz,
        pos_mag,
        color="#1f77b4",
        alpha=0.28,
        linewidth=1.0,
    )
    ax2.annotate(
        f"Peak: Bin {peak_bin} ({peak_freq_mhz:.1f} MHz)\n|X[{peak_bin}]| = {peak_mag:.2f}",
        xy=(peak_freq_mhz, peak_mag),
        xytext=(peak_freq_mhz + 9.0, peak_mag - 8.0),
        fontsize=9.5,
        fontweight="bold",
        color="#b22222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f5", edgecolor="#b22222", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.4),
    )
    ax2.set_title(
        "Python 128-Point FFT Magnitude Spectrum (Single-Sided)\n"
        "Fs = 128 MHz, N = 128, df = 1.0 MHz/bin (clean input, no noise)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Frequency (MHz)", fontsize=10)
    ax2.set_ylabel("Magnitude |X[k]|", fontsize=10)
    ax2.set_xlim(-1, 64)
    ax2.set_ylim(-2, 74)
    ax2.grid(True, linestyle="--", alpha=0.55)
    fig2.tight_layout()
    spec_plot_path = plots_dir / "python_magnitude_spectrum.png"
    fig2.savefig(spec_plot_path, dpi=300)
    plt.close(fig2)


    summary_lines = [
        "SKEL4673 / SEEL4673 Project 2 - Python 128-Point FFT Benchmark Summary",
        "=" * 70,
        f"Input file          : {data_path}",
        f"Number of samples   : {n_samples}",
        f"Assumed Fs          : {fs / 1e6:.1f} MHz (matches starter FFT_128.py; df = 1.0 MHz/bin)",
        "Note on frequency   : Input contains 5 cycles in 128 samples -> 5.0 MHz at Fs=128 MHz",
        "                      (equivalent to 10.0 MHz if Fs = 256 MHz).",
        "Noise added         : None (clean input for deterministic HLS comparison)",
        "",
        "Execution Time (single run of np.fft.fft, 128-point):",
        f"  Seconds                       : {single_call_s:.9f} s",
        f"  Milliseconds                  : {single_call_s * 1e3:.6f} ms",
        f"  Microseconds                  : {single_call_s * 1e6:.3f} us",
        "",
        "Spectral Peaks:",
        f"  Positive freq peak  : bin {peak_bin:3d} ({peak_freq_mhz:.1f} MHz at Fs=128 MHz), "
        f"|X[{peak_bin}]| = {peak_mag:.6f}, "
        f"val = {fft_result[peak_bin].real:+.6f} {fft_result[peak_bin].imag:+.6f}j",
        f"  Negative freq peak  : bin {neg_peak_bin:3d}, "
        f"|X[{neg_peak_bin}]| = {neg_peak_mag:.6f}, "
        f"val = {fft_result[neg_peak_bin].real:+.6f} {fft_result[neg_peak_bin].imag:+.6f}j",
        "",
        "Generated Files:",
        f"  Golden FFT output   : {gold_path}",
        f"  Time-domain plot    : {time_plot_path}",
        f"  Magnitude plot      : {spec_plot_path}",
        "",
    ]
    summary_text = "\n".join(summary_lines)
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
