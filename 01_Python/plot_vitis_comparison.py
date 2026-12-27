\
\
\
\


import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    default_vitis = script_dir.parent / "02_HLS_Baseline" / "out.vitis_N128.dat"
    default_gold = script_dir / "out.gold_N128.dat"
    plots_dir = script_dir / "plots"

    parser = argparse.ArgumentParser(
        description="Plot Vitis HLS 128-point FFT spectrum vs Python golden reference."
    )
    parser.add_argument(
        "vitis_file",
        nargs="?",
        default=str(default_vitis),
        help="Path to out.vitis_N128.dat (default: GA2/02_HLS_Baseline/out.vitis_N128.dat)",
    )
    parser.add_argument(
        "--gold",
        default=str(default_gold),
        help="Path to out.gold_N128.dat",
    )
    parser.add_argument(
        "--label",
        default="Baseline",
        help="Design label for title and legend (e.g., Baseline, Opt-a, Opt-b)",
    )
    parser.add_argument(
        "--output",
        default=str(plots_dir / "vitis_vs_python_spectrum.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()

    vitis_path = Path(args.vitis_file)
    gold_path = Path(args.gold)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not gold_path.is_file():
        raise FileNotFoundError(f"Golden reference not found: {gold_path}")
    if not vitis_path.is_file():
        raise FileNotFoundError(f"Vitis output not found: {vitis_path}")

    gold_data = np.loadtxt(gold_path)
    vitis_data = np.loadtxt(vitis_path)

    if gold_data.shape[0] != 128 or vitis_data.shape[0] != 128:
        raise ValueError(
            f"Expected 128 rows in both files, got gold={gold_data.shape}, vitis={vitis_data.shape}"
        )

    gold_r, gold_i = gold_data[:, 1], gold_data[:, 2]
    vitis_r, vitis_i = vitis_data[:, 1], vitis_data[:, 2]
    gold_mag = np.hypot(gold_r, gold_i)
    if vitis_data.shape[1] >= 4:
        vitis_mag = vitis_data[:, 3]
    else:
        vitis_mag = np.hypot(vitis_r, vitis_i)

    err_r = vitis_r - gold_r
    err_i = vitis_i - gold_i
    err_mag = np.abs(vitis_mag - gold_mag)

    rmse_r = float(np.sqrt(np.mean(err_r ** 2)))
    rmse_i = float(np.sqrt(np.mean(err_i ** 2)))
    rmse_mag = float(np.sqrt(np.mean(err_mag ** 2)))
    max_err_mag = float(np.max(err_mag))

    print(f"Comparison ({args.label}):")
    print(f"  Golden file : {gold_path}")
    print(f"  Vitis file  : {vitis_path}")
    print(f"  RMSE (Real) : {rmse_r:.6e}")
    print(f"  RMSE (Imag) : {rmse_i:.6e}")
    print(f"  RMSE (Mag)  : {rmse_mag:.6e}")
    print(f"  Max |dMag|  : {max_err_mag:.6e}")

    fs = 128e6
    n = 128
    half_n = n // 2
    freqs_mhz = np.fft.fftfreq(n, d=1.0 / fs)[:half_n] / 1e6

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )


    ax1.plot(
        freqs_mhz,
        gold_mag[:half_n],
        color="#1f77b4",
        linewidth=1.8,
        marker="o",
        markersize=4.5,
        markerfacecolor="none",
        markeredgewidth=1.4,
        label="Python Reference (np.fft.fft, float64)",
        zorder=3,
    )
    ax1.plot(
        freqs_mhz,
        vitis_mag[:half_n],
        color="#d62728",
        linewidth=1.2,
        linestyle="--",
        marker="x",
        markersize=4.5,
        label=f"Vitis HLS ({args.label}, float32)",
        zorder=4,
    )
    ax1.set_title(
        f"128-Point FFT Verification: Python vs. Vitis HLS ({args.label})\n"
        f"RMSE(R) = {rmse_r:.2e}, RMSE(I) = {rmse_i:.2e}, RMSE(|X|) = {rmse_mag:.2e}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Magnitude |X[k]|", fontsize=10)
    ax1.set_ylim(-2, 74)
    ax1.grid(True, linestyle="--", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)


    ax2.stem(
        freqs_mhz,
        err_mag[:half_n],
        linefmt="#2ca02c",
        markerfmt="o",
        basefmt="#666666",
    )
    ax2.set_xlabel("Frequency (MHz)  [Fs = 128 MHz, df = 1.0 MHz/bin]", fontsize=10)
    ax2.set_ylabel("|Mag Error|", fontsize=10)
    ax2.set_xlim(-1, 64)
    ymax = max(max_err_mag * 1.25, 1e-6)
    ax2.set_ylim(0, ymax)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax2.grid(True, linestyle="--", alpha=0.55)
    ax2.set_title(
        f"Pointwise Magnitude Error |Mag_Vitis - Mag_Python|  (Max = {max_err_mag:.2e})",
        fontsize=9.5,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved comparison plot: {out_path}")


if __name__ == "__main__":
    main()
