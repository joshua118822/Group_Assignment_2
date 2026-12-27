\
\
\
\
\
\
\


from pathlib import Path
import math


SIZE = 128
HALF_SIZE = SIZE // 2


def format_array(name: str, values: list[float]) -> str:
    lines = [f"const DTYPE {name}[{len(values)}] = {{"]
    for row_start in range(0, len(values), 4):
        chunk = values[row_start : row_start + 4]
        formatted = ", ".join(f"{val:13.9f}f" for val in chunk)
        trailing = "," if row_start + 4 < len(values) else " "
        lines.append(f"    {formatted}{trailing}")
    lines.append("};")
    return "\n".join(lines)


def build_header() -> str:
    cos_vals = [math.cos(-2.0 * math.pi * k / SIZE) for k in range(HALF_SIZE)]
    sin_vals = [math.sin(-2.0 * math.pi * k / SIZE) for k in range(HALF_SIZE)]

    parts = [
        "#ifndef COEFFICIENTS128_H",
        "#define COEFFICIENTS128_H",
        "",
        '#include "fft.h"',
        "",

        format_array("cos_table128", cos_vals),
        "",
        format_array("sin_table128", sin_vals),
        "",
        "#endif",
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    ga2_dir = script_dir.parent
    header_content = build_header()

    targets = [
        ga2_dir / "03_HLS_OptA_LUT" / "coefficients128.h",
        ga2_dir / "04_HLS_OptB_Pragmas" / "coefficients128.h",
    ]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(header_content, encoding="utf-8", newline="\n")
        print(f"Wrote {target}")


if __name__ == "__main__":
    main()
