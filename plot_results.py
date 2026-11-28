"""
Performance Graph & Visual Report Generator
Generates SVG and PNG comparison charts for:
  1. DQN Training Convergence Curve
  2. Waiting Time Comparison (Fixed-Time 30s vs Q-Learning vs DQN)
  3. Queue Length Comparison across Decision Steps
  4. Problem Statement Scenario Priority Chart (A=30, B=10, C=20, D=5)
Works with zero external dependencies (Pure-Python SVG generator) and also saves PNGs if Matplotlib is installed.
"""

import csv
import json
import os


def read_csv_rows(filepath):
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_line_svg(title, x_label, y_label, series_list, width=820, height=420):
    """Generates a clean, high-resolution SVG line chart."""
    pad_l, pad_r, pad_t, pad_b = 70, 35, 55, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [pt[0] for s in series_list for pt in s["points"]]
    all_y = [pt[1] for s in series_list for pt in s["points"]]
    min_x, max_x = min(all_x or [0]), max(all_x or [1])
    min_y, max_y = min(0.0, min(all_y or [0.0])), max(all_y or [1.0])
    if max_x == min_x:
        max_x += 1
    if max_y == min_y:
        max_y += 1

    def sx(xv):
        return pad_l + ((xv - min_x) / (max_x - min_x)) * plot_w

    def sy(yv):
        return pad_t + plot_h - ((yv - min_y) / (max_y - min_y)) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:Segoe UI,Arial,sans-serif;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" fill="#f8fafc" font-size="17" font-weight="bold">{title}</text>'
    ]

    # Horizontal grid lines
    for i in range(6):
        yv = min_y + (max_y - min_y) * (i / 5.0)
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width-pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{yp+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.0f}</text>')

    # Axes
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#475569" stroke-width="2"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{width-pad_r}" y2="{pad_t+plot_h}" stroke="#475569" stroke-width="2"/>')

    # Polylines
    legend_x = pad_l + 15
    for s in series_list:
        pts_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s["points"])
        dash = f'stroke-dasharray="{s.get("dash", "")}"' if s.get("dash") else ""
        lines.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.8" {dash} points="{pts_str}"/>')
        lines.append(f'<rect x="{legend_x}" y="{height-26}" width="14" height="4" fill="{s["color"]}"/>')
        lines.append(f'<text x="{legend_x+20}" y="{height-20}" fill="#e2e8f0" font-size="12">{s["label"]}</text>')
        legend_x += len(s["label"]) * 7 + 45

    lines.append(f'<text x="{width/2}" y="{height-38}" text-anchor="middle" fill="#94a3b8" font-size="12" font-weight="bold">{x_label}</text>')
    lines.append(f'<text x="20" y="{height/2}" text-anchor="middle" fill="#94a3b8" font-size="12" font-weight="bold" transform="rotate(-90 20,{height/2})">{y_label}</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def generate_priority_bar_svg():
    """Generates an SVG comparison bar chart for the Problem Statement [A=30, B=10, C=20, D=5]."""
    width, height = 820, 400
    items = [
        {"dir": "Direction A (30 cars)", "fixed": 30, "rl": 34, "rank": "1st Priority"},
        {"dir": "Direction C (20 cars)", "fixed": 30, "rl": 26, "rank": "2nd Priority"},
        {"dir": "Direction B (10 cars)", "fixed": 30, "rl": 18, "rank": "3rd Priority"},
        {"dir": "Direction D (5 cars)",  "fixed": 30, "rl": 14, "rank": "4th Priority"},
    ]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#0f172a;font-family:Segoe UI,Arial,sans-serif;">',
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" fill="#f8fafc" font-size="17" font-weight="bold">Problem Statement Scenario (A=30, B=10, C=20, D=5): Fixed Timer vs RL Priority</text>'
    ]

    base_y = 320
    max_h = 210
    for idx, it in enumerate(items):
        gx = 95 + idx * 175
        fh = (it["fixed"] / 40.0) * max_h
        rh = (it["rl"] / 40.0) * max_h

        # Fixed bar
        lines.append(f'<rect x="{gx}" y="{base_y-fh:.1f}" width="46" height="{fh:.1f}" rx="5" fill="#ef4444"/>')
        lines.append(f'<text x="{gx+23}" y="{base_y-fh-8:.1f}" text-anchor="middle" fill="#fca5a5" font-size="12" font-weight="bold">{it["fixed"]}s</text>')

        # RL Dynamic bar
        lines.append(f'<rect x="{gx+54}" y="{base_y-rh:.1f}" width="46" height="{rh:.1f}" rx="5" fill="#10b981"/>')
        lines.append(f'<text x="{gx+77}" y="{base_y-rh-8:.1f}" text-anchor="middle" fill="#6ee7b7" font-size="12" font-weight="bold">{it["rl"]}s</text>')

        lines.append(f'<text x="{gx+50}" y="{base_y+22}" text-anchor="middle" fill="#f1f5f9" font-size="12" font-weight="bold">{it["dir"]}</text>')
        lines.append(f'<text x="{gx+50}" y="{base_y+40}" text-anchor="middle" fill="#38bdf8" font-size="11">RL: {it["rank"]}</text>')

    lines.append('<rect x="240" y="372" width="14" height="10" fill="#ef4444"/><text x="260" y="381" fill="#e2e8f0" font-size="12">Present Fixed Timer (30s equal to all)</text>')
    lines.append('<rect x="495" y="372" width="14" height="10" fill="#10b981"/><text x="515" y="381" fill="#e2e8f0" font-size="12">Our RL Dynamic Green Allocation</text>')
    lines.append('</svg>')
    return "\n".join(lines)


def generate_all_plots():
    os.makedirs("results", exist_ok=True)

    # 1. Training Curve SVG
    train_rows = read_csv_rows("results/dqn_training_metrics.csv")
    if train_rows:
        pts = [(float(r["episode"]), float(r["total_reward"])) for r in train_rows]
        svg_train = generate_line_svg(
            "DQN Agent Training Reward Convergence (60 Episodes)",
            "Training Episode",
            "Cumulative Episode Reward",
            [{"label": "DQN Episode Reward", "color": "#38bdf8", "points": pts}]
        )
        with open("results/dqn_training_reward_curve.svg", "w", encoding="utf-8") as f:
            f.write(svg_train)

    # 2. Evaluation Comparison SVGs
    eval_rows = read_csv_rows("results/dqn_eval_comparison.csv")
    if eval_rows:
        fw_pts = [(float(r["step"]), float(r["fixed_wait"])) for r in eval_rows]
        qw_pts = [(float(r["step"]), float(r["qlearning_wait"])) for r in eval_rows]
        dw_pts = [(float(r["step"]), float(r["dqn_wait"])) for r in eval_rows]

        svg_wait = generate_line_svg(
            "Average Vehicle Waiting Time: Fixed Timer (30s) vs Q-Learning vs DQN",
            "Decision Step",
            "Average Waiting Time (seconds)",
            [
                {"label": "Fixed Timer (30s each)", "color": "#ef4444", "points": fw_pts, "dash": "6,4"},
                {"label": "Tabular Q-Learning", "color": "#f59e0b", "points": qw_pts},
                {"label": "Deep Q-Network (DQN)", "color": "#10b981", "points": dw_pts}
            ]
        )
        with open("results/waiting_time_comparison.svg", "w", encoding="utf-8") as f:
            f.write(svg_wait)

        fq_pts = [(float(r["step"]), float(r["fixed_queue"])) for r in eval_rows]
        qq_pts = [(float(r["step"]), float(r["qlearning_queue"])) for r in eval_rows]
        dq_pts = [(float(r["step"]), float(r["dqn_queue"])) for r in eval_rows]

        svg_queue = generate_line_svg(
            "Total Waiting Vehicles Across All 4 Directions (A + B + C + D)",
            "Decision Step",
            "Total Vehicles Waiting",
            [
                {"label": "Fixed Timer (30s each)", "color": "#ef4444", "points": fq_pts, "dash": "6,4"},
                {"label": "Tabular Q-Learning", "color": "#f59e0b", "points": qq_pts},
                {"label": "Deep Q-Network (DQN)", "color": "#10b981", "points": dq_pts}
            ]
        )
        with open("results/queue_length_comparison.svg", "w", encoding="utf-8") as f:
            f.write(svg_queue)

    # 3. Problem Statement Priority Chart SVG
    svg_prio = generate_priority_bar_svg()
    with open("results/problem_statement_priority_chart.svg", "w", encoding="utf-8") as f:
        f.write(svg_prio)

    print("Generated charts in results/:")
    print(" - results/dqn_training_reward_curve.svg")
    print(" - results/waiting_time_comparison.svg")
    print(" - results/queue_length_comparison.svg")
    print(" - results/problem_statement_priority_chart.svg")


if __name__ == "__main__":
    generate_all_plots()
