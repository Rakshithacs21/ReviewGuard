import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

# Set standard publication font
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# Helper to draw a modern card with border, background, and centered title + body
def draw_card(ax, cx, cy, w, h, title, body="", bg="#FFFFFF", border="#334155", title_color="#0F172A", body_color="#334155", round_size=0.02):
    x = cx - w / 2
    y = cy - h / 2
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0.0,rounding_size={round_size}",
                         linewidth=1.2, edgecolor=border, facecolor=bg)
    ax.add_patch(box)
    
    if body:
        ax.text(cx, cy + h * 0.22, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=title_color)
        ax.text(cx, cy - h * 0.18, body, ha="center", va="center",
                fontsize=7.0, color=body_color, linespacing=1.25)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=title_color)

# Helper to draw diamond
def draw_diamond(ax, cx, cy, w, h, text, bg="#FFFBEB", border="#D97706", text_color="#92400E"):
    pts = np.array([
        [cx, cy + h / 2],
        [cx + w / 2, cy],
        [cx, cy - h / 2],
        [cx - w / 2, cy]
    ])
    poly = Polygon(pts, closed=True, linewidth=1.3, edgecolor=border, facecolor=bg)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.2, fontweight="bold", color=text_color, linespacing=1.2)

# Helper to draw clean arrow
def draw_arrow(ax, p1, p2, label="", label_pos=None, label_color="#1E293B"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#334155", shrinkA=1, shrinkB=1))
    if label:
        pos = label_pos if label_pos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.015)
        ax.text(pos[0], pos[1], label, ha="center", va="center", fontsize=7.0, fontweight="bold", color=label_color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

# Helper to draw elbow line with arrow
def draw_elbow_arrow(ax, points, label="", label_pos=None, label_color="#1E293B"):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color="#334155", lw=1.2)
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#334155", shrinkA=1, shrinkB=1))
    if label and label_pos:
        ax.text(label_pos[0], label_pos[1], label, ha="center", va="center", fontsize=7.0, fontweight="bold", color=label_color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))


# ==============================================================================
# 1. PERFECT FIGURE 1: SYSTEM ARCHITECTURE
# ==============================================================================
def generate_fig1():
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer Container: Stage 1
    s1_box = FancyBboxPatch((0.21, 0.44), 0.77, 0.52, boxstyle="round,pad=0.01,rounding_size=0.03",
                            linewidth=1.2, linestyle="--", edgecolor="#16A34A", facecolor="#F0FDF4")
    ax.add_patch(s1_box)
    ax.text(0.595, 0.93, "STAGE 1: FAKE REVIEW DETECTION & QUARANTINE (94.76% ACCURACY)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#15803D")

    # Outer Container: Stage 2
    s2_box = FancyBboxPatch((0.36, 0.04), 0.62, 0.35, boxstyle="round,pad=0.01,rounding_size=0.03",
                            linewidth=1.2, linestyle="--", edgecolor="#0284C7", facecolor="#F0F9FF")
    ax.add_patch(s2_box)
    ax.text(0.67, 0.36, "STAGE 2: OPINION MINING ON GENUINE REVIEWS (85.60% ACCURACY)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0369A1")

    # 1. Input Card
    draw_card(ax, cx=0.10, cy=0.68, w=0.15, h=0.22,
              title="User Input", body="Raw Review Text\n&\nProduct Category",
              bg="#FFFFFF", border="#475569", title_color="#0F172A")

    # 2. Stage 1 - Preprocessing Card
    draw_card(ax, cx=0.33, cy=0.68, w=0.19, h=0.22,
              title="Text Preprocessing", body="• Lowercase Normalization\n• Whitespace Cleaning\n• Negation Preservation\n  ('not', 'never' retained)",
              bg="#FFFFFF", border="#16A34A", title_color="#15803D")

    # 3. Stage 1 - Feature Fusion Card
    draw_card(ax, cx=0.57, cy=0.68, w=0.21, h=0.22,
              title="Feature Engineering", body="• Sublinear TF-IDF (1,2-grams)\n  Vocabulary: 20,000 features\n• Caps Ratio (C_ratio)\n• Exclamation Count (E_count)",
              bg="#FFFFFF", border="#16A34A", title_color="#15803D")

    # 4. Stage 1 - Detection Engine Card
    draw_card(ax, cx=0.84, cy=0.68, w=0.22, h=0.22,
              title="Detection Engine", body="• Tuned Logistic Regression\n• Sigmoid Activation P(Fake)\n• AI Trust Score (0 - 100%)\n• Rule Heuristic Override",
              bg="#DCFCE7", border="#16A34A", title_color="#15803D")

    # 5. Quarantine Card (Top Right)
    draw_card(ax, cx=0.84, cy=0.48 - 0.28, w=0.22, h=0.18, # wait, let's put Quarantine at top right above Stage 1? Or in Stage 1?
              title="Quarantine Store", body="", bg="#FFFFFF") # wait, let's specify coordinates properly
    # Let's fix coordinates carefully!

generate_fig1()
