import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 8.5

# ==============================================================================
# 1. FIG 1: ARCHITECTURE DIAGRAM (CLEAN, NO OVERLAPS)
# ==============================================================================
def draw_architecture():
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=300)
    ax.axis('off')

    # Draw Stage 1 Background Box
    rect_s1 = patches.FancyBboxPatch((0.23, 0.44), 0.74, 0.52, boxstyle="round,pad=0.01",
                                     linewidth=1.0, linestyle='--', edgecolor='#2e7d32', facecolor='#f4fbf0')
    ax.add_patch(rect_s1)
    ax.text(0.60, 0.93, "STAGE 1: FAKE REVIEW DETECTION & QUARANTINE (94.76% ACCURACY)",
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1b5e20')

    # Draw Stage 2 Background Box
    rect_s2 = patches.FancyBboxPatch((0.36, 0.04), 0.61, 0.33, boxstyle="round,pad=0.01",
                                     linewidth=1.0, linestyle='--', edgecolor='#0277bd', facecolor='#f0f8fb')
    ax.add_patch(rect_s2)
    ax.text(0.665, 0.345, "STAGE 2: OPINION MINING ON GENUINE REVIEWS (85.60% ACCURACY)",
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#01579b')

    def add_node(xy, w, h, title, subtext, bg='#ffffff', border='#1e3d59', title_color='#1e3d59'):
        rect = patches.FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                      linewidth=1.1, edgecolor=border, facecolor=bg)
        ax.add_patch(rect)
        ax.text(xy[0] + w/2, xy[1] + h - 0.035, title, ha='center', va='top',
                fontsize=8.5, fontweight='bold', color=title_color)
        ax.text(xy[0] + w/2, xy[1] + (h - 0.035)/2, subtext, ha='center', va='center',
                fontsize=7.2, color='#222222')

    # Input Node
    add_node((0.03, 0.50), 0.16, 0.20, "User Input", "Raw Review Text\n&\nProduct Category", '#ffffff', '#333333', '#111111')

    # Stage 1 Nodes
    add_node((0.26, 0.50), 0.18, 0.20, "Preprocessing", "• Lowercase Normalization\n• Whitespace Cleaning\n• Negations Preserved", '#ffffff', '#2e7d32', '#1b5e20')
    add_node((0.48, 0.50), 0.19, 0.20, "Feature Fusion", "• Sublinear TF-IDF (1,2)\n• Caps Ratio (C_ratio)\n• Exclamation Count (E_c)", '#ffffff', '#2e7d32', '#1b5e20')
    add_node((0.71, 0.50), 0.22, 0.20, "Detection Engine", "• Tuned Logistic Reg.\n• Sigmoid Prob. P(Fake)\n• Rule Heuristic Override", '#e8f5e9', '#2e7d32', '#1b5e20')

    # Quarantine Node
    rect_q = patches.FancyBboxPatch((0.71, 0.78), 0.22, 0.13, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    linewidth=1.1, edgecolor='#c62828', facecolor='#ffebee')
    ax.add_patch(rect_q)
    ax.text(0.71 + 0.11, 0.78 + 0.13 - 0.03, "Quarantined Fake", ha='center', va='top',
            fontsize=8.5, fontweight='bold', color='#b71c1c')
    ax.text(0.71 + 0.11, 0.78 + 0.045, "Blocked from Catalog\nAudit Log (review_history.csv)", ha='center', va='center',
            fontsize=7.0, color='#222222')

    # Stage 2 Nodes
    add_node((0.71, 0.08), 0.22, 0.20, "BERT Opinion Mining", "• Pretrained Transformer\n• 1 to 5 Star Prediction\n• Pos / Neu / Neg Mapping", '#e1f5fe', '#0277bd', '#01579b')
    add_node((0.40, 0.08), 0.22, 0.20, "Trust Evaluation", "• AI Trust Score (0-100)\n• High / Medium / Low\n• Genuine Audit Log", '#ffffff', '#0277bd', '#01579b')

    # Output Catalog Node
    add_node((0.03, 0.08), 0.24, 0.20, "Public Catalog (/products)", "Verified Authentic Reviews\nUncorrupted Star Rating\nTrue Customer Sentiment", '#fffde7', '#f57f17', '#e65100')

    # Arrows
    def arrow(p1, p2, label=None, label_pos=None):
        ax.annotate('', xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="->", lw=1.2, color='#1e3d59', shrinkA=3, shrinkB=3))
        if label:
            pos = label_pos if label_pos else ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2 + 0.018)
            ax.text(pos[0], pos[1], label, ha='center', va='center', fontsize=7.2, fontweight='bold', color='#1e3d59')

    arrow((0.19, 0.60), (0.26, 0.60))
    arrow((0.44, 0.60), (0.48, 0.60))
    arrow((0.67, 0.60), (0.71, 0.60))
    
    # Arrow to Quarantine
    arrow((0.82, 0.70), (0.82, 0.78), "P(Fake) >= 0.50", (0.82, 0.74))
    
    # Arrow down to BERT
    arrow((0.82, 0.50), (0.82, 0.28), "P(Fake) < 0.50 [Genuine]", (0.82, 0.39))
    
    arrow((0.71, 0.18), (0.62, 0.18))
    arrow((0.40, 0.18), (0.27, 0.18), "Published", (0.335, 0.205))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig("fig1_architecture.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("fig1_architecture.png updated cleanly")

# ==============================================================================
# 2. FIG 2: FLOWCHART (CLEAN, NO OVERLAPS, ORTHOGONAL ARROWS)
# ==============================================================================
def draw_flowchart():
    fig, ax = plt.subplots(figsize=(6.2, 9.2), dpi=300)
    ax.axis('off')

    def draw_box(cx, cy, w, h, text, shape='rect', bg='#ffffff', border='#1565c0', text_color='#111111', is_bold=False):
        if shape == 'oval':
            patch = patches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                                           boxstyle="round,pad=0.008,rounding_size=0.025",
                                           linewidth=1.2, edgecolor=border, facecolor=bg)
        elif shape == 'diamond':
            pts = np.array([
                [cx, cy + h/2],
                [cx + w/2, cy],
                [cx, cy - h/2],
                [cx - w/2, cy]
            ])
            patch = patches.Polygon(pts, closed=True, linewidth=1.2, edgecolor=border, facecolor=bg)
        else:
            patch = patches.FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                                           boxstyle="round,pad=0.008,rounding_size=0.015",
                                           linewidth=1.2, edgecolor=border, facecolor=bg)
        ax.add_patch(patch)
        weight = 'bold' if is_bold else 'normal'
        ax.text(cx, cy, text, ha='center', va='center', fontsize=7.2, color=text_color, fontweight=weight)

    def draw_arrow(p1, p2, label=None, label_pos=None):
        ax.annotate('', xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="->", lw=1.1, color='#1e3d59', shrinkA=2, shrinkB=2))
        if label:
            pos = label_pos if label_pos else ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2 + 0.012)
            ax.text(pos[0], pos[1], label, ha='center', va='center', fontsize=7.2, fontweight='bold', color='#1e3d59')

    # Main Center Spine Nodes (cx = 0.52)
    CX = 0.52

    # 1. Start (y = 0.96)
    draw_box(CX, 0.96, 0.22, 0.038, "Start", 'oval', '#e8f5e9', '#2e7d32', '#1b5e20', True)

    # 2. Input (y = 0.885)
    draw_box(CX, 0.885, 0.52, 0.048, "User Submits Review Text & Product Selection", 'rect', '#ffffff', '#1565c0')

    # 3. Preprocessing (y = 0.805)
    draw_box(CX, 0.805, 0.52, 0.048, "Text Normalization & Stylometric Extraction (C_ratio, E_count)", 'rect', '#ffffff', '#1565c0')

    # 4. TF-IDF & Feature Stack (y = 0.725)
    draw_box(CX, 0.725, 0.52, 0.048, "Sublinear TF-IDF (1,2) Vectorization & Feature Concatenation", 'rect', '#ffffff', '#1565c0')

    # 5. Rule Heuristics Diamond (y = 0.625)
    draw_box(CX, 0.625, 0.46, 0.075, "Rule Heuristic Check:\nC_ratio > 0.40 or E_count >= 4?", 'diamond', '#fff3e0', '#e65100', '#b71c1c', True)

    # 6. ML Probability (y = 0.515)
    draw_box(CX, 0.515, 0.46, 0.048, "Compute Logistic Reg. Posterior Probability P(Fake)", 'rect', '#ffffff', '#1565c0')

    # 7. Decision Diamond (y = 0.415)
    draw_box(CX, 0.415, 0.42, 0.075, "Is P(Fake) >= 0.50?", 'diamond', '#fff3e0', '#e65100', '#b71c1c', True)

    # Left Column: Fake Quarantined Node (cx = 0.15)
    # Merges both rule check and ML fake decision
    draw_box(0.15, 0.515, 0.22, 0.09, "Flag as 'Fake'\nTrust Score <= 25%\nQuarantine Review\n(review_history.csv)", 'rect', '#ffebee', '#c62828', '#b71c1c', True)

    # 8. Genuine Status (y = 0.305)
    draw_box(CX, 0.305, 0.46, 0.052, "Flag as 'Genuine'\nAI Trust Score = (1 - P(Fake)) * 100", 'rect', '#e8f5e9', '#2e7d32', '#1b5e20', True)

    # 9. Stage 2 BERT (y = 0.21)
    draw_box(CX, 0.21, 0.52, 0.058, "Stage 2: BERT Transformer Opinion Mining\nClassify Sentiment: Positive / Neutral / Negative", 'rect', '#e1f5fe', '#0277bd', '#01579b', True)

    # 10. Store & Publish (y = 0.115)
    draw_box(CX, 0.115, 0.52, 0.050, "Publish to Product Catalog (/products)\nSave to genuine_reviews.csv", 'rect', '#fffde7', '#f57f17', '#e65100', True)

    # 11. Final End (y = 0.035)
    draw_box(CX, 0.035, 0.62, 0.040, "Update SQLite (users.db) & Live Analytics Dashboard", 'rect', '#f3e5f5', '#6a1b9a', '#4a148c', True)

    # --- Arrows along Main Spine ---
    draw_arrow((CX, 0.941), (CX, 0.909))
    draw_arrow((CX, 0.861), (CX, 0.829))
    draw_arrow((CX, 0.781), (CX, 0.749))
    draw_arrow((CX, 0.701), (CX, 0.6625))

    # Diamond 5 -> Spine (No)
    draw_arrow((CX, 0.5875), (CX, 0.539), "No", (CX + 0.035, 0.565))

    # Spine ML -> Diamond 7
    draw_arrow((CX, 0.491), (CX, 0.4525))

    # Diamond 7 -> Spine Genuine (No / <0.50)
    draw_arrow((CX, 0.3775), (CX, 0.331), "No (Genuine)", (CX + 0.085, 0.355))

    # Genuine -> BERT
    draw_arrow((CX, 0.279), (CX, 0.239))

    # BERT -> Publish
    draw_arrow((CX, 0.181), (CX, 0.140))

    # Publish -> Final End
    draw_arrow((CX, 0.090), (CX, 0.055))

    # --- Orthogonal Arrows to Fake Box (Left Column) ---
    # From Diamond 5 (Yes) -> Left into top of Fake Box
    ax.plot([CX - 0.23, 0.15], [0.625, 0.625], color='#1e3d59', lw=1.1)
    draw_arrow((0.15, 0.625), (0.15, 0.560), "Yes (Spam Rule)", (0.15 + 0.10, 0.635))

    # From Diamond 7 (Yes) -> Left into bottom of Fake Box
    ax.plot([CX - 0.21, 0.15], [0.415, 0.415], color='#1e3d59', lw=1.1)
    draw_arrow((0.15, 0.415), (0.15, 0.470), "Yes (Fake)", (0.15 + 0.08, 0.425))

    # From Fake Box -> Straight down to Final End Box (Orthogonal path)
    ax.plot([0.15, 0.15], [0.470, 0.035], color='#1e3d59', lw=1.1)
    draw_arrow((0.15, 0.035), (CX - 0.31, 0.035), "Audit Only", (0.15 + 0.06, 0.048))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig("fig2_flowchart.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("fig2_flowchart.png updated cleanly")

if __name__ == "__main__":
    draw_architecture()
    draw_flowchart()
