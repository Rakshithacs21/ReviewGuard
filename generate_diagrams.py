import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'

# ==============================================================================
# Helper drawing functions
# ==============================================================================
def draw_card(ax, cx, cy, w, h, title, body_lines=None, bg="#FFFFFF", border="#334155",
              title_color="#0F172A", body_color="#334155", rounding=0.012, title_size=7.5, body_size=6.5):
    x = cx - w / 2
    y = cy - h / 2
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0.0,rounding_size={rounding}",
                         linewidth=1.2, edgecolor=border, facecolor=bg)
    ax.add_patch(box)
    
    if body_lines:
        ax.text(cx, cy + h * 0.22, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color)
        body_text = "\n".join(body_lines)
        ax.text(cx, cy - h * 0.18, body_text, ha="center", va="center",
                fontsize=body_size, color=body_color, linespacing=1.25)
    else:
        ax.text(cx, cy, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color)

def draw_pill(ax, cx, cy, w, h, title, bg="#DCFCE7", border="#16A34A", text_color="#15803D"):
    box = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                         boxstyle="round,pad=0.0,rounding_size=0.016",
                         linewidth=1.2, edgecolor=border, facecolor=bg)
    ax.add_patch(box)
    ax.text(cx, cy, title, ha="center", va="center", fontsize=7.8, fontweight="bold", color=text_color)

def draw_diamond(ax, cx, cy, w, h, title, subtitle="", bg="#FFFBEB", border="#D97706", text_color="#92400E"):
    pts = np.array([
        [cx, cy + h / 2],
        [cx + w / 2, cy],
        [cx, cy - h / 2],
        [cx - w / 2, cy]
    ])
    poly = Polygon(pts, closed=True, linewidth=1.3, edgecolor=border, facecolor=bg)
    ax.add_patch(poly)
    if subtitle:
        ax.text(cx, cy + 0.010, title, ha="center", va="center", fontsize=6.8, fontweight="bold", color=text_color)
        ax.text(cx, cy - 0.011, subtitle, ha="center", va="center", fontsize=6.5, fontweight="bold", color=text_color)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=7.0, fontweight="bold", color=text_color)

def draw_straight_arrow(ax, p1, p2, label="", label_pos=None, label_color="#1E293B", font_size=6.8):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.2, color="#334155", shrinkA=1, shrinkB=1))
    if label:
        pos = label_pos if label_pos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        ax.text(pos[0], pos[1], label, ha="center", va="center", fontsize=font_size, fontweight="bold", color=label_color,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6, alpha=0.95))

def draw_elbow_arrow(ax, points, label="", label_pos=None, label_color="#1E293B", font_size=6.8):
    for i in range(len(points) - 2):
        ax.plot([points[i][0], points[i+1][0]], [points[i][1], points[i+1][1]], color="#334155", lw=1.2)
    
    p_from = points[-2]
    p_to = points[-1]
    ax.annotate("", xy=p_to, xytext=p_from,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.2, color="#334155", shrinkA=1, shrinkB=1))
    
    if label and label_pos:
        ax.text(label_pos[0], label_pos[1], label, ha="center", va="center", fontsize=font_size, fontweight="bold", color=label_color,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6, alpha=0.95))


# ==============================================================================
# 1. FIGURE 1: SYSTEM ARCHITECTURE (SIMPLE ENGLISH, CLEAN & CLEAR)
# ==============================================================================
def draw_architecture():
    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # --- Container 1: Stage 1 Fake Review Detection ---
    s1_box = FancyBboxPatch((0.21, 0.47), 0.77, 0.50, boxstyle="round,pad=0.0,rounding_size=0.025",
                            linewidth=1.2, linestyle="--", edgecolor="#16A34A", facecolor="#F0FDF4")
    ax.add_patch(s1_box)
    ax.text(0.50, 0.945, "STAGE 1: FAKE REVIEW DETECTION & FILTERING",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#15803D")

    # --- Container 2: Stage 2 Opinion Mining ---
    s2_box = FancyBboxPatch((0.36, 0.04), 0.62, 0.36, boxstyle="round,pad=0.0,rounding_size=0.025",
                            linewidth=1.2, linestyle="--", edgecolor="#0284C7", facecolor="#F0F9FF")
    ax.add_patch(s2_box)
    ax.text(0.67, 0.370, "STAGE 2: OPINION MINING ON GENUINE REVIEWS",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0369A1")

    # 1. User Input Card (Far Left)
    draw_card(ax, cx=0.10, cy=0.64, w=0.15, h=0.19,
              title="User Review",
              body_lines=["Customer submits", "review text for", "a product"],
              bg="#FFFFFF", border="#475569", title_color="#0F172A",
              title_size=8.0, body_size=6.8)

    # 2. Stage 1 - Preprocessing
    draw_card(ax, cx=0.33, cy=0.64, w=0.19, h=0.19,
              title="Text Cleaning",
              body_lines=["• Remove extra spaces", "• Convert to lowercase", "• Keep negative words", "  (e.g., 'not', 'never')"],
              bg="#FFFFFF", border="#16A34A", title_color="#15803D",
              title_size=8.0, body_size=6.8)

    # 3. Stage 1 - Feature Extraction
    draw_card(ax, cx=0.57, cy=0.64, w=0.21, h=0.19,
              title="Feature Extraction",
              body_lines=["• Extract word patterns", "  using TF-IDF", "• Check writing style", "  (excessive CAPS / !)"],
              bg="#FFFFFF", border="#16A34A", title_color="#15803D",
              title_size=8.0, body_size=6.8)

    # 4. Stage 1 - Detection Engine
    draw_card(ax, cx=0.84, cy=0.64, w=0.22, h=0.19,
              title="AI Detection Engine",
              body_lines=["• Machine Learning model", "• Checks spam rules", "• Calculates Trust Score", "  (0% to 100%)"],
              bg="#DCFCE7", border="#16A34A", title_color="#15803D",
              title_size=8.0, body_size=6.8)

    # 5. Quarantine Box (Upper Right)
    draw_card(ax, cx=0.84, cy=0.875, w=0.22, h=0.080,
              title="Blocked Fake Reviews",
              body_lines=["Fake reviews are quarantined", "Hidden from the public store"],
              bg="#FFE4E6", border="#E11D48", title_color="#BE123C", body_color="#881337",
              title_size=7.8, body_size=6.8)

    # 6. Stage 2 - BERT Transformer
    draw_card(ax, cx=0.84, cy=0.19, w=0.22, h=0.19,
              title="BERT Sentiment Model",
              body_lines=["• Deep learning analyzer", "• Reads review context", "• Understands customer", "  emotion and intent"],
              bg="#E0F2FE", border="#0284C7", title_color="#0369A1",
              title_size=8.0, body_size=6.8)

    # 7. Stage 2 - Sentiment Result
    draw_card(ax, cx=0.52, cy=0.19, w=0.22, h=0.19,
              title="Opinion Mining Result",
              body_lines=["• Positive (4 - 5 Stars)", "• Neutral (3 Stars)", "• Negative (1 - 2 Stars)", "• Verified customer opinion"],
              bg="#FFFFFF", border="#0284C7", title_color="#0369A1",
              title_size=8.0, body_size=6.8)

    # 8. Public Catalog Output Card
    draw_card(ax, cx=0.14, cy=0.19, w=0.23, h=0.19,
              title="Public Store Display",
              body_lines=["• Only genuine reviews", "• Honest star ratings", "• Real buyer feedback", "• Protected from spam"],
              bg="#FFFBEB", border="#D97706", title_color="#B45309",
              title_size=8.0, body_size=6.8)

    # --- Arrows with Clean Clearances ---
    draw_straight_arrow(ax, (0.175, 0.64), (0.235, 0.64))
    draw_straight_arrow(ax, (0.425, 0.64), (0.465, 0.64))
    draw_straight_arrow(ax, (0.675, 0.64), (0.730, 0.64))

    # Detection Engine -> Quarantine UP
    draw_straight_arrow(ax, (0.84, 0.735), (0.84, 0.835),
                        label="If Fake", label_pos=(0.84, 0.785), label_color="#BE123C", font_size=7.2)

    # Detection Engine -> BERT DOWN
    draw_straight_arrow(ax, (0.84, 0.545), (0.84, 0.285),
                        label="If Genuine (Verified)", label_pos=(0.84, 0.425), label_color="#0369A1", font_size=7.2)

    # BERT -> Opinion Mining Result LEFT
    draw_straight_arrow(ax, (0.730, 0.19), (0.630, 0.19))

    # Opinion Mining Result -> Public Catalog LEFT
    draw_straight_arrow(ax, (0.410, 0.19), (0.255, 0.19),
                        label="Publish to Store", label_pos=(0.332, 0.19), label_color="#15803D", font_size=7.2)

    plt.tight_layout()
    plt.savefig("fig1_architecture.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("fig1_architecture.png created")


# ==============================================================================
# 2. FIGURE 2: OPERATIONAL FLOWCHART (SIMPLE ENGLISH, NO OVERLAPPING WORDS)
# ==============================================================================
def draw_flowchart():
    fig, ax = plt.subplots(figsize=(6.8, 9.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    CX = 0.60  # Center spine X coordinate
    BW = 0.58  # Standard spine box width
    LX = 0.16  # Left column X coordinate (Fake Quarantine branch)
    LW = 0.22  # Left box width

    # 1. Start (y = 0.965)
    draw_pill(ax, cx=CX, cy=0.965, w=0.20, h=0.034, title="START")

    # 2. Input (y = 0.895)
    draw_card(ax, cx=CX, cy=0.895, w=BW, h=0.048,
              title="User Submits Review",
              body_lines=["Customer enters product review on website"],
              bg="#FFFFFF", border="#3B82F6", title_color="#1E40AF",
              title_size=7.8, body_size=6.8)

    # 3. Preprocess (y = 0.815)
    draw_card(ax, cx=CX, cy=0.815, w=BW, h=0.048,
              title="Text Cleaning & Normalization",
              body_lines=["Clean spaces, convert to lowercase, keep negative words"],
              bg="#FFFFFF", border="#3B82F6", title_color="#1E40AF",
              title_size=7.8, body_size=6.8)

    # 4. Stylometry & TF-IDF (y = 0.735)
    draw_card(ax, cx=CX, cy=0.735, w=BW, h=0.048,
              title="Feature Extraction",
              body_lines=["Extract word features and review writing style"],
              bg="#FFFFFF", border="#3B82F6", title_color="#1E40AF",
              title_size=7.8, body_size=6.8)

    # 5. Diamond 1: Rule Heuristics (y = 0.635)
    draw_diamond(ax, cx=CX, cy=0.635, w=0.50, h=0.078,
                 title="Spam Pattern Detected?",
                 subtitle="(Too many CAPITAL letters or '!')",
                 bg="#FFFBEB", border="#D97706", text_color="#B45309")

    # 6. ML Probability (y = 0.535)
    draw_card(ax, cx=CX, cy=0.535, w=BW, h=0.048,
              title="AI Model Evaluation",
              body_lines=["Machine learning model calculates probability of fake"],
              bg="#FFFFFF", border="#3B82F6", title_color="#1E40AF",
              title_size=7.8, body_size=6.8)

    # 7. Diamond 2: ML Classification (y = 0.440)
    draw_diamond(ax, cx=CX, cy=0.440, w=0.42, h=0.076,
                 title="Is Review Classified as Fake?",
                 bg="#FFFBEB", border="#D97706", text_color="#B45309")

    # 8. Left Branch: Quarantine Fake Box (cy = 0.335, parallel to Genuine Verification)
    draw_card(ax, cx=LX, cy=0.335, w=LW, h=0.088,
              title="Block as Fake Review",
              body_lines=["• Block from public store", "• Low trust score assigned", "• Stored in quarantine log"],
              bg="#FFE4E6", border="#E11D48", title_color="#BE123C", body_color="#881337",
              title_size=7.8, body_size=6.6)

    # 9. Genuine Status & Score (y = 0.335)
    draw_card(ax, cx=CX, cy=0.335, w=BW, h=0.048,
              title="Review Approved as Genuine",
              body_lines=["Review passes check & high trust score calculated"],
              bg="#DCFCE7", border="#16A34A", title_color="#15803D",
              title_size=7.8, body_size=6.8)

    # 10. Stage 2 BERT Opinion Mining (y = 0.245)
    draw_card(ax, cx=CX, cy=0.245, w=BW, h=0.052,
              title="Stage 2: Sentiment Analysis (BERT)",
              body_lines=["Analyze customer sentiment: Positive, Neutral, or Negative"],
              bg="#E0F2FE", border="#0284C7", title_color="#0369A1", body_color="#0284C7",
              title_size=7.8, body_size=6.8)

    # 11. Public Store Display (y = 0.160)
    draw_card(ax, cx=CX, cy=0.160, w=BW, h=0.048,
              title="Publish on Product Page",
              body_lines=["Display genuine review and star rating to buyers"],
              bg="#FFFBEB", border="#D97706", title_color="#B45309", body_color="#92400E",
              title_size=7.8, body_size=6.8)

    # 12. Relational Database & Dashboard Update (y = 0.080)
    draw_card(ax, cx=CX, cy=0.080, w=BW, h=0.048,
              title="Save to Database",
              body_lines=["Record saved for store catalog and admin audit"],
              bg="#F5F3FF", border="#7C3AED", title_color="#6D28D9", body_color="#5B21B6",
              title_size=7.8, body_size=6.8)

    # 13. End (y = 0.022)
    draw_pill(ax, cx=CX, cy=0.022, w=0.20, h=0.030, title="END")

    # --- Spine Connectors (Top to Bottom) ---
    draw_straight_arrow(ax, (CX, 0.948), (CX, 0.919))
    draw_straight_arrow(ax, (CX, 0.871), (CX, 0.839))
    draw_straight_arrow(ax, (CX, 0.791), (CX, 0.759))
    draw_straight_arrow(ax, (CX, 0.711), (CX, 0.674))

    # Diamond 1 -> Spine (No)
    draw_straight_arrow(ax, (CX, 0.596), (CX, 0.559),
                        label="No", label_pos=(CX + 0.035, 0.578), label_color="#15803D", font_size=7.2)

    # Spine ML -> Diamond 2
    draw_straight_arrow(ax, (CX, 0.511), (CX, 0.478))

    # Diamond 2 -> Spine Genuine (No)
    draw_straight_arrow(ax, (CX, 0.402), (CX, 0.359),
                        label="No (Genuine)", label_pos=(CX + 0.075, 0.380), label_color="#15803D", font_size=7.2)

    # Genuine -> BERT
    draw_straight_arrow(ax, (CX, 0.311), (CX, 0.271))

    # BERT -> Public Catalog
    draw_straight_arrow(ax, (CX, 0.219), (CX, 0.184))

    # Public Catalog -> Database Update
    draw_straight_arrow(ax, (CX, 0.136), (CX, 0.104))

    # Database Update -> End
    draw_straight_arrow(ax, (CX, 0.056), (CX, 0.037))

    # --- Orthogonal Arrows into Fake Quarantine Box (Left Column) ---
    # Diamond 1 Yes -> left lane (x=0.10) and down into Quarantine box top-left
    draw_elbow_arrow(ax, [(CX - 0.25, 0.635), (0.10, 0.635), (0.10, 0.379)],
                     label="Yes (Spam)", label_pos=(0.21, 0.635), label_color="#BE123C", font_size=7.2)

    # Diamond 2 Yes -> left lane (x=0.22) and down into Quarantine box top-right
    draw_elbow_arrow(ax, [(CX - 0.21, 0.440), (0.22, 0.440), (0.22, 0.379)],
                     label="Yes (Fake)", label_pos=(0.30, 0.440), label_color="#BE123C", font_size=7.2)

    # From Fake Quarantine Box bottom center (x=0.16) -> down and into Database Update
    draw_elbow_arrow(ax, [(LX, 0.291), (LX, 0.080), (CX - BW/2, 0.080)],
                     label="Save Audit Log", label_pos=(LX, 0.185), label_color="#64748B", font_size=7.0)

    plt.tight_layout()
    plt.savefig("fig2_flowchart.png", bbox_inches="tight", dpi=300)
    plt.close()
    print("fig2_flowchart.png created")


# ==============================================================================
# 3. FIGURE 3: CONFUSION MATRIX HEATMAP
# ==============================================================================
def draw_confusion_matrix():
    fig, ax = plt.subplots(figsize=(4.0, 3.2), dpi=300)
    cm = np.array([[3860, 184], [240, 3803]])
    cax = ax.imshow(cm, cmap='Blues', interpolation='nearest')

    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > 2000 else 'black'
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j]/8087*100:.1f}%)",
                    ha='center', va='center', fontsize=9.5, fontweight='bold', color=color)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Genuine (0)', 'Fake (1)'], fontsize=8.5, fontweight='bold')
    ax.set_yticklabels(['Genuine (0)', 'Fake (1)'], fontsize=8.5, fontweight='bold')
    ax.set_xlabel('Predicted Class', fontsize=9, fontweight='bold')
    ax.set_ylabel('True Class', fontsize=9, fontweight='bold')
    ax.set_title('Stage 1 Confusion Matrix (8,087 Test Reviews)', fontsize=9, fontweight='bold', pad=8)
    
    fig.colorbar(cax, shrink=0.75)
    plt.tight_layout()
    plt.savefig("fig3_confusion_matrix.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("fig3_confusion_matrix.png created")


# ==============================================================================
# 4. FIGURE 4: CLASSIFIER COMPARISON BAR CHART
# ==============================================================================
def draw_classifier_comparison():
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=300)
    models = ['Naive Bayes', 'Passive-Aggr.', 'Linear SVC', 'Proposed Tuned LR']
    acc = [90.03, 92.36, 94.25, 94.76]
    f1 = [90.09, 92.38, 94.24, 94.72]

    x = np.arange(len(models))
    width = 0.35

    rects1 = ax.bar(x - width/2, acc, width, label='Accuracy (%)', color='#2b580c')
    rects2 = ax.bar(x + width/2, f1, width, label='F1-Score (%)', color='#639a67')

    ax.set_ylabel('Score (%)', fontsize=8.5, fontweight='bold')
    ax.set_title('Classifier Comparison on 40,432 Dataset', fontsize=9, fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.5, fontweight='bold', rotation=10)
    ax.set_ylim(85, 102)
    ax.legend(loc='lower right', fontsize=7.5)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    for r in rects1:
        h = r.get_height()
        ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=6.5)

    for r in rects2:
        h = r.get_height()
        ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=6.5)

    plt.tight_layout()
    plt.savefig("fig4_classifier_comparison.png", bbox_inches='tight', dpi=300)
    plt.close()
    print("fig4_classifier_comparison.png created")


if __name__ == "__main__":
    draw_architecture()
    draw_flowchart()
    draw_confusion_matrix()
    draw_classifier_comparison()
