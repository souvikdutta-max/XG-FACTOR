import streamlit as st
import pandas as pd
import numpy as np
import cv2
import tempfile
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from src.cv_pipeline import VideoAnalyzer
from src.xg_model import predict_xg, load_model

# ── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XG-Factor Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── GLOBAL STYLES ────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* === BASE === */
[data-testid="stAppViewContainer"] {
    background: #0D1117;
}
[data-testid="stHeader"] { display: none; }

/* === HERO BANNER === */
.hero-banner {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(72,187,120,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    color: #F7FAFC;
    letter-spacing: -0.5px;
    margin: 0 0 6px 0;
}
.hero-sub {
    font-size: 1rem;
    color: #A0AEC0;
    margin: 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(72,187,120,0.2);
    border: 1px solid rgba(72,187,120,0.4);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.75rem;
    color: #48BB78;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 14px;
}

/* === METRIC CARDS === */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
    margin: 16px 0;
}
.kpi-card {
    background: #161B22;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s;
}
.kpi-card:hover { border-color: rgba(72,187,120,0.4); }
.kpi-label {
    font-size: 0.72rem;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    font-weight: 600;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.6rem;
    font-weight: 800;
    color: #F7FAFC;
    line-height: 1;
}
.kpi-unit {
    font-size: 0.8rem;
    color: #A0AEC0;
    font-weight: 400;
    margin-left: 4px;
}
.kpi-accent { color: #48BB78; }

/* === MAIN XG VALUE === */
.xg-hero {
    background: linear-gradient(135deg, #1a2a1a, #0f2a1a);
    border: 1px solid rgba(72,187,120,0.35);
    border-radius: 14px;
    padding: 20px 24px;
    margin: 12px 0 20px;
    text-align: center;
}
.xg-hero-label {
    font-size: 0.78rem;
    color: #68D391;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}
.xg-hero-value {
    font-size: 3.2rem;
    font-weight: 900;
    color: #48BB78;
    line-height: 1.05;
    letter-spacing: -1px;
}
.xg-hero-sub {
    font-size: 0.8rem;
    color: #68D391;
    opacity: 0.7;
}

/* === SECTION HEADERS === */
.section-header {
    font-weight: 700;
    color: #CBD5E0;
    text-transform: uppercase;
    font-size: 0.72rem;
    letter-spacing: 1.2px;
    color: #718096;
    margin: 0 0 14px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}

/* === STRATEGY BADGES === */
.strategy-card {
    background: #161B22;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.strategy-card.best {
    border-color: rgba(72,187,120,0.5);
    background: linear-gradient(135deg, #1a2a1a, #111a11);
}
.strategy-name { font-size: 0.88rem; color: #E2E8F0; font-weight: 500; }
.strategy-pct {
    font-size: 1.0rem;
    font-weight: 800;
    color: #48BB78;
}
.strategy-rank {
    font-size: 0.68rem;
    color: #718096;
    background: rgba(255,255,255,0.05);
    border-radius: 4px;
    padding: 2px 7px;
    margin-right: 10px;
}
.strategy-card.best .strategy-rank {
    background: rgba(72,187,120,0.15);
    color: #68D391;
}

/* === TABS === */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 4px;
    background: #0D1117;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    padding: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent !important;
    color: #718096 !important;
    border-radius: 6px 6px 0 0 !important;
    font-size: 0.85rem !important;
    font-weight: 600;
    padding: 10px 20px !important;
    border: none !important;
}
[data-testid="stTabs"] [aria-selected="true"][data-baseweb="tab"] {
    color: #48BB78 !important;
    border-bottom: 2px solid #48BB78 !important;
    background: rgba(72,187,120,0.07) !important;
}

/* === BUTTONS === */
[data-testid="stButton"] > button {
    background: #48BB78 !important;
    color: #0D1117 !important;
    font-weight: 800 !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 0.95rem !important;
    padding: 14px !important;
    letter-spacing: 0.3px;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(72,187,120,0.25) !important;
}
[data-testid="stButton"] > button:hover {
    background: #38A169 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(72,187,120,0.35) !important;
}

/* === VIDEO PLAYER === */
[data-testid="stImage"] img {
    border-radius: 12px;
    width: 100%;
}

/* === UPLOADER === */
[data-testid="stFileUploader"] {
    background: #161B22;
    border: 2px dashed rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 8px;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(72,187,120,0.4);
}

/* === PROGRESS === */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #48BB78, #38A169) !important;
    border-radius: 4px;
}
[data-testid="stProgressBar"] {
    background: rgba(255,255,255,0.06) !important;
    border-radius: 4px;
}

/* === DATA TABLE === */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* === METRICS === */
[data-testid="stMetric"] {
    background: #161B22;
    border-radius: 10px;
    padding: 14px 18px;
    border: 1px solid rgba(255,255,255,0.07);
}
[data-testid="stMetricLabel"] { color: #718096 !important; }
[data-testid="stMetricValue"] { color: #F7FAFC !important; }

/* === ALERT === */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: 1px solid rgba(72,187,120,0.3) !important;
    background: rgba(72,187,120,0.08) !important;
}
</style>
""", unsafe_allow_html=True)

# ── HERO ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">⚽ AI-Powered Tactical Engine</div>
    <div class="hero-title">XG-Factor Intelligence</div>
    <p class="hero-sub">Upload set-piece footage · Detect player positions · Rank scoring strategies in real time</p>
</div>
""", unsafe_allow_html=True)


# ── HEATMAP DRAWING (matches the reference image) ───────────────────────────
def draw_football_heatmap(probs, X_mpl, Y_mpl, ball_pos_mpl=None, detections=None):
    """Draws a broadcast-style football heatmap matching the reference image."""
    fig = plt.figure(figsize=(12, 7), facecolor='#1A4A1A')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#1A4A1A')
    ax.set_xlim(52.5, 105)
    ax.set_ylim(0, 68)
    ax.set_aspect('equal')

    GRASS = '#1A4A1A'
    LINE  = '#4CAF50'
    lw = 2.2

    # Half-way line (left edge of our half-pitch view)
    ax.axvline(52.5, color=LINE, lw=lw, alpha=0.9)

    # Pitch boundary
    ax.plot([52.5, 105, 105, 52.5], [0, 0, 68, 68], color=LINE, lw=lw, alpha=0.9)

    # Centre circle (only right half visible)
    circle_c = plt.Circle((52.5, 34), 9.15, fill=False, color=LINE, lw=lw, alpha=0.8)
    ax.add_patch(circle_c)

    # Penalty box (right)  coordinates: x 88.5→105, y 13.85→54.15
    ax.plot([88.5, 105, 105, 88.5, 88.5],
            [13.85, 13.85, 54.15, 54.15, 13.85],
            color=LINE, lw=lw, alpha=0.9)

    # 6-yard box
    ax.plot([99.5, 105, 105, 99.5, 99.5],
            [24.85, 24.85, 43.15, 43.15, 24.85],
            color=LINE, lw=lw, alpha=0.85)

    # Penalty spot
    ax.scatter([93.5], [34], color=LINE, s=30, zorder=5)

    # Penalty arc
    pen_arc = matplotlib.patches.Arc((93.5, 34), 18.3, 18.3, angle=0,
                                      theta1=125, theta2=235,
                                      color=LINE, lw=lw, alpha=0.8)
    ax.add_patch(pen_arc)

    # Goal (right)
    ax.plot([105, 107.3, 107.3, 105],
            [30.34, 30.34, 37.66, 37.66],
            color='white', lw=2.5, alpha=0.95)

    # Corner arcs
    for cy in [0, 68]:
        a = matplotlib.patches.Arc((105, cy), 2, 2, angle=0,
                                    theta1=(180 if cy==0 else 90),
                                    theta2=(270 if cy==0 else 180),
                                    color=LINE, lw=lw)
        ax.add_patch(a)

    # Midfield dot
    ax.scatter([52.5], [34], color=LINE, s=40, zorder=5)

    # ── HEATMAP OVERLAY ──────────────────────────────────────────────────────
    # Clamp valid region
    mask = (X_mpl >= 52.5) & (X_mpl <= 107) & (Y_mpl >= 0) & (Y_mpl <= 68)
    
    # Build custom colormap: green → yellow → orange → red (matches image)
    colors_list = ['#00AA00', '#88DD00', '#FFFF00', '#FF8800', '#FF2200', '#CC0000']
    cmap = LinearSegmentedColormap.from_list('xg_heat', colors_list, N=256)

    contour = ax.contourf(X_mpl, Y_mpl, probs,
                           levels=20, cmap=cmap,
                           alpha=0.62, zorder=3,
                           vmin=0.0, vmax=probs.max())

    # Colorbar
    cb_ax = fig.add_axes([0.91, 0.12, 0.025, 0.76])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, probs.max()))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cb_ax)
    cb.set_label('xG Probability', color='white', fontsize=11, labelpad=10)
    cb.ax.yaxis.set_tick_params(color='white', labelcolor='white')
    cb.ax.set_facecolor('#111')
    cb.outline.set_edgecolor('#ffffff33')

    # ── PLAYER DOTS ──────────────────────────────────────────────────────────
    if detections:
        for d in detections:
            if d['role'] == 'Ball':
                continue
            xc, yc = d['pitch_coord']
            xm = 105 - yc
            ym = 34 + (xc - 52.5)
            if d['role'] == 'Attacker':
                ax.scatter(xm, ym, color='#63B3ED', s=130, zorder=8,
                           edgecolors='white', linewidths=1.5)
            elif d['role'] == 'Defender':
                ax.scatter(xm, ym, color='#FC8181', s=130, zorder=8,
                           edgecolors='white', linewidths=1.5)
            elif d['role'] == 'Referee':
                ax.scatter(xm, ym, color='#F6E05E', s=100, zorder=8,
                           edgecolors='white', linewidths=1.2, marker='D')

    # ── BALL ─────────────────────────────────────────────────────────────────
    if ball_pos_mpl:
        xb, yb = ball_pos_mpl
        ax.scatter(xb, yb, color='white', s=140, zorder=10,
                   edgecolors='#222', linewidths=2)
        ax.text(xb + 1.2, yb + 1.2, "Ball",
                color='white', fontsize=9, fontweight='bold', zorder=11,
                path_effects=[pe.withStroke(linewidth=2, foreground='black')])

    # ── WATERMARK / TITLE LABEL ───────────────────────────────────────────────
    ax.text(79, 66.5, "XG-FACTOR  |  DANGER ZONE MAP",
            color='#ffffff40', fontsize=8,
            fontweight='bold', ha='center', va='top',
            fontfamily='monospace')

    # Legend
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#63B3ED',
               markersize=8, label='Attacker', markeredgecolor='white'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#FC8181',
               markersize=8, label='Defender', markeredgecolor='white'),
        Line2D([0],[0], marker='D', color='w', markerfacecolor='#F6E05E',
               markersize=7, label='Referee', markeredgecolor='white'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='white',
               markersize=8, label='Ball', markeredgecolor='black'),
    ]
    leg = ax.legend(handles=legend_items, loc='upper left',
                    facecolor='#0000008c', edgecolor='#ffffff33',
                    labelcolor='white', fontsize=8.5, framealpha=0.85,
                    markerscale=1.2)

    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig


def draw_player_pitch(detections, ball_pos):
    """Broadcast-style player snapshot view."""
    fig = plt.figure(figsize=(12, 7), facecolor='#1A4A1A')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#1A4A1A')
    ax.set_xlim(52.5, 105)
    ax.set_ylim(0, 68)

    GRASS = '#1A4A1A'
    LINE  = '#4CAF50'
    lw = 2.2

    ax.axvline(52.5, color=LINE, lw=lw, alpha=0.9)
    ax.plot([52.5, 105, 105, 52.5], [0, 0, 68, 68], color=LINE, lw=lw, alpha=0.9)
    circle_c = plt.Circle((52.5, 34), 9.15, fill=False, color=LINE, lw=lw, alpha=0.8)
    ax.add_patch(circle_c)
    ax.plot([88.5, 105, 105, 88.5, 88.5],
            [13.85, 13.85, 54.15, 54.15, 13.85], color=LINE, lw=lw, alpha=0.9)
    ax.plot([99.5, 105, 105, 99.5, 99.5],
            [24.85, 24.85, 43.15, 43.15, 24.85], color=LINE, lw=lw, alpha=0.85)
    ax.scatter([93.5], [34], color=LINE, s=30, zorder=5)
    ax.plot([105, 107.3, 107.3, 105],
            [30.34, 30.34, 37.66, 37.66], color='white', lw=2.5, alpha=0.95)
    ax.scatter([52.5], [34], color=LINE, s=40, zorder=5)

    def to_mpl(pc):
        xc, yc = pc
        return 105 - yc, 34 + (xc - 52.5)

    if detections:
        for d in detections:
            if d['role'] == 'Ball':
                continue
            xm, ym = to_mpl(d['pitch_coord'])
            num = d.get('id', '')
            if d['role'] == 'Attacker':
                c, ec, marker = '#63B3ED', 'white', 'o'
            elif d['role'] == 'Defender':
                c, ec, marker = '#FC8181', 'white', 'o'
            else:
                c, ec, marker = '#F6E05E', 'white', 'D'
            ax.scatter(xm, ym, color=c, s=150, zorder=7,
                       edgecolors=ec, linewidths=1.8, marker=marker)
            ax.text(xm, ym, str(num),
                    color='#0D1117', fontsize=6.5, ha='center', va='center',
                    fontweight='bold', zorder=8)

    if ball_pos is not None:
        xb, yb = to_mpl(ball_pos)
        ax.scatter(xb, yb, color='white', s=160, zorder=10,
                   edgecolors='#222', linewidths=2.5)
        ax.text(xb + 1.2, yb + 1.2, "Ball",
                color='white', fontsize=9, fontweight='bold', zorder=11,
                path_effects=[pe.withStroke(linewidth=2, foreground='black')])

    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#63B3ED',
               markersize=8, label='Attacker', markeredgecolor='white'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#FC8181',
               markersize=8, label='Defender', markeredgecolor='white'),
        Line2D([0],[0], marker='D', color='w', markerfacecolor='#F6E05E',
               markersize=7, label='Referee', markeredgecolor='white'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='white',
               markersize=8, label='Ball', markeredgecolor='black'),
    ]
    ax.legend(handles=legend_items, loc='upper left',
              facecolor='#0000008c', edgecolor='#ffffff33',
              labelcolor='white', fontsize=8.5, framealpha=0.85)

    ax.text(79, 66.5, "XG-FACTOR  |  PLAYER SNAPSHOT",
            color='#ffffff40', fontsize=8,
            fontweight='bold', ha='center', va='top', fontfamily='monospace')

    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig


# ── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "⚡  Video Analysis Engine",
    "📊  Tactical Breakdown",
    "🗺️  Pitch Map & Heatmap"
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Video Analysis Engine
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    col_vid, col_results = st.columns([3, 2], gap="large")

    with col_vid:
        st.markdown('<p class="section-header">Upload Set-Piece Footage</p>', unsafe_allow_html=True)

        uploaded_video = st.file_uploader(
            "Drag & drop or click to upload  ·  MP4, WebM, AVI  ·  Up to 500 MB",
            type=["mp4", "webm", "avi"],
            help="Larger files process more frames for higher accuracy",
            label_visibility="visible"
        )

        analyze_btn = st.button("⚡ Run XG-Factor Engine", use_container_width=True, type="primary")
        st_frame = st.empty()
        progress_bar = st.empty()
        status_text  = st.empty()

    with col_results:
        st.markdown('<p class="section-header">Extracted Baseline Features</p>', unsafe_allow_html=True)
        metrics_slot = st.empty()

        # Render cached results in Tab 1 if they exist in session state (so they persist across tab switches)
        if 'latest_features' in st.session_state and 'tactical_df' in st.session_state:
            features = st.session_state['latest_features']
            results_df = st.session_state['tactical_df']
            best_prob = results_df.iloc[0]['xG Probability']
            with metrics_slot.container():
                st.markdown(f"""
                <div class="xg-hero">
                    <div class="xg-hero-label">Maximum xG (Optimal Tactic)</div>
                    <div class="xg-hero-value">{best_prob*100:.1f}%</div>
                    <div class="xg-hero-sub">{results_df.iloc[0]['Strategy']}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="kpi-row">
                    <div class="kpi-card">
                        <div class="kpi-label">📏 Distance to Goal</div>
                        <div class="kpi-value">{features['distance']:.1f}<span class="kpi-unit">m</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">📐 Shot Angle</div>
                        <div class="kpi-value">{np.degrees(features['angle']):.1f}<span class="kpi-unit">°</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">🛡️ Def. Density</div>
                        <div class="kpi-value kpi-accent">{features['density']}<span class="kpi-unit">players</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">⚔️ Attackers in Box</div>
                        <div class="kpi-value kpi-accent">{features['attackers']}<span class="kpi-unit">players</span></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<p class="section-header" style="margin-top:20px">Tactic Rankings</p>', unsafe_allow_html=True)
                for i, row in results_df.iterrows():
                    is_best = (i == 0)
                    card_cls = "strategy-card best" if is_best else "strategy-card"
                    crown = "🏆 " if is_best else ""
                    st.markdown(f"""
                    <div class="{card_cls}">
                        <div>
                            <span class="strategy-rank">#{i+1}</span>
                            <span class="strategy-name">{crown}{row['Strategy']}</span>
                        </div>
                        <span class="strategy-pct">{row['xG Probability']*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

    # ── ANALYSIS LOGIC ───────────────────────────────────────────────────────
    if uploaded_video and analyze_btn:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()

        analyzer = VideoAnalyzer(model_path="yolov8n.pt")
        cap = cv2.VideoCapture(tfile.name)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        duration_s   = total_frames / fps

        latest_features = latest_detections = latest_ball_pos = None
        frame_idx = 0

        prog = progress_bar.progress(0, text="Initialising detection models…")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Render at 960x540 for sharper playback
            frame = cv2.resize(frame, (960, 540))

            out_frame, detections, ball_pos = analyzer.process_frame(frame)
            features = analyzer.extract_tactical_features(ball_pos, detections)

            if features:
                latest_features  = features
                latest_detections = detections
                latest_ball_pos  = ball_pos

            rgb = cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB)
            st_frame.image(rgb, channels="RGB", use_container_width=True)

            frame_idx += 1
            pct = frame_idx / max(total_frames, 1)
            prog.progress(min(pct, 1.0),
                          text=f"Processing frame {frame_idx}/{total_frames}  ·  {pct*100:.0f}%")

        cap.release()
        try:
            tfile.close()
            os.unlink(tfile.name)
        except Exception:
            pass

        progress_bar.empty()
        status_text.success(f"Analysis complete — {frame_idx} frames processed ({duration_s:.1f}s of footage)")

        if latest_features:
            # ── TACTIC SIMULATION ─────────────────────────────────────────
            strategy_names = {
                0: "Short Pass / Lay-off",
                1: "Inswinging Cross (Near Post)",
                2: "Outswinging Cross (Far Post)",
                3: "Direct Shot"
            }
            tactical_results = []
            for code, name in strategy_names.items():
                feat = latest_features.copy()
                feat["delivery"] = code
                tactical_results.append({
                    "Strategy": name,
                    "xG Probability": predict_xg(feat),
                    "_code": code
                })

            results_df = pd.DataFrame(tactical_results).sort_values("xG Probability", ascending=False).reset_index(drop=True)
            min_prob = results_df["xG Probability"].min()
            results_df["Advantage"] = "+{:.0f}% over baseline".format(0)  # placeholder
            results_df["Advantage"] = ((results_df["xG Probability"] - min_prob) / max(min_prob, 0.001) * 100).round(1).astype(str) + "% vs baseline"

            st.session_state.update({
                'tactical_df':       results_df,
                'best_tactic':       results_df.iloc[0]['Strategy'],
                'best_prob':         results_df.iloc[0]['xG Probability'],
                'latest_features':   latest_features,
                'latest_detections': latest_detections,
                'latest_ball_pos':   latest_ball_pos,
            })

            # ── RIGHT PANEL — RESULTS ─────────────────────────────────────
            with metrics_slot.container():
                best_prob = results_df.iloc[0]['xG Probability']
                st.markdown(f"""
                <div class="xg-hero">
                    <div class="xg-hero-label">Maximum xG (Optimal Tactic)</div>
                    <div class="xg-hero-value">{best_prob*100:.1f}%</div>
                    <div class="xg-hero-sub">{results_df.iloc[0]['Strategy']}</div>
                </div>
                """, unsafe_allow_html=True)

                f = latest_features
                st.markdown(f"""
                <div class="kpi-row">
                    <div class="kpi-card">
                        <div class="kpi-label">📏 Distance to Goal</div>
                        <div class="kpi-value">{f['distance']:.1f}<span class="kpi-unit">m</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">📐 Shot Angle</div>
                        <div class="kpi-value">{np.degrees(f['angle']):.1f}<span class="kpi-unit">°</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">🛡️ Def. Density</div>
                        <div class="kpi-value kpi-accent">{f['density']}<span class="kpi-unit">players</span></div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">⚔️ Attackers in Box</div>
                        <div class="kpi-value kpi-accent">{f['attackers']}<span class="kpi-unit">players</span></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<p class="section-header" style="margin-top:20px">Tactic Rankings</p>', unsafe_allow_html=True)
                for i, row in results_df.iterrows():
                    is_best = (i == 0)
                    card_cls = "strategy-card best" if is_best else "strategy-card"
                    crown = "🏆 " if is_best else ""
                    st.markdown(f"""
                    <div class="{card_cls}">
                        <div>
                            <span class="strategy-rank">#{i+1}</span>
                            <span class="strategy-name">{crown}{row['Strategy']}</span>
                        </div>
                        <span class="strategy-pct">{row['xG Probability']*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Tactical Breakdown
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    if 'tactical_df' not in st.session_state:
        st.info("Upload and analyse a video in the first tab to unlock tactical strategy breakdowns.")
    else:
        df = st.session_state['tactical_df']
        best = st.session_state['best_tactic']
        best_p = st.session_state['best_prob']

        col_l, col_r = st.columns(2, gap="large")

        with col_l:
            st.markdown('<p class="section-header">Simulated Tactic Rankings</p>', unsafe_allow_html=True)

            display_df = df[['Strategy', 'xG Probability', 'Advantage']].copy()
            display_df['xG %'] = (display_df['xG Probability'] * 100).round(1).astype(str) + "%"
            st.dataframe(
                display_df[['Strategy', 'xG %', 'Advantage']],
                use_container_width=True,
                hide_index=True,
                height=200
            )

            st.success(f"🏆 **Optimal recommendation:** Execute a **{best}** from this position for the highest scoring probability ({best_p*100:.1f}%).")

        with col_r:
            st.markdown('<p class="section-header">Expected Goal Comparison</p>', unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#161B22')
            ax.set_facecolor('#161B22')

            colors = ['#48BB78' if i == 0 else '#2D3748' for i in range(len(df))]
            bars = ax.barh(df['Strategy'], df['xG Probability'],
                           color=colors, edgecolor='none', height=0.55)

            for bar, val in zip(bars, df['xG Probability']):
                ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                        f"{val*100:.1f}%",
                        va='center', ha='left',
                        color='#A0AEC0', fontsize=9, fontweight='600')

            ax.set_xlim(0, df['xG Probability'].max() * 1.3)
            ax.set_xlabel("xG Probability", color='#718096', fontsize=9)
            ax.tick_params(colors='#A0AEC0', labelsize=8.5)
            ax.yaxis.set_tick_params(pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.xaxis.grid(True, color='#ffffff0f', linewidth=0.8)
            ax.yaxis.grid(True, color='#ffffff0f', linewidth=0.8)
            ax.set_axisbelow(True)

            plt.tight_layout(pad=1.5)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Pitch Map & Heatmap
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    if 'latest_features' not in st.session_state:
        st.info("Upload and analyse a video in the first tab to render the pitch mapping and heatmap.")
    else:
        features   = st.session_state['latest_features']
        detections = st.session_state['latest_detections']
        ball_pos   = st.session_state.get('latest_ball_pos')

        def to_mpl(pc):
            xc, yc = pc
            return 105 - yc, 34 + (xc - 52.5)

        ball_mpl = to_mpl(ball_pos) if ball_pos is not None else None

        col_p, col_h = st.columns(2, gap="large")

        with col_p:
            st.markdown('<p class="section-header">Player Snapshot Matrix</p>', unsafe_allow_html=True)
            fig_p = draw_player_pitch(detections, ball_pos)
            st.pyplot(fig_p, use_container_width=True)
            plt.close(fig_p)

        with col_h:
            st.markdown('<p class="section-header">xG Danger Zone Heatmap</p>', unsafe_allow_html=True)

            # Build XG probability grid
            y_pts = np.linspace(0, 30, 50)
            x_pts = np.linspace(20, 85, 50)
            X_cv, Y_cv = np.meshgrid(x_pts, y_pts)
            grid_size = X_cv.size

            df_grid = pd.DataFrame({
                'angle':     np.arctan2(np.abs(X_cv.flatten() - 52.5), np.maximum(0.1, Y_cv.flatten())),
                'distance':  np.sqrt((X_cv.flatten() - 52.5)**2 + Y_cv.flatten()**2),
                'density':   [features['density']]   * grid_size,
                'delivery':  [features['delivery']]  * grid_size,
                'attackers': [features['attackers']] * grid_size
            })

            model = load_model()
            probs = model.predict_proba(df_grid)[:, 1].reshape(X_cv.shape)

            X_mpl = 105 - Y_cv
            Y_mpl = 34 + (X_cv - 52.5)

            fig_h = draw_football_heatmap(probs, X_mpl, Y_mpl,
                                           ball_pos_mpl=ball_mpl,
                                           detections=detections)
            st.pyplot(fig_h, use_container_width=True)
            plt.close(fig_h)

        # ── HEATMAP LEGEND NOTE ───────────────────────────────────────────
        st.markdown("""
        <div style="background:#161B22; border:1px solid rgba(255,255,255,0.07);
                    border-radius:10px; padding:14px 20px; margin-top:16px;
                    display:flex; gap:24px; flex-wrap:wrap;">
            <span style="font-size:0.82rem; color:#718096;">
                🔴 <b style="color:#E2E8F0;">Red/Orange zones</b> — High xG probability (close range, favourable angle)
            </span>
            <span style="font-size:0.82rem; color:#718096;">
                🟡 <b style="color:#E2E8F0;">Yellow zones</b> — Moderate scoring chance
            </span>
            <span style="font-size:0.82rem; color:#718096;">
                🟢 <b style="color:#E2E8F0;">Green zones</b> — Low probability of scoring
            </span>
        </div>
        """, unsafe_allow_html=True)
