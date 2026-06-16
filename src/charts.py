"""Fungsi pembuat chart Plotly yang dipakai ulang antar halaman.

Setiap fungsi menerima data dan mengembalikan plotly.graph_objects.Figure
dengan layout standar dari styling.base_layout.
"""

import numpy as np
import plotly.graph_objects as go

from . import styling as S


def donut(n_fail, n_success):
    fig = go.Figure(go.Pie(
        labels=["Tidak Berhasil", "Berhasil"], values=[n_fail, n_success],
        hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=[S.NEGATIVE, S.PRIMARY], line=dict(color="#fff", width=2)),
        textinfo="percent", textfont=dict(size=13, color="#fff"),
        hovertemplate="%{label}<br>%{value} UMKM (%{percent})<extra></extra>",
    ))
    total = n_fail + n_success
    fig.add_annotation(text=f"<b>{total}</b><br>UMKM", showarrow=False,
                       font=dict(size=15, color=S.INK))
    lay = S.base_layout(height=270, legend=True)
    fig.update_layout(**lay)
    return fig


def grouped_hist(df, col, nbins=12):
    fig = go.Figure()
    for lab, name, color in [(0, "Tidak Berhasil", S.NEGATIVE), (1, "Berhasil", S.PRIMARY)]:
        fig.add_trace(go.Histogram(
            x=df[df["Success"] == lab][col], name=name, marker_color=color,
            opacity=0.78, nbinsx=nbins,
            hovertemplate=name + "<br>" + col + " %{x}<br>%{y} UMKM<extra></extra>"))
    lay = S.base_layout(height=270)
    fig.update_layout(barmode="overlay", bargap=0.08, **lay)
    fig.update_xaxes(title_text=col, title_font_size=11)
    fig.update_yaxes(title_text="Jumlah", title_font_size=11)
    return fig


PILLAR_SET = {"Business_Plan", "Initial_Capital", "Internet_Usage", "Financial_Record_Keeping"}
MID_SET = {"Industry_Experience", "Professional_Advice"}


def corr_bar(pearson):
    items = sorted(pearson.items(), key=lambda kv: abs(kv[1]))
    feats = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = []
    for f in feats:
        if f in PILLAR_SET:
            colors.append(S.PRIMARY)
        elif f in MID_SET:
            colors.append(S.PRIMARY_SOFT)
        else:
            colors.append(S.GRAY_SOFT)
    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h", marker_color=colors,
        hovertemplate="%{y}<br>korelasi %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=S.BORDER, line_width=1)
    lay = S.base_layout(height=370, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Korelasi Pearson", title_font_size=11)
    return fig


def diverging_bar(chi):
    rows = sorted(chi.items(), key=lambda kv: kv[1]["selisih"])
    feats = [k for k, _ in rows]
    vals = [v["selisih"] for _, v in rows]
    colors = [S.PRIMARY if v >= 0.1 else (S.NEGATIVE if v < 0 else S.GRAY_SOFT) for v in vals]
    cust = [[v["rate_0"], v["rate_1"], v["chi2"], v["p_value"]] for _, v in rows]
    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h", marker_color=colors, customdata=cust,
        hovertemplate=("%{y}<br>rate 0: %{customdata[0]:.2f}  rate 1: %{customdata[1]:.2f}"
                       "<br>selisih %{x:+.3f}<br>chi2 %{customdata[2]:.2f}  "
                       "p %{customdata[3]:.4f}<extra></extra>")))
    fig.add_vline(x=0, line_color=S.MUTED, line_width=1.2)
    lay = S.base_layout(height=370, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Selisih success rate (1 - 0)", title_font_size=11)
    return fig


def ikf_bar(df, ikf_range):
    g = df.groupby("IKF")["Success"].agg(["mean", "count"])
    full = [0, 1, 2, 3, 4]
    rates = [g["mean"].get(k, 0) * 100 for k in full]
    counts = [int(g["count"].get(k, 0)) for k in full]
    colors = []
    for k in full:
        inside = ikf_range[0] <= k <= ikf_range[1]
        base = S.PRIMARY if k >= 3 else S.PRIMARY_SOFT
        colors.append(base if inside else S.GRAY_SOFT)
    text = [f"{r:.0f}%<br>n={c}" for r, c in zip(rates, counts)]
    fig = go.Figure(go.Bar(
        x=[str(k) for k in full], y=rates, marker_color=colors,
        text=text, textposition="outside", textfont=dict(size=11),
        hovertemplate="IKF %{x}<br>success rate %{y:.1f}%<extra></extra>"))
    if 3 >= ikf_range[0] and 3 <= ikf_range[1]:
        fig.add_vrect(x0=2.5, x1=3.5, fillcolor=S.PRIMARY, opacity=0.06, line_width=0)
    lay = S.base_layout(height=330, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Jumlah pilar terpenuhi (IKF)", title_font_size=11)
    fig.update_yaxes(title_text="Success rate (%)", range=[0, 115], title_font_size=11)
    return fig


def ordinal_line(df, col, maxlevel):
    g = df.groupby(col)["Success"].mean() * 100
    x = list(range(1, maxlevel + 1))
    y = [g.get(i, np.nan) for i in x]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers", line=dict(color=S.PRIMARY, width=2.5),
        marker=dict(size=7, color=S.PRIMARY),
        hovertemplate=col + " %{x}<br>success rate %{y:.1f}%<extra></extra>"))
    lay = S.base_layout(height=210, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text=col, title_font_size=10, dtick=1)
    fig.update_yaxes(title_text="Success rate (%)", title_font_size=10)
    return fig


# ---- Halaman 2 -------------------------------------------------------------

def ablation_grouped(abl, metric_dev, metric_test, title):
    d = abl.sort_values("Dev_score")
    names = d["approach"].tolist()
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=d[metric_dev], name="Dev CV", orientation="h",
                         marker_color=S.PRIMARY_SOFT,
                         hovertemplate="%{y}<br>Dev %{x:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=d[metric_test], name="Held-out Test", orientation="h",
                         marker_color=S.PRIMARY,
                         hovertemplate="%{y}<br>Test %{x:.4f}<extra></extra>"))
    lo = min(d[metric_dev].min(), d[metric_test].min()) - 0.02
    lay = S.base_layout(height=300, title=title)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, **lay)
    fig.update_xaxes(range=[lo, 1.002])
    return fig


def threshold_line(sweep, best_t):
    fig = go.Figure()
    for col, name, color in [("F1", "F1", S.PRIMARY), ("precision", "Precision", "#D9A441"),
                             ("recall", "Recall", S.NEGATIVE)]:
        fig.add_trace(go.Scatter(
            x=sweep["threshold"], y=sweep[col], mode="lines+markers", name=name,
            line=dict(color=color, width=2.2), marker=dict(size=5),
            hovertemplate=name + " %{y:.3f} @ t=%{x:.3f}<extra></extra>"))
    fig.add_vline(x=best_t, line_dash="dash", line_color=S.MUTED,
                  annotation_text=f"Best t = {best_t:.3f}", annotation_position="top")
    lay = S.base_layout(height=330)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Decision threshold", title_font_size=11)
    fig.update_yaxes(title_text="Skor", range=[0, 1.02], title_font_size=11)
    return fig


def confusion_heat(cm, normalized=False):
    z = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
    if normalized:
        z = z / z.sum(axis=1, keepdims=True)
        text = [[f"{v:.2f}" for v in row] for row in z]
    else:
        text = [[str(int(v)) for v in row] for row in z]
    labels = ["Tidak Berhasil", "Berhasil"]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, text=text, texttemplate="%{text}",
        textfont=dict(size=18, color=S.INK),
        colorscale=[[0, "#fff"], [1, S.PRIMARY]], showscale=False,
        hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{z}<extra></extra>"))
    lay = S.base_layout(height=300, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Prediksi", title_font_size=11, side="bottom")
    fig.update_yaxes(title_text="Aktual", title_font_size=11, autorange="reversed")
    return fig


def roc_curve_fig(roc, auc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                             line=dict(color=S.PRIMARY, width=2.5),
                             name=f"ROC (AUC={auc:.3f})",
                             hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color=S.GRAY, dash="dash", width=1.2),
                             name="Baseline", hoverinfo="skip"))
    lay = S.base_layout(height=290, title="ROC Curve")
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="False Positive Rate", title_font_size=11)
    fig.update_yaxes(title_text="True Positive Rate", title_font_size=11)
    return fig


def pr_curve_fig(pr, ap, baseline=0.24):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines",
                             line=dict(color=S.PRIMARY, width=2.5),
                             name=f"PR (AP={ap:.3f})",
                             hovertemplate="Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>"))
    fig.add_hline(y=baseline, line_dash="dash", line_color=S.GRAY,
                  annotation_text=f"Baseline {baseline:.2f}", annotation_position="bottom right")
    lay = S.base_layout(height=290, title="Precision-Recall Curve")
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Recall", title_font_size=11)
    fig.update_yaxes(title_text="Precision", range=[0, 1.03], title_font_size=11)
    return fig


def shap_bar(imp):
    d = imp.sort_values("mean_abs_shap")
    colors = [S.PRIMARY if e else S.GRAY_SOFT for e in d["is_engineered"]]
    fig = go.Figure(go.Bar(
        x=d["mean_abs_shap"], y=d["feature"], orientation="h", marker_color=colors,
        hovertemplate="%{y}<br>mean|SHAP| %{x:.3f}<extra></extra>"))
    lay = S.base_layout(height=380, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="mean(|SHAP value|)", title_font_size=11)
    return fig


def risk_scatter(scatter):
    fig = go.Figure()
    for tier, color in S.TIER_COLORS.items():
        d = scatter[scatter["tier"] == tier]
        jitter = np.random.uniform(-0.13, 0.13, len(d))
        fig.add_trace(go.Scatter(
            x=d["IKF"] + jitter, y=d["prob"], mode="markers", name=tier,
            marker=dict(color=color, size=8, opacity=0.7,
                        line=dict(width=0.5, color="#fff")),
            hovertemplate=tier + "<br>IKF %{x:.0f}<br>prob %{y:.2f}<extra></extra>"))
    for b in (0.3, 0.7):
        fig.add_hline(y=b, line_dash="dash", line_color=S.GRAY, line_width=1)
    lay = S.base_layout(height=330)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Formalization Readiness Index", title_font_size=11)
    fig.update_yaxes(title_text="Success probability", range=[-0.03, 1.03], title_font_size=11)
    return fig


def counterfactual_bar(cf):
    d = cf.sort_values("avg_uplift_pct")
    fig = go.Figure(go.Bar(
        x=d["avg_uplift_pct"], y=d["pillar"], orientation="h",
        marker_color=S.PRIMARY, text=[f"+{v:.1f}%" for v in d["avg_uplift_pct"]],
        textposition="outside", textfont=dict(size=12),
        hovertemplate="%{y}<br>rata-rata kenaikan +%{x:.1f}%<extra></extra>"))
    lay = S.base_layout(height=300, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Rata-rata kenaikan success probability (%)",
                     range=[0, d["avg_uplift_pct"].max() * 1.2], title_font_size=11)
    return fig


def gauge(prob, threshold=0.5):
    pct = prob * 100
    color = S.PRIMARY if prob >= 0.7 else ("#D9A441" if prob >= 0.3 else S.NEGATIVE)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number=dict(suffix="%", font=dict(size=34, color=S.INK)),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor=S.BORDER),
            bar=dict(color=color, thickness=0.75),
            bgcolor="#fff", borderwidth=0,
            steps=[dict(range=[0, 30], color=S.PRIMARY_FAINT),
                   dict(range=[30, 70], color="#FBF1DD"),
                   dict(range=[70, 100], color=S.PRIMARY_FAINT)],
            threshold=dict(line=dict(color=S.MUTED, width=2), thickness=0.8,
                           value=threshold * 100)),
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family=S.PLOT_FONT))
    return fig


def uplift_bar_single(uplift):
    items = sorted(uplift.items(), key=lambda kv: kv[1])
    feats = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=vals, y=feats, orientation="h", marker_color=S.PRIMARY,
        text=[f"+{v:.1f}%" for v in vals], textposition="outside",
        hovertemplate="%{y}<br>+%{x:.1f}% peluang<extra></extra>"))
    lay = S.base_layout(height=240, legend=False)
    fig.update_layout(**lay)
    fig.update_xaxes(title_text="Kenaikan peluang jika pilar dipenuhi (%)",
                     range=[0, (max(vals) if vals else 1) * 1.25], title_font_size=11)
    return fig
