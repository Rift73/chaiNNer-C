#version 450
#extension GL_GOOGLE_include_directive : require

layout(push_constant) uniform EdgePC {
    vec2 viewport_size;
    vec2 _pad;
    vec4 underlay_rgba; // rgb = theme.bg_700 (var(--bg-700))
} pc;

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec4 v_metrics; // signed_dist_px, half_width_px, underlay_half_width_px, px_per_graph
layout(location = 2) in vec4 v_dash;    // arc_graph, total_len_graph, dash_offset_graph, dash_len_graph

layout(location = 0) out vec4 out_color;

void drawSdrLayer() {
    float perp_dist = abs(v_metrics.x);
    float half_w = max(v_metrics.y, 0.5);

    // Solid edge fast path (idle / finished / non-executing / draft wire).
    if (v_metrics.w <= 0.0 || v_dash.w <= 0.0) {
        float alpha = 1.0 - smoothstep(half_w - 0.85, half_w + 0.85, perp_dist);
        if (alpha <= 0.001) {
            discard;
        }
        out_color = vec4(v_color.rgb, v_color.a * alpha);
        return;
    }

    float dash_len = v_dash.w;
    float period = dash_len * 2.0;
    float arc_graph = v_dash.x;
    float total_len = max(v_dash.y, 0.0);
    float dash_offset = v_dash.z;
    float px_per_graph = v_metrics.w;

    // Exact SVG stroke-dasharray (dash_len on / dash_len off) + stroke-dashoffset + stroke-linecap: round,
    // clipped strictly to [0, total_len] so dashes outside the curve never project phantom round caps.
    float shifted = arc_graph + dash_offset;
    float nearest_idx = floor((shifted + 0.5 * dash_len) / period);
    float dash_start = nearest_idx * period - dash_offset;
    float dash_end = dash_start + dash_len;

    float fg_cov = 0.0;
    if (dash_end > 0.0 && dash_start < total_len) {
        float clipped_start = max(dash_start, 0.0);
        float clipped_end = min(dash_end, total_len);
        float along_graph = max(max(clipped_start - arc_graph, arc_graph - clipped_end), 0.0);
        float along_px = along_graph * px_per_graph;
        float fg_dist = length(vec2(along_px, perp_dist));
        fg_cov = 1.0 - smoothstep(half_w - 0.85, half_w + 0.85, fg_dist);
    }

    float bg_cov = 0.0;
    if (v_metrics.z > 0.0) {
        float bg_half_w = max(v_metrics.z, 0.5);
        bg_cov = 1.0 - smoothstep(bg_half_w - 0.85, bg_half_w + 0.85, perp_dist);
    }

    float total_cov = max(fg_cov, bg_cov);
    if (total_cov <= 0.001) {
        discard;
    }

    float fg_weight = clamp(fg_cov / total_cov, 0.0, 1.0);
    vec3 rgb = mix(pc.underlay_rgba.rgb, v_color.rgb, fg_weight);
    out_color = vec4(rgb, v_color.a * total_cov);
}

#include "present_sdr.inc"
