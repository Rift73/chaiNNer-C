#version 450

layout(push_constant) uniform EdgePC {
    vec2 viewport_size;
    vec2 _pad;
    vec4 underlay_rgba; // rgb = theme.bg_700 (var(--bg-700))
} pc;

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec4 in_color;
layout(location = 2) in vec4 in_metrics; // signed_dist_px, half_width_px, underlay_half_width_px, px_per_graph
layout(location = 3) in vec4 in_dash;    // arc_graph, total_len_graph, dash_offset_graph, dash_len_graph

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec4 v_metrics;
layout(location = 2) out vec4 v_dash;

void main() {
    v_color = in_color;
    v_metrics = in_metrics;
    v_dash = in_dash;
    vec2 ndc = (in_pos / max(pc.viewport_size, vec2(1.0))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
