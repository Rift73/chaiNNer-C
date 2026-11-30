#version 450

layout(push_constant) uniform RectPC {
    vec2 viewport_size;
} pc;

// Per-instance attributes (VK_VERTEX_INPUT_RATE_INSTANCE)
layout(location = 0) in vec4 in_bounds; // x0, y0, x1, y1 (screen px)
layout(location = 1) in vec4 in_fill;   // rgba
layout(location = 2) in vec4 in_border; // rgba
layout(location = 3) in vec4 in_params; // mode-specific parameters, mode

layout(location = 0) out vec2 v_local_px;
layout(location = 1) flat out vec2 v_half_size;
layout(location = 2) flat out vec4 v_fill;
layout(location = 3) flat out vec4 v_border;
layout(location = 4) flat out vec4 v_params;

const float kExactRect = 0.5;

#ifndef UI_PLAIN_RECT
const float kSliderRail = 5.0;
const float kSliderGradientRail = 6.0;
const float kColorSwatch = 9.0;
const float kPreviewIconButton = 11.0;
#endif

void main() {
    const vec2 kCorners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 corner = kCorners[gl_VertexIndex];
    float pad = max(in_params.z, 1.5);
    vec2 p0 = in_bounds.xy - vec2(pad);
    vec2 p1 = in_bounds.zw + vec2(pad);
    vec2 half_size = 0.5 * (in_bounds.zw - in_bounds.xy);
    bool exact_bounds = in_params.w == kExactRect;
#ifndef UI_PLAIN_RECT
    exact_bounds = exact_bounds || in_params.w == kSliderRail || in_params.w == kSliderGradientRail
        || in_params.w == kColorSwatch || in_params.w == kPreviewIconButton;
    if (in_params.w == kSliderGradientRail) {
        float border = min(in_fill.z, min(half_size.x, half_size.y));
        float inner_left = in_bounds.x + border;
        float inner_right = in_bounds.z - border;
        // Neighboring stop pairs share the exact edge, with padding only on the rail's perimeter.
        if (in_border.z > 0.0) p0.x = mix(inner_left, inner_right, in_border.z);
        if (in_border.w < 1.0) p1.x = mix(inner_left, inner_right, in_border.w);
    }
#endif
    vec2 pos = vec2(corner.x == 0.0 ? p0.x : p1.x, corner.y == 0.0 ? p0.y : p1.y);
    vec2 center = 0.5 * (in_bounds.xy + in_bounds.zw);

    v_local_px = pos - center;
    v_fill = in_fill;
    v_border = in_border;
    v_half_size = exact_bounds ? half_size : max(half_size, vec2(0.5));
#ifdef UI_PLAIN_RECT
    float radius = clamp(in_params.x, 0.0, min(v_half_size.x, v_half_size.y));
    float border_width = in_params.y > 0.001 && in_border.a > 0.001 ? in_params.y : 0.0;
    v_params = vec4(radius, border_width, 0.5 * max(in_params.z, 0.75), 0.0);
#else
    v_params = in_params;
#endif

    vec2 ndc = (pos / max(pc.viewport_size, vec2(1.0))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
