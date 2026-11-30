#version 450

layout(push_constant) uniform TextPC {
    vec2 viewport_size;
} pc;

// Per-instance attributes (VK_VERTEX_INPUT_RATE_INSTANCE)
layout(location = 0) in vec4 in_bounds; // x0, y0, x1, y1 (screen px)
layout(location = 1) in vec4 in_uv;     // u0, v0, u1, v1
layout(location = 2) in vec4 in_color;  // rgba

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;

void main() {
    const vec2 kCorners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 corner = kCorners[gl_VertexIndex];
    vec2 pos = mix(in_bounds.xy, in_bounds.zw, corner);
    v_uv = mix(in_uv.xy, in_uv.zw, corner);
    v_color = in_color;

    vec2 ndc = (pos / max(pc.viewport_size, vec2(1.0))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
