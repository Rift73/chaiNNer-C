#version 450

layout(push_constant) uniform PreviewPC {
    vec2 viewport_size;
    float checker_size_px;
    uint flags;
    vec4 pane_rect;    // x0, y0, x1, y1 in screen px
    vec4 image_rect;   // x0, y0, x1, y1 in screen px
    vec4 bg_color;     // rgba: empty pane background or solid image backdrop
    vec4 checker_a;    // rgba: checkerboard color A
    vec4 checker_b;    // rgba: checkerboard color B
    vec4 style_params; // x: corner_radius_px, y: opacity, z: border_width_px, w: unused
    vec4 border_color; // rgba: optional pane border
} pc;

layout(location = 0) out vec2 v_screen_px;

void main() {
    const vec2 kCorners[6] = vec2[6](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
    );
    vec2 corner = kCorners[gl_VertexIndex];
    vec2 pos = mix(pc.pane_rect.xy, pc.pane_rect.zw, corner);
    v_screen_px = pos;

    vec2 ndc = (pos / max(pc.viewport_size, vec2(1.0))) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
