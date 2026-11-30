#version 450

layout(push_constant) uniform GridDrawPC {
#ifdef GRID_BAND_INTERIOR
    layout(offset = 8) float pitch;
    layout(offset = 48) float first_band_y;
    float band_half_height;
    float band_pitch;
    float first_row;
#else
    // The existing fragment push constants occupy the preceding 96 bytes.
    layout(offset = 96) float first_band_y;
    float band_half_height;
    float band_pitch;
#endif
} pc;

#ifdef GRID_BAND_INTERIOR
layout(location = 0) flat out float row_period;
#endif

void main() {
#ifndef GRID_BAND_INTERIOR
    if (pc.band_half_height == 0.0) {
        vec2 pos = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
        gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
        return;
    }
#endif

    const vec2 corners[6] = vec2[6](
        vec2(-1, -1), vec2(1, -1), vec2(1, 1),
        vec2(-1, -1), vec2(1, 1), vec2(-1, 1)
    );
    vec2 corner = corners[gl_VertexIndex];
    float y = pc.first_band_y + float(gl_InstanceIndex) * pc.band_pitch + corner.y * pc.band_half_height;
    // The grid scissor clips the band horizontally. The fragment shader finds individual dots.
    gl_Position = vec4(corner.x, y, 0.0, 1.0);
#ifdef GRID_BAND_INTERIOR
    row_period = (pc.first_row + float(gl_InstanceIndex)) * pc.pitch;
#endif
}
