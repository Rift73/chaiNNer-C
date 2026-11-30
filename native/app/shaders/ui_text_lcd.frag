#version 450

layout(constant_id = 0) const bool kQuantizeLcd16 = false;

layout(set = 0, binding = 0) uniform sampler2D u_atlas;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;

layout(location = 0) out vec4 out_coverage;

void main() {
    // One screen row maps to three mask rows. The UV is centered on the green row.
    ivec2 center = ivec2(v_uv * vec2(textureSize(u_atlas, 0)));
    vec3 coverage = vec3(
        texelFetch(u_atlas, center - ivec2(0, 1), 0).r,
        texelFetch(u_atlas, center, 0).r,
        texelFetch(u_atlas, center + ivec2(0, 1), 0).r
    );
    if (kQuantizeLcd16) {
        // Skia's software LCD16 blitter takes the top five bits of each mask
        // byte, maps 31 to 32, then applies paint alpha at integer precision.
        uvec3 mask = uvec3(coverage * 255.0 + 0.5) >> 3u;
        mask += mask >> 4u;
        uint alpha = uint(clamp(v_color.a, 0.0, 1.0) * 255.0 + 0.5);
        coverage = vec3((mask * (alpha + 1u)) >> 8u) * (1.0 / 32.0);
    } else {
        coverage *= v_color.a;
    }
    if (!any(greaterThan(coverage, vec3(0.0)))) discard;
    // CONSTANT_COLOR supplies the ink, while ONE_MINUS_SRC_COLOR attenuates
    // the already painted background independently in each color channel.
    out_coverage = vec4(coverage, 0.0);
}
