#version 450
#extension GL_GOOGLE_include_directive : require

#ifdef GRID_BAND_INTERIOR
layout(push_constant) uniform GridBandPC {
    vec2 center;
    float pitch;
    float reciprocal_pitch;
    vec4 bg_rgba;
    vec4 dot_rgba;
    // Bytes 48 through 63 hold the vertex stage's band geometry.
    layout(offset = 64) float dot_radius;
    float tile_data[15];
} pc;
#else
layout(push_constant) uniform GridPC {
    vec2 viewport_size;
    vec2 center;
    float pitch;
    float dot_radius;
    float top_bar_h;
    float bottom_bar_h;
    vec4 bg_rgba;
    vec4 dot_rgba;
    vec4 canvas_bounds;
    vec4 surround_rgb_and_radius;
    // Skip the three words used by the vertex stage's lattice geometry.
    layout(offset = 108) float area_00;
    float area_01;
    float area_11;
} pc;
#endif

layout(location = 0) out vec4 out_color;

#if !defined(GRID_BAND_INTERIOR) || defined(GRID_BAND_DENSE)
float single_texel_coverage(vec2 sample_pos, float area) {
    vec2 weight = max(vec2(1.0) - abs(sample_pos), vec2(0.0));
    return area * weight.x * weight.y;
}
#endif

#if !defined(GRID_BAND_MASK) && !defined(GRID_BAND_DENSE) && !defined(GRID_BAND_INTEGRAL)
float tiny_tile_coverage(vec2 sample_pos, float area_00, float area_01, float area_11) {
    // The 2x2 source tile is symmetric, with transparent texels outside it.
    vec2 w0 = max(vec2(1.0) - abs(sample_pos), vec2(0.0));
    vec2 w1 = max(vec2(1.0) - abs(sample_pos - vec2(1.0)), vec2(0.0));
    float top = area_00 * w0.x + area_01 * w1.x;
    float bottom = area_01 * w0.x + area_11 * w1.x;
    return top * w0.y + bottom * w1.y;
}
#endif

#ifdef GRID_BAND_INTERIOR
layout(location = 0) flat in float row_period;

#ifdef GRID_BAND_MASK
float mask_texel(ivec2 texel, int side) {
    if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, ivec2(side)))) return 0.0;
    int row = max(texel.x, texel.y);
    return pc.tile_data[row * (row + 1) / 2 + min(texel.x, texel.y)];
}

float mask_tile_coverage(vec2 sample_pos, float ink_side) {
    if (any(lessThanEqual(sample_pos, vec2(-1.0))) || any(greaterThanEqual(sample_pos, vec2(ink_side)))) return 0.0;
    ivec2 base = ivec2(floor(sample_pos));
    vec2 weight = fract(sample_pos);
    int side = int(ink_side);
    float top = mix(mask_texel(base, side), mask_texel(base + ivec2(1, 0), side), weight.x);
    float bottom = mix(mask_texel(base + ivec2(0, 1), side), mask_texel(base + ivec2(1, 1), side), weight.x);
    return mix(top, bottom, weight.y);
}
#endif

#ifdef GRID_BAND_INTEGRAL
struct DiskCuts {
    vec3 reach;
    vec3 square;
    vec3 integral;
    vec3 orientation;
};

DiskCuts disk_cuts(int base, int side) {
    // Coincident cuts give exactly zero area for any texel beyond the source tile.
    ivec3 i = clamp(ivec3(base) + ivec3(0, 1, 2), ivec3(0), ivec3(side));
    vec3 offset = vec3(i) - vec3(pc.dot_radius);
    vec3 reach = min(abs(offset), vec3(pc.dot_radius));
    return DiskCuts(reach, reach * reach, vec3(pc.tile_data[i.x], pc.tile_data[i.y], pc.tile_data[i.z]), sign(offset));
}

vec3 disk_prefix_row(DiskCuts x, DiskCuts y, int row, float rr) {
    // If the corner lies outside the disk, subtract both caps from the quadrant.
    // Cut zero is at -radius, so its integral is the entire positive quadrant.
    vec3 outside = x.integral + vec3(y.integral[row] - pc.tile_data[0]);
    vec3 inside = x.reach * y.reach[row];
    vec3 area = mix(outside, inside, lessThanEqual(x.square + vec3(y.square[row]), vec3(rr)));
    return x.orientation * y.orientation[row] * area;
}

float integral_tile_coverage(vec2 sample_pos, float ink_side) {
    if (any(lessThanEqual(sample_pos, vec2(-1.0))) || any(greaterThanEqual(sample_pos, vec2(ink_side)))) return 0.0;

    vec2 base = floor(sample_pos);
    vec2 lo = base - vec2(pc.dot_radius);
    vec2 hi = lo + vec2(2.0);
    float rr = pc.dot_radius * pc.dot_radius;
    vec2 nearest = max(max(lo, -hi), vec2(0.0));
    if (dot(nearest, nearest) >= rr) return 0.0;
    vec2 farthest = max(abs(lo), abs(hi));
    if (dot(farthest, farthest) <= rr) return 1.0;

    // Four neighboring texels share a 3x3 grid of cumulative area samples.
    DiskCuts x = disk_cuts(int(base.x), int(ink_side));
    DiskCuts y = disk_cuts(int(base.y), int(ink_side));
    vec3 row0 = disk_prefix_row(x, y, 0, rr);
    vec3 row1 = disk_prefix_row(x, y, 1, rr);
    vec3 row2 = disk_prefix_row(x, y, 2, rr);
    vec3 top_strip = row1 - row0;
    vec3 bottom_strip = row2 - row1;
    vec2 top = clamp(top_strip.yz - top_strip.xy, 0.0, 1.0);
    vec2 bottom = clamp(bottom_strip.yz - bottom_strip.xy, 0.0, 1.0);
    vec2 weight = fract(sample_pos);
    return mix(mix(top.x, top.y, weight.x), mix(bottom.x, bottom.y, weight.x), weight.y);
}
#endif

void drawSdrLayer() {
#if defined(GRID_BAND_DENSE)
    const float ink_side = 1.0;
#elif defined(GRID_BAND_MASK) || defined(GRID_BAND_INTEGRAL)
    float ink_side = ceil(2.0 * pc.dot_radius);
#else
    float ink_side = pc.dot_radius > 0.5 ? 2.0 : 1.0;
#endif
    vec2 ink_center = pc.center + vec2(0.5 * ink_side - pc.dot_radius);
    vec2 half_pitch = vec2(0.5 * pc.pitch);
    vec2 shifted = gl_FragCoord.xy - ink_center + half_pitch;
#ifdef GRID_BAND_DENSE
    // A full-height quad covers these nearly touching rows. At 2 px the
    // division by the period is exact binary scaling.
    vec2 phase = pc.pitch == 2.0 ? shifted - 2.0 * floor(shifted * 0.5) : mod(shifted, pc.pitch);
    float coverage = single_texel_coverage(phase - half_pitch, pc.tile_data[0]);
#else
    // The CPU selects this variant only when the reciprocal cannot change an inked column's period.
    float column_period = floor(shifted.x * pc.reciprocal_pitch) * pc.pitch;
    vec2 local = (shifted - vec2(column_period, row_period)) - half_pitch;
    vec2 sample_pos = local + vec2(0.5 * (ink_side - 1.0));
#if defined(GRID_BAND_INTEGRAL)
    float coverage = integral_tile_coverage(sample_pos, ink_side);
#elif defined(GRID_BAND_MASK)
    float coverage = mask_tile_coverage(sample_pos, ink_side);
#else
    float coverage = tiny_tile_coverage(sample_pos, pc.tile_data[0], pc.tile_data[1], pc.tile_data[2]);
#endif
#endif
    out_color = vec4(mix(pc.bg_rgba.rgb, pc.dot_rgba.rgb, coverage * pc.dot_rgba.a), 1.0);
}

#else
const float pi = 3.14159265359;

// Integral of the upper semicircle from 0 to x.
float circle_integral(float x, float radius) {
    float height = sqrt(max(radius * radius - x * x, 0.0));
    return 0.5 * (x * height + radius * radius * asin(clamp(x / radius, 0.0, 1.0)));
}

float circle_prefix_area(vec2 corner, float radius) {
    vec2 reach = min(abs(corner), vec2(radius));
    float flat_end = min(reach.x, sqrt(max(radius * radius - reach.y * reach.y, 0.0)));
    float area = reach.y * flat_end;
    if (flat_end < reach.x) area += circle_integral(reach.x, radius) - circle_integral(flat_end, radius);
    return sign(corner.x) * sign(corner.y) * area;
}

// Paint the SVG circle centered at (radius, radius) into one source texel.
float tile_pixel_coverage(vec2 pixel, float radius) {
    vec2 lo = pixel - vec2(radius);
    vec2 hi = lo + vec2(1.0);
    vec2 nearest = max(max(lo, -hi), vec2(0.0));
    float rr = radius * radius;
    if (dot(nearest, nearest) >= rr) return 0.0;
    vec2 farthest = max(abs(lo), abs(hi));
    if (dot(farthest, farthest) <= rr) return 1.0;
    return clamp(circle_prefix_area(hi, radius) + circle_prefix_area(lo, radius)
        - circle_prefix_area(vec2(lo.x, hi.y), radius) - circle_prefix_area(vec2(hi.x, lo.y), radius), 0.0, 1.0);
}

float dot_coverage(vec2 px) {
    float radius = pc.dot_radius;
    float ink_area = pi * radius * radius;
    // Preserve average ink density when repeated texels are too close to resolve.
    if (pc.pitch < 2.0) return ink_area / (pc.pitch * pc.pitch);

    // The SVG pattern moves its rasterized tile by -radius. Select the nearest tile
    // by the center of its painted texels, then apply the fractional translation filter.
    float ink_side = ceil(2.0 * radius);
    vec2 ink_center = pc.center + vec2(0.5 * ink_side - radius);
    vec2 local = mod(px - ink_center + vec2(0.5 * pc.pitch), pc.pitch) - vec2(0.5 * pc.pitch);
    if (any(greaterThanEqual(abs(local), vec2(0.5 * (ink_side + 1.0))))) return 0.0;
    vec2 sample_pos = local + vec2(0.5 * (ink_side - 1.0));
    if (ink_side == 1.0) {
        return single_texel_coverage(sample_pos, ink_area);
    }
    if (ink_side == 2.0) {
        return tiny_tile_coverage(sample_pos, pc.area_00, pc.area_01, pc.area_11);
    }
    vec2 base = floor(sample_pos);
    vec2 weight = fract(sample_pos);
    float top = mix(tile_pixel_coverage(base, radius), tile_pixel_coverage(base + vec2(1.0, 0.0), radius), weight.x);
    float bottom = mix(tile_pixel_coverage(base + vec2(0.0, 1.0), radius),
        tile_pixel_coverage(base + vec2(1.0), radius), weight.x);
    return mix(top, bottom, weight.y);
}

float canvas_coverage(vec2 px) {
    float radius = pc.surround_rgb_and_radius.a;
    if (radius <= 0.0) return 1.0;
    vec2 extent = pc.canvas_bounds.zw - pc.canvas_bounds.xy;
    radius = min(radius, 0.5 * min(extent.x, extent.y));
    vec2 edge = min(px - pc.canvas_bounds.xy, pc.canvas_bounds.zw - px);
    if (max(edge.x, edge.y) >= radius) return 1.0;
    return clamp(radius + 0.5 - length(vec2(radius) - edge), 0.0, 1.0);
}

void drawSdrLayer() {
    vec2 px = gl_FragCoord.xy;
    vec3 bg = pc.bg_rgba.rgb;

    if (px.y < pc.top_bar_h || px.y > pc.viewport_size.y - pc.bottom_bar_h) {
        out_color = vec4(bg, 1.0);
        return;
    }

    vec3 color = mix(bg, pc.dot_rgba.rgb, dot_coverage(px) * pc.dot_rgba.a);
    out_color = vec4(mix(pc.surround_rgb_and_radius.rgb, color, canvas_coverage(px)), 1.0);
}
#endif

#include "present_sdr.inc"
