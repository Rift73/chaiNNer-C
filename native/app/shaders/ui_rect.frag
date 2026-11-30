#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) in vec2 v_local_px;
layout(location = 1) flat in vec2 v_half_size;
layout(location = 2) flat in vec4 v_fill;
layout(location = 3) flat in vec4 v_border;
layout(location = 4) flat in vec4 v_params; // mode-dependent, or plain radius, border width, half AA

layout(location = 0) out vec4 out_color;

float roundedBoxSDF(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
#ifdef UI_PLAIN_RECT
    // Inside the straight strips at most one component contributes to length().
    if (min(q.x, q.y) <= 0.0) return max(q.x, q.y) - r;
    return length(q) - r;
#else
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
#endif
}

float rectCoverage(float distance_px, float half_aa) {
    return 1.0 - smoothstep(-half_aa, half_aa, distance_px);
}

vec4 rectBorderColor(float inner_distance, float half_aa) {
    float border_mix = clamp(1.0 - rectCoverage(inner_distance, half_aa), 0.0, 1.0);
    return mix(v_fill, v_border, border_mix);
}

#ifdef UI_PLAIN_RECT

void drawSdrLayer() {
    float d = roundedBoxSDF(v_local_px, v_half_size, v_params.x);
    float inner_distance = d + v_params.y;
    float half_aa = v_params.z;
    if (inner_distance <= -half_aa) {
        out_color = v_fill;
        return;
    }

    float outer = rectCoverage(d, half_aa);
    if (outer <= 0.001) discard;
    vec4 col = v_params.y > 0.0 ? rectBorderColor(inner_distance, half_aa) : v_fill;
    out_color = vec4(col.rgb, col.a * outer);
}

#else

const float kSliderRail = 5.0;
const float kSliderGradientRail = 6.0;
const float kLeftInputAddon = 7.0;
const float kRightRoundedInput = 8.0;
const float kColorSwatch = 9.0;
const float kProgressBar = 10.0;
const float kPreviewIconButton = 11.0;
const float kSpinner = 12.0;
const float kAttachedChoice = 16.0;

layout(set = 0, binding = 0) uniform sampler2D u_base_atlas;

float selectionStroke(float width, float aa, float box_distance, float box_coverage) {
    vec2 edge_distance = v_half_size - abs(v_local_px);
    float diameter = min(width, 2.0 * min(v_half_size.x, v_half_size.y));
    if (diameter <= 0.0 || min(edge_distance.x, edge_distance.y) > diameter + aa) {
        return 0.0;
    }
    if (diameter < 0.5) {
        // Average the dots when their period is less than one screen pixel.
        float inside = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, box_distance + diameter);
        return (3.14159265 / 8.0) * clamp(1.0 - inside / box_coverage, 0.0, 1.0);
    }

    float radius = 0.5 * diameter;
    vec2 span = 2.0 * v_half_size - vec2(diameter);
    // Start and end each side at its corner dots, with about one diameter between dots.
    vec2 intervals = max(vec2(1.0), round(span / (2.0 * diameter)));
    vec2 pitch = span / intervals;
    vec2 along = v_local_px + v_half_size - vec2(radius);
    vec2 index = clamp(round(along / max(pitch, vec2(0.001))), vec2(0.0), intervals);
    vec2 offset = along - pitch * index;
    float horizontal = length(vec2(offset.x, edge_distance.y - radius));
    float vertical = length(vec2(edge_distance.x - radius, offset.y));
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, min(horizontal, vertical) - radius);
}

vec3 socketAccent() {
    const uvec2 palette[13] = uvec2[13](
#define SOCKET_ACCENT(type, regular, comfort) uvec2(regular, comfort),
#include "socket_colors.inc"
#undef SOCKET_ACCENT
        uvec2(0x718096u)
    );
    uint mask = uint(v_border.x);
    int count = bitCount(mask);
    if (count > 1) {
        // CSS conic-gradient starts at the right and goes clockwise in screen space.
        float turn = fract(atan(v_local_px.y, v_local_px.x) / 6.28318530718);
        int sector = min(int(turn * float(count)), count - 1);
        for (int i = 0; i < sector; ++i) {
            mask &= mask - 1u;
        }
    }
    int index = mask == 0u ? 12 : findLSB(mask);
    int theme = int(v_border.y); // 0: dark, 1: light, 2: ComfortUI
    uint packed = theme == 1 && index == 5 ? 0u : palette[index][int(theme == 2)];
    return vec3(uvec3(packed >> 16u, packed >> 8u, packed) & 255u) / 255.0;
}

vec3 unpackRgb24(float encoded_rgb) {
    uint rgb = uint(encoded_rgb);
    return vec3(uvec3(rgb >> 16u, rgb >> 8u, rgb) & 255u) / 255.0;
}

float sliderCoverage(float distance_px) {
    return 1.0 - smoothstep(-0.5, 0.5, distance_px);
}

vec4 paintSliderRail() {
    // fill = body RGB24, track RGB24, projected CSS border width, card alpha
    // border = stop colors RGB24, stop interval start/end over the inner width
    // params = pixels per DIP, value fraction, signed opacity (negative in Light mode), mode
    float px_per_dip = v_params.x;
    float half_min = min(v_half_size.x, v_half_size.y);
    float radius = min(6.0 * px_per_dip, half_min);
    float border = min(v_fill.z, half_min);
    float box_distance = roundedBoxSDF(v_local_px, v_half_size, radius);
    float coverage = sliderCoverage(box_distance);
    if (coverage <= 0.001) discard;

    float fraction = v_params.y;
    bool divider_visible = fraction > 0.0 && fraction < 1.0;
    float divider_x = mix(-v_half_size.x, v_half_size.x, fraction);
    float filled = divider_visible ? sliderCoverage(v_local_px.x - divider_x) : fraction;
    bool light = v_params.z < 0.0;
    vec3 edge = unpackRgb24(float(light ? 0xe2e8f0u : 0x4f5765u));
    vec3 interior = mix(unpackRgb24(v_fill.y), edge, filled);

    float strip_top = v_half_size.y - 4.0 * px_per_dip;
    if (v_params.w == kSliderGradientRail && v_local_px.y > strip_top - 0.5) {
        float inner_width = max(2.0 * (v_half_size.x - border), 0.0001);
        float across = (v_local_px.x + v_half_size.x - border) / inner_width;
        float t = clamp((across - v_border.z) / (v_border.w - v_border.z), 0.0, 1.0);
        vec3 strip = mix(unpackRgb24(v_border.x), unpackRgb24(v_border.y), t);
        interior = mix(interior, strip, sliderCoverage(strip_top - v_local_px.y));
    }

    // The full outline above the strip makes its bottom corners follow the rail's inner edge.
    float interior_fraction = sliderCoverage(box_distance + border) / coverage;
    vec3 color = mix(edge, interior, interior_fraction);
    if (divider_visible) {
        float line = filled - sliderCoverage(v_local_px.x - (divider_x - v_fill.z));
        float ink = light ? 0.0 : 1.0;
        color = mix(color, vec3(ink), 0.5 * line);
    }
    return vec4(mix(unpackRgb24(v_fill.x), color, abs(v_params.z)), v_fill.w * coverage);
}

vec4 paintColorSwatch() {
    // fill = ColorJson RGBA, border = Chakra border RGBA
    // params = pixels per DIP, projected border width, card opacity, mode
    float radius = 8.0 * v_params.x;
    float border = v_params.y;
    float box_distance = roundedBoxSDF(v_local_px, v_half_size, radius);
    float outer = 1.0 - smoothstep(-0.5, 0.5, box_distance);
    if (outer <= 0.001) discard;
    float inner = 1.0 - smoothstep(-0.5, 0.5, box_distance + border);

    vec3 content = v_fill.rgb;
    if (v_fill.a < 1.0) {
        // CSS repeating-conic-gradient starts with a light square at the content-box origin.
        vec2 content_px = max(v_local_px + v_half_size - vec2(border), vec2(0.0));
        vec2 cell = floor(content_px / (10.0 * v_params.x));
        float gray = mix(1.0, 0.8, mod(cell.x + cell.y, 2.0));
        content = mix(vec3(gray), content, v_fill.a);
    }

    // The content and outline occupy complementary coverage. Combine them before
    // converting back to straight alpha for the renderer's blend state.
    float stroke = (outer - inner) * v_border.a;
    float opacity = inner + stroke;
    return vec4(mix(v_border.rgb, content, inner / opacity), opacity * v_params.z);
}

vec4 paintPreviewIconButton() {
    // fill = plate RGB24, ink RGB24, plate alpha, ink alpha
    // border = icon UV bounds; params = radius, group opacity, edge softness, mode
    float coverage = rectCoverage(roundedBoxSDF(v_local_px, v_half_size, v_params.x), 0.5 * v_params.z);
    if (coverage <= 0.001) discard;

    // The 12px icon occupies the central half of the 24px button at any display scale.
    vec2 icon = v_local_px / v_half_size + 0.5;
    float ink = 0.0;
    if (all(greaterThanEqual(icon, vec2(0.0))) && all(lessThanEqual(icon, vec2(1.0)))) {
        vec2 uv = mix(v_border.xy, v_border.zw, icon);
        ink = v_fill.w * textureLod(u_base_atlas, uv, 0.0).r;
    }
    float plate = v_fill.z * (1.0 - ink);
    float opacity = ink + plate;
    if (opacity <= 0.0) discard;
    // Composite the glyph onto the plate, then blend the whole control over the photograph once.
    vec3 color = mix(unpackRgb24(v_fill.x), unpackRgb24(v_fill.y), ink / opacity);
    return vec4(color, opacity * coverage * v_params.y);
}

vec4 paintProgressBar() {
    // fill = track RGBA, border = fill RGB (a unused), params = bottom radius, fraction [0..1], softness, mode
    float max_r = min(v_half_size.x, v_half_size.y);
    float r = v_local_px.y > 0.0 ? clamp(v_params.x, 0.0, max_r) : 0.0;
    float aa = max(v_params.z, 0.75);
    float d = roundedBoxSDF(v_local_px, v_half_size, r);
    float outer = rectCoverage(d, 0.5 * aa);
    if (outer <= 0.001) discard;
    float fraction = clamp(v_params.y, 0.0, 1.0);
    float fill_x = mix(-v_half_size.x, v_half_size.x, fraction);
    float filled = fraction <= 0.0 ? 0.0
        : (fraction >= 1.0 ? 1.0 : rectCoverage(v_local_px.x - fill_x, 0.5 * aa));
    vec3 rgb = mix(v_fill.rgb, v_border.rgb, filled);
    return vec4(rgb, v_fill.a * outer);
}

vec4 paintSpinner() {
    // The top and right CSS borders form a half-ring, rotated by the normal in v_border.xy.
    float distance_px = length(v_local_px) - v_params.x;
    float aa = 0.5 * v_params.z;
    float stroke = rectCoverage(distance_px, aa) - rectCoverage(distance_px + v_params.y, aa);
    float arc = rectCoverage(-dot(v_local_px, v_border.xy), aa);
    float coverage = stroke * arc;
    if (coverage <= 0.001) discard;
    return vec4(v_fill.rgb, v_fill.a * coverage);
}

vec4 paintAttachedChoice() {
    int flags = int(v_params.w - kAttachedChoice);
    // Corner bits run clockwise from top left, followed by side bits from left to bottom.
    int corner = v_local_px.y < 0.0 ? (v_local_px.x < 0.0 ? 1 : 2) : (v_local_px.x < 0.0 ? 8 : 4);
    float radius = (flags & corner) != 0 ? min(v_params.x, min(v_half_size.x, v_half_size.y)) : 0.0;
    float aa = 0.5 * max(v_params.z, 0.75);
    float d = roundedBoxSDF(v_local_px, v_half_size, radius);
    float outer = rectCoverage(d, aa);
    if (outer <= 0.001) discard;

    int sides = flags >> 4;
    float stroke = v_params.y;
    vec2 near_inset = vec2((sides & 1) != 0 ? stroke : -2.0 * aa,
                          (sides & 2) != 0 ? stroke : -2.0 * aa);
    vec2 far_inset = vec2((sides & 4) != 0 ? stroke : -2.0 * aa,
                         (sides & 8) != 0 ? stroke : -2.0 * aa);
    vec2 inner_center = 0.5 * (near_inset - far_inset);
    vec2 inner_half = max(vec2(0.0), v_half_size - 0.5 * (near_inset + far_inset));
    float inside = roundedBoxSDF(v_local_px - inner_center, inner_half, max(0.0, radius - stroke));
    vec4 color = rectBorderColor(inside, aa);
    return vec4(color.rgb, color.a * outer);
}

void drawSdrLayer() {
    if (v_params.w >= kAttachedChoice && v_params.w < kAttachedChoice + 256.0) {
        out_color = paintAttachedChoice();
        return;
    }
    if (v_params.w == kSliderRail || v_params.w == kSliderGradientRail) {
        out_color = paintSliderRail();
        return;
    }
    if (v_params.w == kColorSwatch) {
        out_color = paintColorSwatch();
        return;
    }
    if (v_params.w == kPreviewIconButton) {
        out_color = paintPreviewIconButton();
        return;
    }
    if (v_params.w == kProgressBar) {
        out_color = paintProgressBar();
        return;
    }
    if (v_params.w == kSpinner) {
        out_color = paintSpinner();
        return;
    }
    bool left_addon = v_params.w == kLeftInputAddon;
    bool one_sided_input = left_addon || v_params.w == kRightRoundedInput;
    float fill_mode = one_sided_input ? 0.0 : v_params.w;
    bool dotted = fill_mode > 3.5;
    bool socket = !dotted && fill_mode > 2.5;
    bool checkerboard = fill_mode > 1.5 && fill_mode <= 2.5;
    bool header_gradient = fill_mode > 0.5 && fill_mode <= 1.5;
    float max_radius = min(one_sided_input ? 2.0 * v_half_size.x : v_half_size.x, v_half_size.y);
    float r = clamp(v_params.x, 0.0, max_radius);
    if (header_gradient && v_local_px.y > 0.0) {
        r = 0.0;
    }
    float border_w = max(v_params.y, 0.0);
    float aa = max(v_params.z, 0.75);

    float d;
    float border_d;
    if (one_sided_input) {
        // Move the round box's inner corners past the join, then clip to the square field bounds.
        float shift = 0.5 * (r + border_w);
        vec2 offset = vec2(left_addon ? -shift : shift, 0.0);
        float rounded = roundedBoxSDF(v_local_px + offset, v_half_size + vec2(shift, 0.0), r);
        d = max(rounded, roundedBoxSDF(v_local_px, v_half_size, 0.0));
        // The addon's transparent end stroke still paints its background under the input outline.
        border_d = left_addon ? rounded : d;
    } else {
        d = roundedBoxSDF(v_local_px, v_half_size, r);
        border_d = d;
    }
    float outer_cov = rectCoverage(d, 0.5 * aa);
    if (outer_cov <= 0.001) {
        discard;
    }

    vec4 col = v_fill;
    if (socket) {
        col.rgb = socketAccent();
        if (v_border.w > 0.0) {
            vec2 inset_box = v_half_size - vec2(v_border.w);
            float inner = roundedBoxSDF(v_local_px, inset_box, v_params.y);
            col.rgb = mix(col.rgb, v_fill.rgb, 1.0 - smoothstep(-aa * 0.5, aa * 0.5, inner));
        }
        if (v_border.z > 0.0) {
            float gray = dot(col.rgb, vec3(0.2126, 0.7152, 0.0722));
            col.rgb = mix(col.rgb, vec3(gray), v_border.z);
        }
    } else if (checkerboard) {
        vec2 tile = floor((v_local_px + v_half_size) / max(v_params.y, 1.0));
        col = mix(v_fill, v_border, mod(tile.x + tile.y, 2.0));
    } else if (header_gradient) {
        float t = clamp(0.5 + v_local_px.x / (2.0 * v_half_size.x), 0.0, 1.0);
        col = mix(v_fill, v_border, t);
    } else if (dotted) {
        // The border and background use the same blue, with the dots over the fill.
        col.a += (1.0 - col.a) * v_border.a * selectionStroke(border_w, aa, d, outer_cov);
    } else if (border_w > 0.001 && v_border.a > 0.001) {
        col = rectBorderColor(border_d + border_w, 0.5 * aa);
    }

    out_color = vec4(col.rgb, col.a * outer_cov);
}
#endif

#include "present_sdr.inc"
