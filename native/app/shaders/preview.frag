#version 450

layout(set = 0, binding = 0) uniform sampler2D u_tex_linear;
layout(set = 0, binding = 1) uniform sampler2D u_tex_nearest;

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

layout(location = 0) in vec2 v_screen_px;
layout(location = 0) out vec4 out_color;

const uint kFlagNearestFilter = 1u;
const uint kFlagCheckerBackdrop = 2u;
const uint kFlagDrawEmptyBg = 4u;
const uint kFlagHasTexture = 8u;
const uint kFlagTransparentBackdrop = 16u;
const uint kFlagImageCenteredChecker = 32u;

float roundedBoxSDF(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    vec2 img_size = pc.image_rect.zw - pc.image_rect.xy;
    bool inside_image = (img_size.x > 0.0 && img_size.y > 0.0)
        && (v_screen_px.x >= pc.image_rect.x && v_screen_px.x <= pc.image_rect.z)
        && (v_screen_px.y >= pc.image_rect.y && v_screen_px.y <= pc.image_rect.w);

    vec4 color = vec4(0.0);
    if (inside_image && ((pc.flags & kFlagHasTexture) != 0u)) {
        vec2 uv = clamp((v_screen_px - pc.image_rect.xy) / img_size, vec2(0.0), vec2(1.0));
        vec4 texel = ((pc.flags & kFlagNearestFilter) != 0u)
            ? textureLod(u_tex_nearest, uv, 0.0)
            : textureLod(u_tex_linear, uv, 0.0);

        if (pc.style_params.w > 0.0) {
            vec3 c = max(texel.rgb, vec3(0.0));
            texel.rgb = pc.style_params.w * mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)),
                                                greaterThan(c, vec3(0.04045)));
        }
        vec3 backdrop_rgb = pc.bg_color.rgb;
        if ((pc.flags & kFlagCheckerBackdrop) != 0u) {
            bool centered = (pc.flags & kFlagImageCenteredChecker) != 0u;
            vec2 origin = centered ? (pc.image_rect.xy + pc.image_rect.zw) * 0.5 : pc.pane_rect.xy;
            vec2 cell = floor((v_screen_px - origin) / pc.checker_size_px);
            // The stock repeating conic gradient starts with the dark square clockwise from the top.
            float parity = mod(cell.x + cell.y + (centered ? 1.0 : 0.0), 2.0);
            backdrop_rgb = (parity < 0.5) ? pc.checker_a.rgb : pc.checker_b.rgb;
        }

        float alpha = clamp(texel.a, 0.0, 1.0);
        if ((pc.flags & kFlagTransparentBackdrop) != 0u) {
            color = vec4(texel.rgb, alpha);
        } else {
            color = vec4(mix(backdrop_rgb, texel.rgb, alpha), 1.0);
        }
    } else {
        if (((pc.flags & kFlagDrawEmptyBg) == 0u) || pc.bg_color.a <= 0.001) {
            discard;
        }
        color = pc.bg_color;
    }

    float radius = max(pc.style_params.x, 0.0);
    float opacity = clamp(pc.style_params.y, 0.0, 1.0);
    float border_w = max(pc.style_params.z, 0.0);

    float outer_cov = 1.0;
    if (radius > 0.001 || border_w > 0.001) {
        vec2 pane_half = max(0.5 * (pc.pane_rect.zw - pc.pane_rect.xy), vec2(0.5));
        vec2 pane_center = 0.5 * (pc.pane_rect.xy + pc.pane_rect.zw);
        vec2 local_px = v_screen_px - pane_center;
        float clamped_r = min(radius, min(pane_half.x, pane_half.y));
        float d = roundedBoxSDF(local_px, pane_half, clamped_r);
        outer_cov = 1.0 - smoothstep(-0.5, 0.5, d);
        if (outer_cov <= 0.001) {
            discard;
        }
        if (border_w > 0.001 && pc.border_color.a > 0.001) {
            float inner_cov = 1.0 - smoothstep(-0.5, 0.5, d + border_w);
            float border_mix = clamp(1.0 - inner_cov, 0.0, 1.0) * pc.border_color.a;
            color.rgb = mix(color.rgb, pc.border_color.rgb, border_mix);
            color.a = max(color.a, border_mix);
        }
    }

    float final_alpha = color.a * outer_cov * opacity;
    if (final_alpha <= 0.001) {
        discard;
    }
    out_color = vec4(color.rgb, final_alpha);
}
