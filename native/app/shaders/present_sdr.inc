// On a Windows scRGB surface convert this ordinary sRGB UI layer to linear display light.
layout(constant_id = 2) const float kDisplaySdrWhite = 0.0;

void main() {
    drawSdrLayer();
    if (kDisplaySdrWhite > 0.0) {
        vec3 c = max(out_color.rgb, vec3(0.0));
        out_color.rgb = kDisplaySdrWhite * mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)),
                                               greaterThan(c, vec3(0.04045)));
    }
}
