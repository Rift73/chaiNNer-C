#include "render/edge_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cn::app {
namespace {

constexpr double kDefaultCurvature = 0.25;

double custom_bezier_control_offset(double distance, double curvature) noexcept {
    // Stock src/renderer/helpers/graphUtils.ts calculateCustomControlOffset
    return curvature * 25.0 * std::sqrt(std::abs(distance));
}

void compute_curve_aabb(EdgeCurveGeometry& curve) noexcept {
    if (curve.is_straight) {
        curve.min_x = std::min(curve.sx, curve.tx);
        curve.max_x = std::max(curve.sx, curve.tx);
        curve.min_y = std::min(curve.sy, curve.ty);
        curve.max_y = std::max(curve.sy, curve.ty);
        return;
    }

    auto axis_bounds = [](double p0, double p1, double p2, double p3, double& out_min, double& out_max) noexcept {
        out_min = std::min(p0, p3);
        out_max = std::max(p0, p3);
        const double a = -3.0 * p0 + 9.0 * p1 - 9.0 * p2 + 3.0 * p3;
        const double b = 6.0 * p0 - 12.0 * p1 + 6.0 * p2;
        const double c = 3.0 * (p1 - p0);
        auto eval_and_expand = [&](double t) noexcept {
            if (t <= 0.0 || t >= 1.0) return;
            const double u = 1.0 - t;
            const double val = u * u * u * p0
                + 3.0 * u * u * t * p1
                + 3.0 * u * t * t * p2
                + t * t * t * p3;
            out_min = std::min(out_min, val);
            out_max = std::max(out_max, val);
        };
        if (std::abs(a) <= 1e-12) {
            if (std::abs(b) > 1e-12) {
                eval_and_expand(-c / b);
            }
            return;
        }
        const double disc = b * b - 4.0 * a * c;
        if (disc < 0.0) return;
        const double root = std::sqrt(disc);
        eval_and_expand((-b + root) / (2.0 * a));
        eval_and_expand((-b - root) / (2.0 * a));
    };

    axis_bounds(curve.sx, curve.c1x, curve.c2x, curve.tx, curve.min_x, curve.max_x);
    axis_bounds(curve.sy, curve.c1y, curve.c2y, curve.ty, curve.min_y, curve.max_y);
}

bool segment_intersects_aabb(
    double x0, double y0,
    double x1, double y1,
    double min_x, double min_y,
    double max_x, double max_y
) noexcept {
    // Liang-Barsky parametric clipping against [min_x, max_x] x [min_y, max_y].
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    double t0 = 0.0;
    double t1 = 1.0;

    auto clip = [&](double p, double q) noexcept -> bool {
        if (std::abs(p) <= 1e-12) {
            return q >= 0.0;
        }
        const double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };

    return clip(-dx, x0 - min_x)
        && clip(dx, max_x - x0)
        && clip(-dy, y0 - min_y)
        && clip(dy, max_y - y0)
        && t0 <= t1;
}

} // namespace

double standard_bezier_control_offset(double horizontal_span) noexcept {
    // ReactFlow getBezierPath default curvature = 0.25.
    return horizontal_span >= 0.0 ? horizontal_span * 0.5 : 6.25 * std::sqrt(-horizontal_span);
}

EdgeCurveGeometry compute_edge_curve(
    double src_x,
    double src_y,
    bool src_is_breakpoint,
    double dst_x,
    double dst_y,
    bool dst_is_breakpoint
) noexcept {
    EdgeCurveGeometry curve{};

    if (!src_is_breakpoint && !dst_is_breakpoint) {
        const double offset = standard_bezier_control_offset(dst_x - src_x);
        curve.sx = src_x;
        curve.sy = src_y;
        curve.tx = dst_x;
        curve.ty = dst_y;
        curve.c1x = src_x + offset;
        curve.c1y = src_y;
        curve.c2x = dst_x - offset;
        curve.c2y = dst_y;
        curve.is_straight = false;
    } else if (src_is_breakpoint && dst_is_breakpoint) {
        // Stock getCircularEdgeParams + getStraightPath (graphUtils.ts:370-388).
        const double dx = dst_x - src_x;
        const double dy = dst_y - src_y;
        const double dist = std::hypot(dx, dy);
        if (dist > kBreakpointRadiusDip * 2.0 + 1e-4) {
            const double ux = dx / dist;
            const double uy = dy / dist;
            curve.sx = src_x + kBreakpointRadiusDip * ux;
            curve.sy = src_y + kBreakpointRadiusDip * uy;
            curve.tx = dst_x - kBreakpointRadiusDip * ux;
            curve.ty = dst_y - kBreakpointRadiusDip * uy;
        } else {
            curve.sx = src_x;
            curve.sy = src_y;
            curve.tx = dst_x;
            curve.ty = dst_y;
        }
        curve.c1x = curve.sx + (curve.tx - curve.sx) / 3.0;
        curve.c1y = curve.sy + (curve.ty - curve.sy) / 3.0;
        curve.c2x = curve.sx + (curve.tx - curve.sx) * (2.0 / 3.0);
        curve.c2y = curve.sy + (curve.ty - curve.sy) * (2.0 / 3.0);
        curve.is_straight = true;
    } else {
        // Stock getCustomBezierPathValues (CustomEdge.tsx:114-149, graphUtils.ts:284-325).
        const double dx = dst_x - src_x;
        const double dy = dst_y - src_y;
        const double dist = std::hypot(dx, dy);
        const double ux = dist > 1e-6 ? (dx / dist) : 1.0;
        const double uy = dist > 1e-6 ? (dy / dist) : 0.0;

        curve.sx = src_is_breakpoint ? (src_x + kBreakpointRadiusDip * ux) : src_x;
        curve.sy = src_is_breakpoint ? (src_y + kBreakpointRadiusDip * uy) : src_y;
        curve.tx = dst_is_breakpoint ? (dst_x - kBreakpointRadiusDip * ux) : dst_x;
        curve.ty = dst_is_breakpoint ? (dst_y - kBreakpointRadiusDip * uy) : dst_y;

        const double src_curv = src_is_breakpoint ? 0.0 : kDefaultCurvature;
        const double dst_curv = dst_is_breakpoint ? 0.0 : kDefaultCurvature;
        const double src_offset = custom_bezier_control_offset(curve.tx - curve.sx, src_curv);
        const double dst_offset = custom_bezier_control_offset(curve.tx - curve.sx, dst_curv);

        curve.c1x = curve.sx + src_offset;
        curve.c1y = curve.sy;
        curve.c2x = curve.tx - dst_offset;
        curve.c2y = curve.ty;
        curve.is_straight = false;
    }

    // Cubic Bezier t = 0.5 center (matches stock getBezierEdgeCenter & straight midpoint).
    curve.center_x = 0.125 * curve.sx + 0.375 * curve.c1x + 0.375 * curve.c2x + 0.125 * curve.tx;
    curve.center_y = 0.125 * curve.sy + 0.375 * curve.c1y + 0.375 * curve.c2y + 0.125 * curve.ty;
    compute_curve_aabb(curve);
    return curve;
}

void sample_cubic_bezier(
    float sx, float sy,
    float c1x, float c1y,
    float c2x, float c2y,
    float tx, float ty,
    std::array<float, kEdgeBezierSegments + 1>& pts_x,
    std::array<float, kEdgeBezierSegments + 1>& pts_y
) noexcept {
    for (int i = 0; i <= kEdgeBezierSegments; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kEdgeBezierSegments);
        const float u = 1.0f - t;
        const float b0 = u * u * u;
        const float b1 = 3.0f * u * u * t;
        const float b2 = 3.0f * u * t * t;
        const float b3 = t * t * t;
        pts_x[static_cast<size_t>(i)] = b0 * sx + b1 * c1x + b2 * c2x + b3 * tx;
        pts_y[static_cast<size_t>(i)] = b0 * sy + b1 * c1y + b2 * c2y + b3 * ty;
    }
}

double point_to_segment_distance_sq_d(
    double px, double py,
    double ax, double ay,
    double bx, double by
) noexcept {
    const double abx = bx - ax;
    const double aby = by - ay;
    const double len_sq = abx * abx + aby * aby;
    double t = 0.0;
    if (len_sq > 1e-12) {
        t = std::clamp(((px - ax) * abx + (py - ay) * aby) / len_sq, 0.0, 1.0);
    }
    const double cx = ax + abx * t;
    const double cy = ay + aby * t;
    const double dx = px - cx;
    const double dy = py - cy;
    return dx * dx + dy * dy;
}

float point_to_edge_stroke_distance_sq_screen(
    float px, float py,
    float sx, float sy,
    float c1x, float c1y,
    float c2x, float c2y,
    float tx, float ty,
    bool is_straight,
    float source_cap_radius_px,
    float target_cap_radius_px
) noexcept {
    constexpr float no_hit = std::numeric_limits<float>::infinity();
    const auto cap_distance = [&](float x, float y, float radius) {
        const float dx = px - x;
        const float dy = py - y;
        const float distance_sq = dx * dx + dy * dy;
        return distance_sq <= radius * radius ? distance_sq : no_hit;
    };
    float best_sq = std::min(cap_distance(sx, sy, source_cap_radius_px), cap_distance(tx, ty, target_cap_radius_px));
    bool past_previous_end = false;
    const auto consider_segment = [&](float ax, float ay, float bx, float by) {
        const float vx = bx - ax;
        const float vy = by - ay;
        const float len_sq = vx * vx + vy * vy;
        if (len_sq <= 1e-6f) return;

        const float dx = px - ax;
        const float dy = py - ay;
        const float along = dx * vx + dy * vy;
        if (along >= 0.0f && along <= len_sq) {
            const float across = dx * vy - dy * vx;
            best_sq = std::min(best_sq, across * across / len_sq);
        } else if (past_previous_end && along < 0.0f) {
            // A corner can cover the gap between two flat strips. Only the outer
            // side of an interior join contributes, so it cannot extend an end cap.
            best_sq = std::min(best_sq, dx * dx + dy * dy);
        }
        past_previous_end = along > len_sq;
    };
    if (is_straight) {
        consider_segment(sx, sy, tx, ty);
        return best_sq;
    }

    std::array<float, kEdgeBezierSegments + 1> pts_x{};
    std::array<float, kEdgeBezierSegments + 1> pts_y{};
    sample_cubic_bezier(sx, sy, c1x, c1y, c2x, c2y, tx, ty, pts_x, pts_y);
    for (size_t k = 0; k < static_cast<size_t>(kEdgeBezierSegments); ++k) {
        consider_segment(pts_x[k], pts_y[k], pts_x[k + 1u], pts_y[k + 1u]);
    }
    return best_sq;
}

double point_to_edge_curve_distance_sq_world(
    double px, double py,
    const EdgeCurveGeometry& curve
) noexcept {
    if (curve.is_straight) {
        return point_to_segment_distance_sq_d(px, py, curve.sx, curve.sy, curve.tx, curve.ty);
    }
    double prev_x = curve.sx;
    double prev_y = curve.sy;
    double best_sq = std::numeric_limits<double>::max();
    for (int i = 1; i <= kEdgeBezierSegments; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kEdgeBezierSegments);
        const double u = 1.0 - t;
        const double b0 = u * u * u;
        const double b1 = 3.0 * u * u * t;
        const double b2 = 3.0 * u * t * t;
        const double b3 = t * t * t;
        const double cur_x = b0 * curve.sx + b1 * curve.c1x + b2 * curve.c2x + b3 * curve.tx;
        const double cur_y = b0 * curve.sy + b1 * curve.c1y + b2 * curve.c2y + b3 * curve.ty;
        const double d2 = point_to_segment_distance_sq_d(px, py, prev_x, prev_y, cur_x, cur_y);
        if (d2 < best_sq) best_sq = d2;
        prev_x = cur_x;
        prev_y = cur_y;
    }
    return best_sq;
}

bool edge_curve_intersects_aabb(
    const EdgeCurveGeometry& curve,
    double min_x,
    double min_y,
    double max_x,
    double max_y
) noexcept {
    if (curve.max_x < min_x || curve.min_x > max_x || curve.max_y < min_y || curve.min_y > max_y) {
        return false;
    }
    if (curve.is_straight) {
        return segment_intersects_aabb(curve.sx, curve.sy, curve.tx, curve.ty, min_x, min_y, max_x, max_y);
    }
    double prev_x = curve.sx;
    double prev_y = curve.sy;
    for (int i = 1; i <= kEdgeBezierSegments; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(kEdgeBezierSegments);
        const double u = 1.0 - t;
        const double b0 = u * u * u;
        const double b1 = 3.0 * u * u * t;
        const double b2 = 3.0 * u * t * t;
        const double b3 = t * t * t;
        const double cur_x = b0 * curve.sx + b1 * curve.c1x + b2 * curve.c2x + b3 * curve.tx;
        const double cur_y = b0 * curve.sy + b1 * curve.c1y + b2 * curve.c2y + b3 * curve.ty;
        if (segment_intersects_aabb(prev_x, prev_y, cur_x, cur_y, min_x, min_y, max_x, max_y)) {
            return true;
        }
        prev_x = cur_x;
        prev_y = cur_y;
    }
    return false;
}

preview::PaneRect project_edge_unlink_button(
    double center_x,
    double center_y,
    const Viewport& viewport
) noexcept {
    const float z = static_cast<float>(viewport.zoom);
    const float cx = static_cast<float>(viewport.world_to_screen_x(center_x));
    const float cy = static_cast<float>(viewport.world_to_screen_y(center_y));
    const float r = static_cast<float>(kEdgeUnlinkButtonRadiusDip) * z;
    return {cx - r, cy - r, cx + r, cy + r};
}

} // namespace cn::app
