#pragma once

#include "core/viewport.hpp"
#include "preview/preview_viewport.hpp"

#include <array>

namespace cn::app {

// Stock BreakPoint.tsx & graphUtils.ts dimensions (CSS/DIP world units).
inline constexpr double kBreakpointRadiusDip = 6.0;       // 12px dot diameter
inline constexpr double kBreakpointHoverRadiusDip = 8.0;  // 16px hover dot diameter
inline constexpr double kBreakpointHitRadiusDip = 13.0;   // 26px invisible hover/hit diameter
inline constexpr double kEdgeUnlinkButtonRadiusDip = 16.0; // 32px unlink button diameter (CustomEdge.tsx buttonSize=32)
inline constexpr int kEdgeBezierSegments = 24;

// Unified world-space curve representation for all 4 stock edge topologies:
//   - Normal -> Normal: ReactFlow default cubic Bezier (curvature 0.25)
//   - Normal -> BreakPoint: Custom Bezier (source 0.25, target 0, circumference target)
//   - BreakPoint -> Normal: Custom Bezier (source 0, target 0.25, circumference source)
//   - BreakPoint -> BreakPoint: Straight line between circle circumferences
struct EdgeCurveGeometry {
    double sx = 0.0;
    double sy = 0.0;
    double c1x = 0.0;
    double c1y = 0.0;
    double c2x = 0.0;
    double c2y = 0.0;
    double tx = 0.0;
    double ty = 0.0;
    double center_x = 0.0;
    double center_y = 0.0;
    double min_x = 0.0;
    double max_x = 0.0;
    double min_y = 0.0;
    double max_y = 0.0;
    bool is_straight = false;
};

double standard_bezier_control_offset(double horizontal_span) noexcept;

EdgeCurveGeometry compute_edge_curve(
    double src_x,
    double src_y,
    bool src_is_breakpoint,
    double dst_x,
    double dst_y,
    bool dst_is_breakpoint
) noexcept;

void sample_cubic_bezier(
    float sx, float sy,
    float c1x, float c1y,
    float c2x, float c2y,
    float tx, float ty,
    std::array<float, kEdgeBezierSegments + 1>& pts_x,
    std::array<float, kEdgeBezierSegments + 1>& pts_y
) noexcept;

double point_to_segment_distance_sq_d(
    double px, double py,
    double ax, double ay,
    double bx, double by
) noexcept;

// Pointer distance to a screen-space stroke with flat ends plus the given rounded caps.
float point_to_edge_stroke_distance_sq_screen(
    float px, float py,
    float sx, float sy,
    float c1x, float c1y,
    float c2x, float c2y,
    float tx, float ty,
    bool is_straight,
    float source_cap_radius_px,
    float target_cap_radius_px
) noexcept;

// Computes minimum squared distance from (px, py) to a world-space edge curve.
double point_to_edge_curve_distance_sq_world(
    double px, double py,
    const EdgeCurveGeometry& curve
) noexcept;

// Exact AABB vs edge-curve intersection test used by Alt+Drag node-on-edge insertion.
bool edge_curve_intersects_aabb(
    const EdgeCurveGeometry& curve,
    double min_x,
    double min_y,
    double max_x,
    double max_y
) noexcept;

// Projects the stock 32x32 DIP circular edge-unlink button centered at (center_x, center_y).
preview::PaneRect project_edge_unlink_button(
    double center_x,
    double center_y,
    const Viewport& viewport
) noexcept;

} // namespace cn::app
