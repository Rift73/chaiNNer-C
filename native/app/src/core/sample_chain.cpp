#include "core/sample_chain.hpp"

#include "core/save_file.hpp"

namespace cn::app {
namespace {

NodeRecord make_sample_node(
    std::string id,
    std::string schema_id,
    std::string node_type,
    double x,
    double y,
    double w,
    double h,
    JsonValue input_data
) {
    JsonValue data = JsonValue::make_object();
    data.set("schemaId", schema_id);
    data.set("inputData", input_data);
    data.set("id", id);

    JsonValue pos = JsonValue::make_object();
    pos.set("x", x);
    pos.set("y", y);

    JsonValue raw = JsonValue::make_object();
    raw.set("data", data);
    raw.set("id", id);
    raw.set("position", pos);
    raw.set("type", node_type);
    raw.set("selected", false);
    raw.set("height", h);
    raw.set("width", w);

    NodeRecord n;
    n.id = std::move(id);
    n.schema_id = std::move(schema_id);
    n.node_type = std::move(node_type);
    n.x = x;
    n.y = y;
    n.width = w;
    n.height = h;
    n.has_width = true;
    n.has_height = true;
    n.input_data = std::move(input_data);
    n.raw_json = std::move(raw);
    return n;
}

EdgeRecord make_sample_edge(
    std::string id,
    std::string src,
    int src_port,
    std::string dst,
    int dst_port
) {
    const std::string sh = src + "-" + std::to_string(src_port);
    const std::string th = dst + "-" + std::to_string(dst_port);

    JsonValue raw = JsonValue::make_object();
    raw.set("id", id);
    raw.set("sourceHandle", sh);
    raw.set("targetHandle", th);
    raw.set("source", src);
    raw.set("target", dst);
    raw.set("type", "main");
    raw.set("animated", false);
    raw.set("data", JsonValue::make_object());

    EdgeRecord e;
    e.id = std::move(id);
    e.source = std::move(src);
    e.target = std::move(dst);
    e.source_handle = sh;
    e.target_handle = th;
    e.source_output_id = src_port;
    e.target_input_id = dst_port;
    e.raw_json = std::move(raw);
    return e;
}

} // namespace

ChnDocument build_synthetic_cpu_example() {
    static constexpr const char* kRangeId = "11111111-1111-4111-8111-111111111101";
    static constexpr const char* kMathId  = "11111111-1111-4111-8111-111111111102";
    static constexpr const char* kGradId  = "11111111-1111-4111-8111-111111111103";
    static constexpr const char* kBlurId  = "11111111-1111-4111-8111-111111111104";
    static constexpr const char* kViewId  = "11111111-1111-4111-8111-111111111105";

    ChnDocument doc;
    doc.envelope.has_envelope = true;
    doc.envelope.version = kDefaultSaveVersion;
    doc.envelope.migration = kCurrentMigration;
    doc.envelope.display_name = "Synthetic CPU Example (unsaved)";
    doc.envelope.is_synthetic_example = true;

    // 1. Range (generator: 0..12 exclusive -> 12 iterations for live SSE progress)
    JsonValue range_in = JsonValue::make_object();
    range_in.set("0", 0);
    range_in.set("1", 1);
    range_in.set("2", 12);
    range_in.set("3", 0);
    doc.nodes.push_back(make_sample_node(
        kRangeId, "chainner:utility:range", "generator",
        60.0, 140.0, 240.0, 220.0, std::move(range_in)
    ));

    // 2. Math (A * 30 -> diagonal gradient angle 0..330 degrees)
    JsonValue math_in = JsonValue::make_object();
    math_in.set("0", 0);
    math_in.set("1", "mul");
    math_in.set("2", 30);
    doc.nodes.push_back(make_sample_node(
        kMathId, "chainner:utility:math", "regularNode",
        380.0, 160.0, 240.0, 200.0, std::move(math_in)
    ));

    // 3. Create Gradient (512x512 diagonal RGB gradient, real CPU work)
    JsonValue grad_in = JsonValue::make_object();
    grad_in.set("0", 512);
    grad_in.set("1", 512);
    grad_in.set("2", 0);
    grad_in.set("3", "Diagonal");
    grad_in.set("4", 45);
    grad_in.set("5", 160);
    grad_in.set("6", 0);
    grad_in.set("7", 100);
    grad_in.set("8", 0);
    grad_in.set("9", "{\"kind\":\"rgb\",\"values\":[0.12,0.28,0.68]}");
    grad_in.set("10", "{\"kind\":\"rgb\",\"values\":[0.92,0.52,0.18]}");
    doc.nodes.push_back(make_sample_node(
        kGradId, "chainner:image:create_gradient", "regularNode",
        700.0, 80.0, 260.0, 320.0, std::move(grad_in)
    ));

    // 4. Gaussian Blur (Radius 12x12, real multi-threaded native CPU blur)
    JsonValue blur_in = JsonValue::make_object();
    blur_in.set("1", 12);
    blur_in.set("2", 12);
    doc.nodes.push_back(make_sample_node(
        kBlurId, "chainner:image:gaussian_blur", "regularNode",
        1040.0, 140.0, 240.0, 200.0, std::move(blur_in)
    ));

    // 5. View Image (hasSideEffects = true, triggers full execution without disk writes)
    doc.nodes.push_back(make_sample_node(
        kViewId, "chainner:image:view", "regularNode",
        1360.0, 120.0, 240.0, 240.0, JsonValue::make_object()
    ));

    doc.edges.push_back(make_sample_edge("22222222-2222-4222-8222-222222222201", kRangeId, 0, kMathId, 0));
    doc.edges.push_back(make_sample_edge("22222222-2222-4222-8222-222222222202", kMathId, 0, kGradId, 4));
    doc.edges.push_back(make_sample_edge("22222222-2222-4222-8222-222222222203", kGradId, 0, kBlurId, 0));
    doc.edges.push_back(make_sample_edge("22222222-2222-4222-8222-222222222204", kBlurId, 0, kViewId, 0));

    doc.initial_viewport = Viewport{30.0, 80.0, 0.75};
    return doc;
}

} // namespace cn::app
