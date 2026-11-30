cmake_minimum_required(VERSION 3.20)
project(chainner_c_experimental VERSION 0.1.0 LANGUAGES C CXX)

if(WIN32)
    foreach(chainner_c_language C CXX)
        if(NOT CMAKE_${chainner_c_language}_COMPILER_ID STREQUAL "Clang"
            OR NOT CMAKE_${chainner_c_language}_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"
            OR NOT CMAKE_${chainner_c_language}_COMPILER_VERSION VERSION_EQUAL 23.1.2)
            message(FATAL_ERROR "chaiNNer-C Experimental builds with clang-cl 23.1.2 only, not "
                "${CMAKE_${chainner_c_language}_COMPILER_ID} ${CMAKE_${chainner_c_language}_COMPILER_VERSION} "
                "(${CMAKE_${chainner_c_language}_COMPILER_FRONTEND_VARIANT}); configure through native/app/BuildApp.ps1 "
                "with native/toolchain.cmake")
        endif()
    endforeach()
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_compile_options(
    /utf-8
    /Brepro
    "$<$<CONFIG:Release>:-flto=thin>"
    "/clang:-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
)
add_link_options(/Brepro)

# Vulkan SDK discovery (defaults to the local pinned SDK 1.4.328.1 or $ENV{VULKAN_SDK})
set(chainner_c_default_vulkan_sdk "$ENV{VULKAN_SDK}")
if(NOT chainner_c_default_vulkan_sdk)
    set(chainner_c_default_vulkan_sdk "C:/VulkanSDK/1.4.328.1")
endif()
set(CHAINNER_C_VULKAN_SDK "${chainner_c_default_vulkan_sdk}" CACHE PATH
    "Vulkan SDK root containing Include/vulkan/vulkan.h and Bin/glslc.exe")

set(chainner_c_vulkan_include "${CHAINNER_C_VULKAN_SDK}/Include")
set(chainner_c_glslc "${CHAINNER_C_VULKAN_SDK}/Bin/glslc.exe")
if(NOT EXISTS "${chainner_c_glslc}")
    find_program(chainner_c_glslc_found glslc)
    if(chainner_c_glslc_found)
        set(chainner_c_glslc "${chainner_c_glslc_found}")
    endif()
endif()

if(NOT EXISTS "${chainner_c_vulkan_include}/vulkan/vulkan.h")
    message(FATAL_ERROR "Vulkan header missing: ${chainner_c_vulkan_include}/vulkan/vulkan.h "
        "(set CHAINNER_C_VULKAN_SDK=<path>)")
endif()
if(NOT EXISTS "${chainner_c_glslc}")
    message(FATAL_ERROR "glslc shader compiler missing: ${chainner_c_glslc} "
        "(set CHAINNER_C_VULKAN_SDK=<path>)")
endif()

# Compile GLSL 450 shaders to SPIR-V and embed into C++ headers (zero loose runtime shader files).
set(chainner_c_shader_out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${chainner_c_shader_out_dir}")

set(chainner_c_shader_specs
    "grid.vert:grid_vert"
    "grid.frag:grid_frag"
    "grid.vert:grid_band_vert"
    "grid.frag:grid_band_frag"
    "grid.frag:grid_band_mask_frag"
    "grid.frag:grid_band_integral_frag"
    "grid.frag:grid_band_dense_frag"
    "ui_rect.vert:ui_rect_vert"
    "ui_rect.frag:ui_rect_frag"
    "ui_rect.vert:ui_plain_rect_vert"
    "ui_rect.frag:ui_plain_rect_frag"
    "ui_edge.vert:ui_edge_vert"
    "ui_edge.frag:ui_edge_frag"
    "ui_text.vert:ui_text_vert"
    "ui_text.frag:ui_text_frag"
    "ui_text_lcd.frag:ui_text_lcd_frag"
    "preview.vert:preview_vert"
    "preview.frag:preview_frag"
)

set(chainner_c_generated_shader_headers "")
foreach(spec IN LISTS chainner_c_shader_specs)
    string(REPLACE ":" ";" parts "${spec}")
    list(GET parts 0 shader_file)
    list(GET parts 1 shader_sym)
    set(src_path "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader_file}")
    set(spv_path "${chainner_c_shader_out_dir}/${shader_sym}.spv")
    set(hdr_path "${chainner_c_shader_out_dir}/${shader_sym}_spv.hpp")
    set(shader_includes "")
    set(shader_defines "")
    if(shader_sym STREQUAL "grid_band_mask_frag")
        list(APPEND shader_defines "-DGRID_BAND_INTERIOR=1" "-DGRID_BAND_MASK=1")
    elseif(shader_sym STREQUAL "grid_band_integral_frag")
        list(APPEND shader_defines "-DGRID_BAND_INTERIOR=1" "-DGRID_BAND_INTEGRAL=1")
    elseif(shader_sym STREQUAL "grid_band_dense_frag")
        list(APPEND shader_defines "-DGRID_BAND_INTERIOR=1" "-DGRID_BAND_DENSE=1")
    elseif(shader_sym STREQUAL "grid_band_vert" OR shader_sym STREQUAL "grid_band_frag")
        list(APPEND shader_defines "-DGRID_BAND_INTERIOR=1")
    elseif(shader_sym STREQUAL "ui_plain_rect_vert" OR shader_sym STREQUAL "ui_plain_rect_frag")
        list(APPEND shader_defines "-DUI_PLAIN_RECT=1")
    endif()
    if(shader_file MATCHES "^(grid|ui_rect|ui_edge|ui_text)[.]frag$")
        list(APPEND shader_includes "${CMAKE_CURRENT_SOURCE_DIR}/shaders/present_sdr.inc")
    endif()
    if(shader_file STREQUAL "ui_rect.frag")
        list(APPEND shader_includes "${CMAKE_CURRENT_SOURCE_DIR}/shaders/socket_colors.inc")
    endif()
    add_custom_command(
        OUTPUT "${spv_path}" "${hdr_path}"
        COMMAND "${chainner_c_glslc}" -O --target-env=vulkan1.1 ${shader_defines} "${src_path}" -o "${spv_path}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT=${spv_path}"
            "-DOUTPUT=${hdr_path}"
            "-DSYMBOL=kSpv_${shader_sym}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake"
        DEPENDS "${src_path}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake" ${shader_includes}
        COMMENT "Compiling and embedding shader ${shader_file}"
        VERBATIM
    )
    list(APPEND chainner_c_generated_shader_headers "${hdr_path}")
endforeach()

add_custom_target(chainner_app_shaders DEPENDS ${chainner_c_generated_shader_headers})

# Stage the exact stock bundled variable fonts and original stock licenses privately under
# <output>/resources/fonts/ (never installed as Windows system fonts).
set(chainner_c_font_src_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../src/public/fonts")
set(chainner_c_font_assets
    "Open Sans/OpenSans-VariableFont_wdth,wght.ttf"
    "Open Sans/OpenSans-Italic-VariableFont_wdth,wght.ttf"
    "Open Sans/OFL.txt"
    "Roboto Mono/RobotoMono-VariableFont_wght.ttf"
    "Roboto Mono/LICENSE.txt"
    "Noto Emoji/NotoEmoji-VariableFont_wght.ttf"
    "Noto Emoji/OFL.txt"
)
set(chainner_c_staged_fonts "")
foreach(font_rel IN LISTS chainner_c_font_assets)
    set(font_src "${chainner_c_font_src_dir}/${font_rel}")
    if(NOT EXISTS "${font_src}")
        message(FATAL_ERROR "Bundled stock font asset missing: ${font_src}")
    endif()
    set(font_dst "${CMAKE_CURRENT_BINARY_DIR}/resources/fonts/${font_rel}")
    get_filename_component(font_dst_dir "${font_dst}" DIRECTORY)
    add_custom_command(
        OUTPUT "${font_dst}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${font_dst_dir}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${font_src}" "${font_dst}"
        DEPENDS "${font_src}"
        COMMENT "Staging stock font asset ${font_rel}"
        VERBATIM
    )
    list(APPEND chainner_c_staged_fonts "${font_dst}")
endforeach()
add_custom_target(chainner_app_fonts DEPENDS ${chainner_c_staged_fonts})

# The build's fingerprint for the update check, refreshed at every build (rewritten only when it changes).
set(chainner_c_build_stamp "${CMAKE_CURRENT_BINARY_DIR}/generated_build/build_stamp.inc")
add_custom_target(chainner_app_build_stamp
    COMMAND "${CMAKE_COMMAND}" "-DOUTPUT=${chainner_c_build_stamp}" "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_stamp.cmake"
    BYPRODUCTS "${chainner_c_build_stamp}"
    COMMENT "Reading the build's git fingerprint"
    VERBATIM
)

# The integrated Python's archive as the tracked lock records it, the one place its SHA-256 is written:
# python_setup.cpp downloads it from python-build-standalone's release of that build tag.
set(chainner_c_python_lock "${CMAKE_CURRENT_SOURCE_DIR}/../python-stack.lock.txt")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${chainner_c_python_lock}")
file(STRINGS "${chainner_c_python_lock}" chainner_c_python_lock_header REGEX "^# ")
foreach(line IN LISTS chainner_c_python_lock_header)
    if(line MATCHES "^# Interpreter: CPython ([0-9]+[.][0-9]+[.][0-9]+) ")
        set(chainner_c_python_version "${CMAKE_MATCH_1}")
    elseif(line MATCHES "^# Build tag: python-build-standalone ([0-9]+)$")
        set(chainner_c_python_build_tag "${CMAKE_MATCH_1}")
    elseif(line MATCHES "^# Archive: ([A-Za-z0-9._+-]+[.]tar[.]gz)$")
        set(chainner_c_python_archive "${CMAKE_MATCH_1}")
    elseif(line MATCHES "^# Archive SHA-256: ([0-9a-f]+)$")
        set(chainner_c_python_sha256 "${CMAKE_MATCH_1}")
    endif()
endforeach()
string(LENGTH "${chainner_c_python_sha256}" chainner_c_python_sha256_length)
if(NOT chainner_c_python_version OR NOT chainner_c_python_build_tag OR NOT chainner_c_python_archive
    OR NOT chainner_c_python_sha256_length EQUAL 64)
    message(FATAL_ERROR "${chainner_c_python_lock} does not record the interpreter's version, build tag, archive "
        "and archive SHA-256 in its header")
endif()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_build/python_archive.inc" CONTENT [[
inline constexpr std::string_view kPythonVersion = "@chainner_c_python_version@";
inline constexpr std::string_view kPythonArchiveUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/@chainner_c_python_build_tag@/@chainner_c_python_archive@";
inline constexpr std::string_view kPythonArchiveSha256 = "@chainner_c_python_sha256@";
]] @ONLY)

# Inflate for the update's zip reader: zlib 1.3.2 as native/cmake/codecs.cmake builds it, inflate only.
set(chainner_c_zlib "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/zlib")
add_library(chainner_app_zlib STATIC "${chainner_c_zlib}/adler32.c" "${chainner_c_zlib}/crc32.c"
    "${chainner_c_zlib}/inffast.c" "${chainner_c_zlib}/inflate.c" "${chainner_c_zlib}/inftrees.c"
    "${chainner_c_zlib}/zutil.c")
target_include_directories(chainner_app_zlib SYSTEM PUBLIC "${chainner_c_zlib}")
target_compile_definitions(chainner_app_zlib PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)
set_target_properties(chainner_app_zlib PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES)
target_compile_options(chainner_app_zlib PRIVATE /W3)

# The backend and editor evaluate regex nodes with the same compiled expression semantics.
set(chainner_regex_dir "${CMAKE_CURRENT_SOURCE_DIR}/../src/regex")
set(chainner_regex_sources
    parse.c ast.c error.c translate.c hir.c interval.c unicode.c utf8.c
    unicode_tables/age.c unicode_tables/case_folding_simple.c unicode_tables/general_category.c
    unicode_tables/grapheme_cluster_break.c unicode_tables/perl_decimal.c unicode_tables/perl_space.c
    unicode_tables/perl_word.c unicode_tables/property_bool.c unicode_tables/property_names.c
    unicode_tables/property_values.c unicode_tables/script.c unicode_tables/script_extension.c
    unicode_tables/sentence_break.c unicode_tables/word_break.c
    compile.c prog.c input.c pikevm.c backtrack.c exec.c iter.c prefilter.c position.c dfa.c hir_literal.c)
list(TRANSFORM chainner_regex_sources PREPEND "${chainner_regex_dir}/")
add_library(chainner_app_regex STATIC ${chainner_regex_sources})
target_compile_definitions(chainner_app_regex PUBLIC CHN_REGEX_EDITOR_ASSERTIONS)
target_include_directories(chainner_app_regex PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
set_target_properties(chainner_app_regex PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_compile_options(chainner_app_regex PRIVATE /W4 /WX)

# Pure CPU core + loopback backend bridge + CPU frame builder (NO Vulkan/GPU dependency).
# Note: do NOT define WIN32_LEAN_AND_MEAN / NOMINMAX on the command line here because shared
# native/include/file_handle.hpp defines them empty; app translation units guard them locally.
add_library(chainner_app_core STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/atomic_file.cpp"
    src/core/hash_base64.cpp
    src/core/json.cpp
    src/core/chain_snapshot.cpp
    src/core/graph_store.cpp
    src/core/clipboard_image.cpp
    src/core/migrations.cpp
    src/core/migrations_early.cpp
    src/core/migrations_legacy.cpp
    src/core/save_file.cpp
    src/core/editor_chain.cpp
    src/core/offline_catalog.cpp
    src/core/file_worker.cpp
    src/core/dependencies.cpp
    src/core/i18n.cpp
    src/core/app_log.cpp
    src/core/power_request.cpp
    src/core/command_line.cpp
    src/core/input_override.cpp
    src/core/cli_run.cpp
    src/core/relative_time.cpp
    src/core/settings.cpp
    src/core/filter_library_model.cpp
    src/core/schema_catalog.cpp
    src/core/node_documentation_model.cpp
    src/core/node_documentation_preview.cpp
    src/core/node_documentation_search.cpp
    src/core/connection_types.cpp
    src/core/navi/type.cpp
    src/core/navi/number_set.cpp
    src/core/navi/parser.cpp
    src/core/navi/evaluate.cpp
    src/core/navi/builtin.cpp
    src/core/navi/builtin_numbers.cpp
    src/core/navi/chainner_builtin.cpp
    src/core/navi/chainner_scope.cpp
    src/core/navi/node_function.cpp
    src/core/navi/catalog_functions.cpp
    src/core/navi/graph_types.cpp
    src/core/navi/type_tags.cpp
    src/core/navi/port_presentation.cpp
    src/core/navi/explain.cpp
    src/core/navi/mismatch.cpp
    src/core/navi/validity.cpp
    src/core/navi/refusal.cpp
    src/core/connection_image_fields.cpp
    src/core/runtime_output_types.cpp
    src/core/backend_json.cpp
    src/core/frame_run.cpp
    src/core/node_card_state.cpp
    src/core/node_key_info.cpp
    src/core/path_field_display.cpp
    src/core/sample_chain.cpp
    src/core/viewer_keys.cpp
    src/authoring/uuid.cpp
    src/authoring/input_values.cpp
    src/authoring/number_draft.cpp
    src/authoring/catalog_query.cpp
    src/authoring/pane_palette.cpp
    src/authoring/edge_routing.cpp
    src/authoring/graph_authoring.cpp
    src/preview/preview_payload.cpp
    src/preview/preview_viewport.cpp
    src/preview/wic_decoder.cpp
    src/preview/preview_worker.cpp
    src/preview/preview_host.cpp
    src/backend/http_client.cpp
    src/backend/sse_parser.cpp
    src/backend/backend_manager.cpp
    src/backend/backend_manager_sources.cpp
    src/backend/python_setup.cpp
    src/render/font_atlas.cpp
    src/render/edge_geometry.cpp
    src/render/frame_builder.cpp
    src/render/node_footer.cpp
    src/render/node_widget_resize.cpp
    src/render/inline_node_fields.cpp
    src/render/note_node.cpp
    src/render/startup_splash.cpp
    src/render/stock_icons.cpp
    src/render/text_shaper.cpp
    src/update/build_stamp.cpp
    src/update/install_files.cpp
    src/update/install_records.cpp
    src/update/open_programs.cpp
    src/update/release_rules.cpp
    src/update/release_source.cpp
    src/update/staging.cpp
    src/update/startup_gate.cpp
    src/update/tar_reader.cpp
    src/update/update_choices.cpp
    src/update/update_host.cpp
    src/update/zip_reader.cpp
)
target_include_directories(chainner_app_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
)
target_include_directories(chainner_app_core PRIVATE
    "${chainner_regex_dir}/unicode_tables"
    "${CMAKE_CURRENT_BINARY_DIR}/generated_build"
)
add_dependencies(chainner_app_core chainner_app_build_stamp)
target_link_libraries(chainner_app_core PRIVATE chainner_app_regex)
set_target_properties(chainner_app_core PROPERTIES
    C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
)
target_compile_options(chainner_app_core PRIVATE /W4 /WX $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
if(WIN32)
    target_link_libraries(chainner_app_core PUBLIC ws2_32 gdi32 user32 ole32 windowscodecs dwrite bcrypt winhttp)
    target_link_libraries(chainner_app_core PRIVATE chainner_app_zlib)
endif()

# Native Windows Vulkan application: "chaiNNer-C Experimental"
enable_language(RC)
# The program's version resource takes the product version from its one definition.
set(chainner_c_app_version_header "${CMAKE_CURRENT_SOURCE_DIR}/src/core/app_version.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${chainner_c_app_version_header}")
file(STRINGS "${chainner_c_app_version_header}" chainner_c_app_version_line REGEX "^#define CHAINNER_APP_VERSION ")
if(NOT chainner_c_app_version_line MATCHES "^#define CHAINNER_APP_VERSION \"(([0-9]+)\\.([0-9]+)\\.([0-9]+))\"$")
    message(FATAL_ERROR "${chainner_c_app_version_header} does not define CHAINNER_APP_VERSION once as major.minor.patch")
endif()
set(CHAINNER_APP_VERSION "${CMAKE_MATCH_1}")
set(CHAINNER_APP_VERSION_NUMBERS "${CMAKE_MATCH_2},${CMAKE_MATCH_3},${CMAKE_MATCH_4},0")
set(editor_shell_resource "${CMAKE_CURRENT_BINARY_DIR}/editor_shell_assets.rc")
configure_file(src/platform/editor_shell_assets.rc.in "${editor_shell_resource}" @ONLY)
# The RC compiler's include scan does not track files read by RCDATA and ICON.
# The mask generator writes the payload and its C++ index in the same pass.
set_property(SOURCE "${editor_shell_resource}" PROPERTY OBJECT_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/editor_shell_assets.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/stock-icon-masks.r8"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/stock-icon-names.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/stock-icon-notices.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/stock-relative-time-notices.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/regex-syntax/LICENSE-APACHE"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/public/icons/win/icon.ico"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/public/splash_imgs/background.png"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/public/splash_imgs/front.png"
)
add_executable(chaiNNer-C-Experimental WIN32
    src/main.cpp
    src/platform/authoring_panel.cpp
    src/platform/dependency_dialog.cpp
    src/platform/editor_automation.cpp
    src/platform/editor_menu_bar.cpp
    src/platform/editor_shell.cpp
    src/platform/filter_library_dialog.cpp
    src/platform/format_chain_worker.cpp
    src/platform/inline_color_dialog.cpp
    src/platform/inline_dropdown_popup.cpp
    src/platform/inline_node_editor.cpp
    src/platform/doc_preview_painter.cpp
    src/platform/node_documentation_dialog.cpp
    src/platform/open_dialog.cpp
    src/platform/settings_dialog.cpp
    src/platform/pane_search_popup.cpp
    src/platform/selector_discovery.cpp
    src/platform/shell_system_usage.cpp
    src/platform/single_instance.cpp
    src/platform/update_gate.cpp
    src/platform/stock_context_menu.cpp
    src/platform/stock_icon_painter.cpp
    src/platform/stock_commands.cpp
    src/core/format_chain_layers.cpp
    src/core/format_chain_order.cpp
    src/platform/unsaved_dialog.cpp
    src/platform/win32_app.cpp
    src/platform/win32_vsview.cpp
    src/platform/vsview_bridge.cpp
    src/platform/win32_frame_run.cpp
    src/platform/win32_widget_resize.cpp
    src/platform/win32_graph_accessibility.cpp
    src/platform/win32_node_context.cpp
    src/platform/win32_edge_routing.cpp
    src/platform/win32_canvas_auto_pan.cpp
    src/platform/win32_socket_tooltip.cpp
    src/platform/win32_input_hint.cpp
    src/platform/win32_document_open.cpp
    src/platform/win32_field_paths.cpp
    src/platform/win32_automatic_sources.cpp
    src/platform/source_file_watcher.cpp
    src/platform/win32_output_types.cpp
    src/platform/win32_output_eye.cpp
    src/platform/clipboard_text.cpp
    src/platform/edit_cue.cpp
    src/platform/node_footer_input.cpp
    src/preview/vulkan_preview_renderer.cpp
    src/render/render_worker.cpp
    src/render/vulkan_dispatch.cpp
    src/render/vulkan_renderer.cpp
    src/platform/editor_compatibility.manifest
    "${editor_shell_resource}"
)
add_dependencies(chaiNNer-C-Experimental chainner_app_shaders chainner_app_fonts)
target_include_directories(chaiNNer-C-Experimental PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${chainner_c_shader_out_dir}"
)
target_include_directories(chaiNNer-C-Experimental SYSTEM PRIVATE
    "${chainner_c_vulkan_include}"
)
target_compile_definitions(chaiNNer-C-Experimental PRIVATE
    VK_NO_PROTOTYPES
    VK_USE_PLATFORM_WIN32_KHR
    UNICODE
    _UNICODE
)
# The release ships the program as chaiNNer.exe: the name installed releases relaunch after
# an update, and a plain name the updater accepts (src/main/updater.ts, PLAIN_NAME).
set_target_properties(chaiNNer-C-Experimental PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    OUTPUT_NAME chaiNNer
)
target_compile_options(chaiNNer-C-Experimental PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/WX;/EHsc>")
target_link_libraries(chaiNNer-C-Experimental PRIVATE
    chainner_app_core
    gdiplus
    comdlg32
    dwmapi
    comctl32
    msimg32
    shell32
    oleacc
    oleaut32
    pathcch
    uiautomationcore
    uuid
)

# Opt-in CPU-only acceptance check executable (links NO Vulkan library, never touches GPU).
add_executable(chainner_app_tests EXCLUDE_FROM_ALL
    tests/app_core_tests.cpp
    tests/catalog_dump.cpp
    tests/navi_vectors.cpp
    tests/node_vectors.cpp
    tests/filter_library_tests.cpp
    tests/python_setup_tests.cpp
    tests/update_tests.cpp
)
target_include_directories(chainner_app_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(chainner_app_tests PRIVATE UNICODE _UNICODE)
set_target_properties(chainner_app_tests PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
)
target_compile_options(chainner_app_tests PRIVATE /W4 /WX /EHsc)
target_link_libraries(chainner_app_tests PRIVATE chainner_app_core chainner_app_zlib)
add_dependencies(chainner_app_tests chainner_app_fonts)
