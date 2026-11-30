#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winnls.h>
#include <dwrite_3.h>
#if defined(_MSC_VER)
#pragma comment(lib, "dwrite.lib")
#endif
#endif

#include "render/text_shaper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <initializer_list>
#include <limits>
#include <new>
#include <system_error>
#include <utility>

namespace cn::app {
namespace {

constexpr uint32_t kReplacementCp = 0xFFFDu;
constexpr float kUnconstrainedLayoutExtent = 1048576.0f;

// True for non-spacing / combining marks, variation selectors, emoji modifiers, and joiners
// that belong to the same user-perceived grapheme cluster as the preceding base character.
bool is_cluster_extending_codepoint(uint32_t cp) noexcept {
    if (cp == 0x200Du || cp == 0x200Cu) return true; // ZWJ / ZWNJ
    if (cp >= 0x0300u && cp <= 0x036Fu) return true; // Combining Diacritical Marks
    if (cp >= 0x0483u && cp <= 0x0489u) return true; // Cyrillic combining
    if (cp >= 0x0591u && cp <= 0x05BDu) return true; // Hebrew cantillation / points
    if (cp == 0x05BFu || cp == 0x05C1u || cp == 0x05C2u || cp == 0x05C4u || cp == 0x05C5u || cp == 0x05C7u) return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true; // Arabic honorifics
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true; // Arabic harakat / combining
    if (cp == 0x0670u) return true;
    if (cp >= 0x06D6u && cp <= 0x06EDu) return true;
    if (cp >= 0x0900u && cp <= 0x0903u) return true; // Devanagari signs
    if (cp >= 0x093Au && cp <= 0x094Fu) return true;
    if (cp >= 0x0951u && cp <= 0x0957u) return true;
    if (cp >= 0x0962u && cp <= 0x0963u) return true;
    if (cp >= 0x0E31u && cp <= 0x0E3Au) return true; // Thai combining
    if (cp >= 0x0E47u && cp <= 0x0E4Eu) return true;
    if (cp >= 0x1AB0u && cp <= 0x1AFFu) return true; // Combining Diacritical Marks Extended
    if (cp >= 0x1DC0u && cp <= 0x1DFFu) return true; // Combining Diacritical Marks Supplement
    if (cp >= 0x20D0u && cp <= 0x20FFu) return true; // Combining Diacritical Marks for Symbols
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return true; // Variation Selectors
    if (cp >= 0xFE20u && cp <= 0xFE2Fu) return true; // Combining Half Marks
    if (cp >= 0xE0100u && cp <= 0xE01EFu) return true; // Variation Selectors Supplement
    if (cp >= 0x1F3FBu && cp <= 0x1F3FFu) return true; // Emoji skin-tone modifiers
    return false;
}

bool is_word_codepoint(uint32_t cp) noexcept {
    if (cp == '_' || cp == '$' || cp == '\'') return true;
    if ((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
        return true;
    }
    if (cp >= 0x80u) {
        // Treat non-ASCII letters/digits/ideographs as word characters (exclude common spaces/punctuation).
        if (cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x200Bu) || cp == 0x3000u) return false;
        if (cp >= 0x2010u && cp <= 0x2027u) return false;
        if (cp >= 0x3001u && cp <= 0x303Fu) return false;
        if (cp >= 0xFF01u && cp <= 0xFF0Fu) return false;
        return true;
    }
    return false;
}

bool is_utf16_high_surrogate(wchar_t w) noexcept {
    const uint16_t u = static_cast<uint16_t>(w);
    return u >= 0xD800u && u <= 0xDBFFu;
}

bool is_utf16_low_surrogate(wchar_t w) noexcept {
    const uint16_t u = static_cast<uint16_t>(w);
    return u >= 0xDC00u && u <= 0xDFFFu;
}

uint32_t peek_utf16_codepoint(std::wstring_view ws, size_t idx) noexcept {
    if (idx >= ws.size()) return 0u;
    const uint16_t w0 = static_cast<uint16_t>(ws[idx]);
    if (w0 >= 0xD800u && w0 <= 0xDBFFu && idx + 1u < ws.size()) {
        const uint16_t w1 = static_cast<uint16_t>(ws[idx + 1u]);
        if (w1 >= 0xDC00u && w1 <= 0xDFFFu) {
            return 0x10000u + ((static_cast<uint32_t>(w0 - 0xD800u) << 10u) | static_cast<uint32_t>(w1 - 0xDC00u));
        }
    }
    return static_cast<uint32_t>(w0);
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = kReplacementCp;
    }
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

void append_utf16_codepoint(std::wstring& out, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        cp = kReplacementCp;
    }
    if (cp <= 0xFFFFu) {
        out.push_back(static_cast<wchar_t>(cp));
    } else {
        const uint32_t v = cp - 0x10000u;
        out.push_back(static_cast<wchar_t>(0xD800u + (v >> 10u)));
        out.push_back(static_cast<wchar_t>(0xDC00u + (v & 0x3FFu)));
    }
}

// Decodes one RFC 3629 UTF-8 codepoint starting at `pos`, advancing `pos` by the exact
// valid sequence length or by the maximal ill-formed subpart (emitting U+FFFD).
uint32_t next_utf8_codepoint_checked(std::string_view s, size_t& pos, bool& out_invalid) noexcept {
    if (pos >= s.size()) return 0u;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 <= 0x7Fu) {
        ++pos;
        return static_cast<uint32_t>(b0);
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
            if ((b1 & 0xC0u) == 0x80u) {
                pos += 2u;
                return (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
            }
        }
        ++pos;
        out_invalid = true;
        return kReplacementCp;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (pos + 1u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
            const bool b1_ok = ((b1 & 0xC0u) == 0x80u)
                && !(b0 == 0xE0u && b1 < 0xA0u)
                && !(b0 == 0xEDu && b1 >= 0xA0u);
            if (b1_ok) {
                if (pos + 2u < s.size()) {
                    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
                    if ((b2 & 0xC0u) == 0x80u) {
                        pos += 3u;
                        return (static_cast<uint32_t>(b0 & 0x0Fu) << 12u)
                            | (static_cast<uint32_t>(b1 & 0x3Fu) << 6u)
                            | static_cast<uint32_t>(b2 & 0x3Fu);
                    }
                }
                pos += 2u;
                out_invalid = true;
                return kReplacementCp;
            }
        }
        ++pos;
        out_invalid = true;
        return kReplacementCp;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (pos + 1u < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
            const bool b1_ok = ((b1 & 0xC0u) == 0x80u)
                && !(b0 == 0xF0u && b1 < 0x90u)
                && !(b0 == 0xF4u && b1 > 0x8Fu);
            if (b1_ok) {
                if (pos + 2u < s.size()) {
                    const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
                    if ((b2 & 0xC0u) == 0x80u) {
                        if (pos + 3u < s.size()) {
                            const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
                            if ((b3 & 0xC0u) == 0x80u) {
                                pos += 4u;
                                return (static_cast<uint32_t>(b0 & 0x07u) << 18u)
                                    | (static_cast<uint32_t>(b1 & 0x3Fu) << 12u)
                                    | (static_cast<uint32_t>(b2 & 0x3Fu) << 6u)
                                    | static_cast<uint32_t>(b3 & 0x3Fu);
                            }
                        }
                        pos += 3u;
                        out_invalid = true;
                        return kReplacementCp;
                    }
                }
                pos += 2u;
                out_invalid = true;
                return kReplacementCp;
            }
        }
        ++pos;
        out_invalid = true;
        return kReplacementCp;
    }

    ++pos;
    out_invalid = true;
    return kReplacementCp;
}

struct MappedUtf16 {
    std::wstring utf16;
    std::vector<size_t> u16_to_u8; // size == utf16.size() + 1; maps each UTF-16 index to original UTF-8 byte offset
    bool had_invalid_utf8 = false;
    bool truncated = false;
};

MappedUtf16 decode_utf8_to_utf16_mapped(
    std::string_view utf8_text,
    bool single_line,
    size_t max_code_units
) {
    MappedUtf16 res;
    if (utf8_text.empty() || max_code_units == 0u) {
        res.u16_to_u8.push_back(0u);
        return res;
    }

    const size_t est = std::min(utf8_text.size(), max_code_units);
    res.utf16.reserve(est);
    res.u16_to_u8.reserve(est + 1u);

    size_t pos = 0u;
    size_t last_safe_len = 0u;

    while (pos < utf8_text.size()) {
        const size_t cp_start_byte = pos;
        const size_t before_len = res.utf16.size();
        uint32_t cp = next_utf8_codepoint_checked(utf8_text, pos, res.had_invalid_utf8);

        if (single_line) {
            if (cp == '\r') {
                if (pos < utf8_text.size() && utf8_text[pos] == '\n') {
                    ++pos;
                }
                cp = ' ';
            } else if (cp == '\n' || cp == '\t' || cp == 0x0085u || cp == 0x2028u || cp == 0x2029u) {
                cp = ' ';
            } else if (cp < 0x20u || cp == 0x7Fu) {
                continue;
            }
        }

        const size_t units_needed = (cp > 0xFFFFu) ? 2u : 1u;
        if (before_len + units_needed > max_code_units) {
            res.truncated = true;
            if (is_cluster_extending_codepoint(cp) && last_safe_len < before_len) {
                res.utf16.resize(last_safe_len);
                res.u16_to_u8.resize(last_safe_len);
            }
            break;
        }

        if (!is_cluster_extending_codepoint(cp)) {
            last_safe_len = before_len;
        }
        append_utf16_codepoint(res.utf16, cp);
        res.u16_to_u8.push_back(cp_start_byte);
        if (units_needed == 2u) {
            res.u16_to_u8.push_back(cp_start_byte);
        }
    }

    res.u16_to_u8.push_back(pos);
    return res;
}

#ifdef _WIN32

template <typename T>
class ComPtr {
public:
    ComPtr() noexcept = default;
    ~ComPtr() noexcept { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    ComPtr(ComPtr&& rhs) noexcept : ptr_(rhs.ptr_) { rhs.ptr_ = nullptr; }
    ComPtr& operator=(ComPtr&& rhs) noexcept {
        if (this != &rhs) {
            reset();
            ptr_ = rhs.ptr_;
            rhs.ptr_ = nullptr;
        }
        return *this;
    }

    void reset(T* next = nullptr) noexcept {
        if (ptr_ != nullptr) {
            ptr_->Release();
        }
        ptr_ = next;
    }

    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    T** put() noexcept {
        reset();
        return &ptr_;
    }

    T* detach() noexcept {
        T* p = ptr_;
        ptr_ = nullptr;
        return p;
    }

private:
    T* ptr_ = nullptr;
};

bool guid_equal(const GUID& a, const GUID& b) noexcept {
    return std::memcmp(&a, &b, sizeof(GUID)) == 0;
}

std::string format_hresult(const char* op, HRESULT hr) {
    char buf[128]{};
    std::snprintf(buf, sizeof(buf), "%s failed (HRESULT 0x%08lX).", op, static_cast<unsigned long>(hr));
    return std::string(buf);
}

std::string path_to_utf8_local(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::wstring lowercase_wide(std::wstring_view ws) {
    std::wstring out;
    out.reserve(ws.size());
    for (wchar_t ch : ws) {
        out.push_back(static_cast<wchar_t>(std::towlower(ch)));
    }
    return out;
}

DWRITE_FONT_WEIGHT to_dwrite_weight(TextWeight w) noexcept {
    switch (w) {
        case TextWeight::Light: return DWRITE_FONT_WEIGHT_LIGHT;
        case TextWeight::Regular: return DWRITE_FONT_WEIGHT_NORMAL;
        case TextWeight::Medium: return DWRITE_FONT_WEIGHT_MEDIUM;
        case TextWeight::SemiBold: return DWRITE_FONT_WEIGHT_SEMI_BOLD;
        case TextWeight::Bold: return DWRITE_FONT_WEIGHT_BOLD;
        case TextWeight::ExtraBold: return DWRITE_FONT_WEIGHT_EXTRA_BOLD;
    }
    return DWRITE_FONT_WEIGHT_NORMAL;
}

DWRITE_FONT_STYLE to_dwrite_style(TextStyle s) noexcept {
    switch (s) {
        case TextStyle::Normal: return DWRITE_FONT_STYLE_NORMAL;
        case TextStyle::Italic: return DWRITE_FONT_STYLE_ITALIC;
    }
    return DWRITE_FONT_STYLE_NORMAL;
}

const wchar_t* stock_mono_family(IDWriteFactory& factory) {
    static const wchar_t* const family = [&factory]() -> const wchar_t* {
        ComPtr<IDWriteFontCollection> system_fonts;
        if (FAILED(factory.GetSystemFontCollection(system_fonts.put(), FALSE)) || !system_fonts) return nullptr;
        for (const wchar_t* candidate : {L"SFMono-Regular", L"Menlo", L"Monaco",
                L"Consolas", L"Liberation Mono", L"Courier New"}) {
            UINT32 index = 0;
            BOOL exists = FALSE;
            if (SUCCEEDED(system_fonts->FindFamilyName(candidate, &index, &exists)) && exists) return candidate;
        }
        return nullptr;
    }();
    return family;
}

std::wstring find_family_in_collection(
    IDWriteFontCollection* col,
    std::initializer_list<const wchar_t*> exact_names,
    std::wstring_view fallback_substring_lower
) {
    if (col == nullptr) {
        return {};
    }
    for (const wchar_t* cand : exact_names) {
        UINT32 idx = 0u;
        BOOL exists = FALSE;
        if (SUCCEEDED(col->FindFamilyName(cand, &idx, &exists)) && exists != FALSE) {
            return std::wstring(cand);
        }
    }

    const UINT32 count = col->GetFontFamilyCount();
    for (UINT32 i = 0u; i < count; ++i) {
        ComPtr<IDWriteFontFamily> family;
        if (FAILED(col->GetFontFamily(i, family.put())) || !family) continue;
        ComPtr<IDWriteLocalizedStrings> names;
        if (FAILED(family->GetFamilyNames(names.put())) || !names) continue;
        const UINT32 ncount = names->GetCount();
        for (UINT32 ni = 0u; ni < ncount; ++ni) {
            UINT32 len = 0u;
            if (FAILED(names->GetStringLength(ni, &len)) || len == 0u || len > 256u) continue;
            std::wstring buf(static_cast<size_t>(len) + 1u, L'\0');
            if (FAILED(names->GetString(ni, buf.data(), len + 1u))) continue;
            buf.resize(len);
            const std::wstring lower = lowercase_wide(buf);
            if (!fallback_substring_lower.empty()
                && lower.find(fallback_substring_lower) != std::wstring::npos) {
                return buf;
            }
        }
    }
    return {};
}

struct CollectedGlyphRun {
    ComPtr<IDWriteGlyphRunAnalysis> analysis;
    RECT bounds{};
    DWRITE_TEXTURE_TYPE texture_type = DWRITE_TEXTURE_CLEARTYPE_3x1;
};

// Minimal synchronous DirectWrite IDWriteTextRenderer collector that captures each shaped
// glyph run's exact alpha texture analysis and pixel bounds for coverage compositing.
class CoverageCollectorRenderer final : public IDWriteTextRenderer {
public:
    explicit CoverageCollectorRenderer(
        IDWriteFactory* factory,
        std::vector<CollectedGlyphRun>& runs
    ) noexcept
        : factory_(factory), runs_(runs) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (ppvObject == nullptr) return E_POINTER;
        if (guid_equal(riid, __uuidof(IUnknown))
            || guid_equal(riid, __uuidof(IDWritePixelSnapping))
            || guid_equal(riid, __uuidof(IDWriteTextRenderer))) {
            *ppvObject = static_cast<IDWriteTextRenderer*>(this);
            AddRef();
            return S_OK;
        }
        *ppvObject = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return 1u; }
    ULONG STDMETHODCALLTYPE Release() override { return 1u; }

    HRESULT STDMETHODCALLTYPE IsPixelSnappingDisabled(
        void* /*clientDrawingContext*/,
        BOOL* isDisabled
    ) noexcept override {
        if (isDisabled == nullptr) return E_POINTER;
        *isDisabled = FALSE;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetCurrentTransform(
        void* /*clientDrawingContext*/,
        DWRITE_MATRIX* transform
    ) noexcept override {
        if (transform == nullptr) return E_POINTER;
        transform->m11 = 1.0f;
        transform->m12 = 0.0f;
        transform->m21 = 0.0f;
        transform->m22 = 1.0f;
        transform->dx = 0.0f;
        transform->dy = 0.0f;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetPixelsPerDip(
        void* /*clientDrawingContext*/,
        FLOAT* pixelsPerDip
    ) noexcept override {
        if (pixelsPerDip == nullptr) return E_POINTER;
        // Exact physical pixel agreement (1 layout unit == 1 physical pixel; caller scales font_px by DPI * zoom).
        *pixelsPerDip = 1.0f;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DrawGlyphRun(
        void* /*clientDrawingContext*/,
        FLOAT baselineOriginX,
        FLOAT baselineOriginY,
        DWRITE_MEASURING_MODE measuringMode,
        DWRITE_GLYPH_RUN const* glyphRun,
        DWRITE_GLYPH_RUN_DESCRIPTION const* /*glyphRunDescription*/,
        IUnknown* /*clientDrawingEffect*/
    ) noexcept override {
        if (factory_ == nullptr || glyphRun == nullptr || glyphRun->glyphCount == 0u || glyphRun->fontFace == nullptr) {
            return S_OK;
        }
        if (glyphRun->fontEmSize <= 0.0f || !std::isfinite(baselineOriginX) || !std::isfinite(baselineOriginY)) {
            return S_OK;
        }

        // Try symmetric 2D antialiased coverage first, falling back cleanly if a font only
        // supports natural or aliased rasterization (e.g., embedded CJK bitmap strikes).
        static constexpr DWRITE_RENDERING_MODE kModes[3] = {
            DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
            DWRITE_RENDERING_MODE_NATURAL,
            DWRITE_RENDERING_MODE_ALIASED,
        };

        ComPtr<IDWriteGlyphRunAnalysis> analysis;
        HRESULT hr = E_FAIL;
        for (DWRITE_RENDERING_MODE mode : kModes) {
            hr = factory_->CreateGlyphRunAnalysis(
                glyphRun,
                1.0f,
                nullptr,
                mode,
                measuringMode,
                baselineOriginX,
                baselineOriginY,
                analysis.put()
            );
            if (SUCCEEDED(hr) && analysis) {
                break;
            }
        }
        if (FAILED(hr) || !analysis) {
            return hr;
        }

        RECT bounds{};
        DWRITE_TEXTURE_TYPE tex_type = DWRITE_TEXTURE_CLEARTYPE_3x1;
        hr = analysis->GetAlphaTextureBounds(DWRITE_TEXTURE_CLEARTYPE_3x1, &bounds);
        if (FAILED(hr) || bounds.right <= bounds.left || bounds.bottom <= bounds.top) {
            tex_type = DWRITE_TEXTURE_ALIASED_1x1;
            hr = analysis->GetAlphaTextureBounds(DWRITE_TEXTURE_ALIASED_1x1, &bounds);
            if (FAILED(hr) || bounds.right <= bounds.left || bounds.bottom <= bounds.top) {
                return S_OK; // Whitespace or invisible format control run.
            }
        }

        CollectedGlyphRun entry{};
        entry.analysis = std::move(analysis);
        entry.bounds = bounds;
        entry.texture_type = tex_type;
        try {
            runs_.push_back(std::move(entry));
        } catch (const std::bad_alloc&) {
            return E_OUTOFMEMORY;
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DrawUnderline(
        void* /*clientDrawingContext*/,
        FLOAT /*baselineOriginX*/,
        FLOAT /*baselineOriginY*/,
        DWRITE_UNDERLINE const* /*underline*/,
        IUnknown* /*clientDrawingEffect*/
    ) noexcept override {
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DrawStrikethrough(
        void* /*clientDrawingContext*/,
        FLOAT /*baselineOriginX*/,
        FLOAT /*baselineOriginY*/,
        DWRITE_STRIKETHROUGH const* /*strikethrough*/,
        IUnknown* /*clientDrawingEffect*/
    ) noexcept override {
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DrawInlineObject(
        void* clientDrawingContext,
        FLOAT originX,
        FLOAT originY,
        IDWriteInlineObject* inlineObject,
        BOOL isSideways,
        BOOL isRightToLeft,
        IUnknown* clientDrawingEffect
    ) noexcept override {
        if (inlineObject != nullptr) {
            return inlineObject->Draw(
                clientDrawingContext,
                this,
                originX,
                originY,
                isSideways,
                isRightToLeft,
                clientDrawingEffect
            );
        }
        return S_OK;
    }

private:
    IDWriteFactory* factory_ = nullptr;
    std::vector<CollectedGlyphRun>& runs_;
};

#endif // _WIN32

} // namespace

std::filesystem::path resolve_default_fonts_dir() {
#ifdef _WIN32
    wchar_t buf[32768]{};
    const DWORD len = ::GetModuleFileNameW(
        nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]))
    );
    if (len == 0u || len >= static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]))) {
        return {};
    }
    return std::filesystem::path(std::wstring(buf, len)).parent_path() / L"resources" / L"fonts";
#else
    return {};
#endif
}

bool is_fast_ascii(std::string_view text) noexcept {
    for (unsigned char c : text) {
        if (c < 0x20u || c > 0x7Eu) {
            return false;
        }
    }
    return true;
}

Utf8ToUtf16Result decode_utf8_to_utf16_checked(
    std::string_view utf8_text,
    bool single_line,
    size_t max_code_units
) {
    Utf8ToUtf16Result res;
    if (utf8_text.empty() || max_code_units == 0u) {
        return res;
    }

    res.utf16.reserve(std::min(utf8_text.size(), max_code_units));
    size_t pos = 0u;
    size_t last_safe_len = 0u;

    while (pos < utf8_text.size()) {
        const size_t before_len = res.utf16.size();
        uint32_t cp = next_utf8_codepoint_checked(utf8_text, pos, res.had_invalid_utf8);

        if (single_line) {
            if (cp == '\r') {
                if (pos < utf8_text.size() && utf8_text[pos] == '\n') {
                    ++pos;
                }
                cp = ' ';
            } else if (cp == '\n' || cp == '\t' || cp == 0x0085u || cp == 0x2028u || cp == 0x2029u) {
                cp = ' ';
            } else if (cp < 0x20u || cp == 0x7Fu) {
                continue;
            }
        }

        const size_t units_needed = (cp > 0xFFFFu) ? 2u : 1u;
        if (before_len + units_needed > max_code_units) {
            res.truncated = true;
            if (is_cluster_extending_codepoint(cp) && last_safe_len < before_len) {
                res.utf16.resize(last_safe_len);
            }
            break;
        }

        if (!is_cluster_extending_codepoint(cp)) {
            last_safe_len = before_len;
        }
        append_utf16_codepoint(res.utf16, cp);
    }

    if (res.truncated && max_code_units >= 3u) {
        size_t keep = std::min(res.utf16.size(), max_code_units - 3u);
        while (keep > 0u && (is_utf16_low_surrogate(res.utf16[keep])
            || (keep < res.utf16.size() && is_cluster_extending_codepoint(peek_utf16_codepoint(res.utf16, keep))))) {
            --keep;
        }
        if (keep > 0u && is_utf16_high_surrogate(res.utf16[keep - 1u])) {
            --keep;
        }
        res.utf16.resize(keep);
        res.utf16.append(L"...");
    }

    return res;
}

std::string encode_utf16_to_utf8(std::wstring_view utf16_text) {
    std::string out;
    out.reserve(utf16_text.size());
    size_t i = 0u;
    while (i < utf16_text.size()) {
        const uint16_t w0 = static_cast<uint16_t>(utf16_text[i]);
        if (w0 >= 0xD800u && w0 <= 0xDBFFu) {
            if (i + 1u < utf16_text.size()) {
                const uint16_t w1 = static_cast<uint16_t>(utf16_text[i + 1u]);
                if (w1 >= 0xDC00u && w1 <= 0xDFFFu) {
                    const uint32_t cp = 0x10000u
                        + ((static_cast<uint32_t>(w0 - 0xD800u) << 10u) | static_cast<uint32_t>(w1 - 0xDC00u));
                    append_utf8_codepoint(out, cp);
                    i += 2u;
                    continue;
                }
            }
            append_utf8_codepoint(out, kReplacementCp);
            ++i;
            continue;
        }
        if (w0 >= 0xDC00u && w0 <= 0xDFFFu) {
            append_utf8_codepoint(out, kReplacementCp);
            ++i;
            continue;
        }
        append_utf8_codepoint(out, static_cast<uint32_t>(w0));
        ++i;
    }
    return out;
}

std::string sanitize_single_line_utf8(
    std::string_view utf8_text,
    size_t max_codepoints,
    bool append_ellipsis
) {
    if (utf8_text.empty() || max_codepoints == 0u) {
        return {};
    }

    if (utf8_text.size() <= max_codepoints && is_fast_ascii(utf8_text)) {
        return std::string(utf8_text);
    }

    std::string out;
    out.reserve(std::min(utf8_text.size(), max_codepoints * 3u));

    size_t pos = 0u;
    size_t cp_count = 0u;
    size_t last_cluster_end = 0u;
    bool invalid = false;
    bool truncated = false;
    bool prev_was_zwj = false;

    while (pos < utf8_text.size()) {
        uint32_t cp = next_utf8_codepoint_checked(utf8_text, pos, invalid);
        if (cp == '\r') {
            if (pos < utf8_text.size() && utf8_text[pos] == '\n') {
                ++pos;
            }
            cp = ' ';
        } else if (cp == '\n' || cp == '\t' || cp == 0x0085u || cp == 0x2028u || cp == 0x2029u) {
            cp = ' ';
        } else if (cp < 0x20u || cp == 0x7Fu) {
            continue;
        }

        const bool extending = prev_was_zwj || is_cluster_extending_codepoint(cp);
        if (!extending) {
            if (cp_count >= max_codepoints) {
                truncated = true;
                break;
            }
            last_cluster_end = out.size();
            ++cp_count;
        } else if (cp_count == 0u) {
            ++cp_count;
        }

        append_utf8_codepoint(out, cp);
        prev_was_zwj = (cp == 0x200Du);
    }

    if (truncated && append_ellipsis) {
        if (last_cluster_end < out.size() && cp_count >= max_codepoints) {
            out.resize(last_cluster_end);
        }
        out.append("...");
    }
    return out;
}

size_t utf8_snap_to_boundary(std::string_view text, size_t byte_offset) noexcept {
    if (byte_offset >= text.size()) return text.size();
    while (byte_offset > 0u && (static_cast<uint8_t>(text[byte_offset]) & 0xC0u) == 0x80u) {
        --byte_offset;
    }
    return byte_offset;
}

size_t utf8_next_cluster_boundary(std::string_view text, size_t byte_offset) noexcept {
    size_t pos = utf8_snap_to_boundary(text, byte_offset);
    if (pos >= text.size()) return text.size();

    bool inv = false;
    uint32_t prev_cp = next_utf8_codepoint_checked(text, pos, inv);
    while (pos < text.size()) {
        size_t peek = pos;
        const uint32_t next_cp = next_utf8_codepoint_checked(text, peek, inv);
        if (prev_cp == 0x200Du) {
            // Keep ZWJ-joined emoji sequence together.
            pos = peek;
            prev_cp = next_cp;
            continue;
        }
        if (is_cluster_extending_codepoint(next_cp)) {
            pos = peek;
            prev_cp = next_cp;
            continue;
        }
        break;
    }
    return pos;
}

size_t utf8_prev_cluster_boundary(std::string_view text, size_t byte_offset) noexcept {
    const size_t target = utf8_snap_to_boundary(text, byte_offset);
    if (target == 0u) return 0u;

    // Walk forward from a short bounded lookback (or 0 for typical UI strings) to stay exact on ZWJ/combining.
    size_t pos = 0u;
    size_t prev_cluster = 0u;
    while (pos < target) {
        prev_cluster = pos;
        const size_t next = utf8_next_cluster_boundary(text, pos);
        if (next <= pos) break;
        pos = next;
    }
    return prev_cluster;
}

size_t utf8_next_word_boundary(std::string_view text, size_t byte_offset) noexcept {
    size_t pos = utf8_snap_to_boundary(text, byte_offset);
    if (pos >= text.size()) return text.size();

    bool inv = false;
    auto peek_cp = [&](size_t p) noexcept -> uint32_t {
        size_t tmp = p;
        return next_utf8_codepoint_checked(text, tmp, inv);
    };

    // Skip non-word separators first if starting on whitespace/punctuation.
    while (pos < text.size() && !is_word_codepoint(peek_cp(pos))) {
        const size_t next = utf8_next_cluster_boundary(text, pos);
        if (next <= pos) break;
        pos = next;
    }
    while (pos < text.size() && is_word_codepoint(peek_cp(pos))) {
        const size_t next = utf8_next_cluster_boundary(text, pos);
        if (next <= pos) break;
        pos = next;
    }
    return pos;
}

size_t utf8_prev_word_boundary(std::string_view text, size_t byte_offset) noexcept {
    size_t pos = utf8_snap_to_boundary(text, byte_offset);
    if (pos == 0u) return 0u;

    bool inv = false;
    auto peek_cp = [&](size_t p) noexcept -> uint32_t {
        size_t tmp = p;
        return next_utf8_codepoint_checked(text, tmp, inv);
    };

    while (pos > 0u) {
        const size_t prev = utf8_prev_cluster_boundary(text, pos);
        if (is_word_codepoint(peek_cp(prev))) {
            pos = prev;
            break;
        }
        pos = prev;
    }
    while (pos > 0u) {
        const size_t prev = utf8_prev_cluster_boundary(text, pos);
        if (!is_word_codepoint(peek_cp(prev))) {
            break;
        }
        pos = prev;
    }
    return pos;
}

// ===========================================================================
// TextShaper::Impl (Windows DirectWrite + private bundled stock font collection)
// ===========================================================================

struct TextShaper::Impl {
#ifdef _WIN32
    static constexpr size_t kMaxCachedFormats = 64u;
    static constexpr size_t kMaxScratchBytes = 2u * 1024u * 1024u;

    struct FormatKey {
        TextFontRole role = TextFontRole::Body;
        TextWeight weight = TextWeight::Regular;
        TextStyle style = TextStyle::Normal;
        int32_t px_eighths = 0;

        bool operator==(const FormatKey& o) const noexcept {
            return role == o.role && weight == o.weight && style == o.style && px_eighths == o.px_eighths;
        }
    };

    struct FormatEntry {
        FormatKey key{};
        ComPtr<IDWriteTextFormat> format;
        float ref_baseline = 0.0f;
        float ref_line_height = 0.0f;
        float ellipsis_width = 0.0f;
        float single_ellipsis_width = -1.0f;
    };

    ComPtr<IDWriteFactory> factory;
    ComPtr<IDWriteFontCollection1> private_collection;
    ComPtr<IDWriteFontFallback> body_fallback;
    ComPtr<IDWriteFontFallback> mono_fallback;

    std::wstring locale_name;
    std::wstring body_family_name = L"Segoe UI";
    std::wstring mono_family_name = L"Consolas";
    std::wstring emoji_family_name;
    bool has_private_body = false;
    bool has_private_mono = false;
    bool has_private_emoji = false;
    std::string bundled_warning;

    std::vector<FormatEntry> format_cache;
    std::vector<uint8_t> scratch_alpha;
    std::vector<DWRITE_CLUSTER_METRICS> scratch_clusters;
    std::vector<CollectedGlyphRun> scratch_runs;

    ~Impl() noexcept {
        shutdown();
    }

    void shutdown() noexcept {
        scratch_runs.clear();
        scratch_clusters.clear();
        scratch_alpha.clear();
        scratch_alpha.shrink_to_fit();
        format_cache.clear();
        mono_fallback.reset();
        body_fallback.reset();
        private_collection.reset();
        factory.reset();
        locale_name.clear();
        body_family_name = L"Segoe UI";
        mono_family_name = L"Consolas";
        emoji_family_name.clear();
        has_private_body = false;
        has_private_mono = false;
        has_private_emoji = false;
        bundled_warning.clear();
    }

    void load_private_bundled_fonts(const std::filesystem::path& explicit_fonts_dir) {
        private_collection.reset();
        body_fallback.reset();
        mono_fallback.reset();
        body_family_name = L"Segoe UI";
        mono_family_name = L"Consolas";
        emoji_family_name.clear();
        has_private_body = false;
        has_private_mono = false;
        has_private_emoji = false;
        bundled_warning.clear();

        const std::filesystem::path fonts_dir = explicit_fonts_dir.empty()
            ? resolve_default_fonts_dir()
            : explicit_fonts_dir;
        if (fonts_dir.empty()) {
            bundled_warning = "Bundled fonts path could not be resolved; using Windows system fonts.";
            return;
        }

        std::error_code ec;
        if (!std::filesystem::is_directory(fonts_dir, ec) || ec) {
            bundled_warning = "Bundled stock fonts directory not found at "
                + path_to_utf8_local(fonts_dir) + "; falling back to Windows system fonts.";
            return;
        }

        ComPtr<IDWriteFactory5> factory5;
        if (FAILED(factory->QueryInterface(__uuidof(IDWriteFactory5), reinterpret_cast<void**>(factory5.put())))
            || !factory5) {
            bundled_warning = "DirectWrite IDWriteFactory5 unavailable; falling back to Windows system fonts.";
            return;
        }

        ComPtr<IDWriteFontSetBuilder1> builder;
        HRESULT hr = factory5->CreateFontSetBuilder(builder.put());
        if (FAILED(hr) || !builder) {
            bundled_warning = format_hresult("IDWriteFactory5::CreateFontSetBuilder", hr);
            return;
        }

        const std::filesystem::path font_files[4] = {
            fonts_dir / L"Open Sans" / L"OpenSans-VariableFont_wdth,wght.ttf",
            fonts_dir / L"Open Sans" / L"OpenSans-Italic-VariableFont_wdth,wght.ttf",
            fonts_dir / L"Roboto Mono" / L"RobotoMono-VariableFont_wght.ttf",
            fonts_dir / L"Noto Emoji" / L"NotoEmoji-VariableFont_wght.ttf",
        };

        uint32_t loaded_files = 0u;
        uint32_t missing_files = 0u;
        for (const auto& fpath : font_files) {
            ec.clear();
            if (!std::filesystem::is_regular_file(fpath, ec) || ec) {
                ++missing_files;
                continue;
            }
            ComPtr<IDWriteFontFile> font_file;
            const std::wstring wpath = fpath.native();
            hr = factory->CreateFontFileReference(wpath.c_str(), nullptr, font_file.put());
            if (SUCCEEDED(hr) && font_file) {
                if (SUCCEEDED(builder->AddFontFile(font_file.get()))) {
                    ++loaded_files;
                }
            }
        }

        if (loaded_files == 0u) {
            bundled_warning = "No bundled stock font TTF files could be loaded from "
                + path_to_utf8_local(fonts_dir) + "; falling back to Windows system fonts.";
            return;
        }

        ComPtr<IDWriteFontSet> font_set;
        hr = builder->CreateFontSet(font_set.put());
        if (FAILED(hr) || !font_set) {
            bundled_warning = format_hresult("IDWriteFontSetBuilder::CreateFontSet", hr);
            return;
        }

        hr = factory5->CreateFontCollectionFromFontSet(font_set.get(), private_collection.put());
        if (FAILED(hr) || !private_collection) {
            bundled_warning = format_hresult("IDWriteFactory5::CreateFontCollectionFromFontSet", hr);
            return;
        }

        if (const std::wstring open_sans = find_family_in_collection(
                private_collection.get(), {L"Open Sans"}, L"open sans");
            !open_sans.empty()) {
            body_family_name = open_sans;
            has_private_body = true;
        }
        if (const std::wstring roboto_mono = find_family_in_collection(
                private_collection.get(), {L"Roboto Mono", L"Roboto-Mono"}, L"roboto mono");
            !roboto_mono.empty()) {
            mono_family_name = roboto_mono;
            has_private_mono = true;
        }
        if (const std::wstring noto_emoji = find_family_in_collection(
                private_collection.get(), {L"Noto Emoji"}, L"noto emoji");
            !noto_emoji.empty()) {
            emoji_family_name = noto_emoji;
            has_private_emoji = true;
        }

        if (!has_private_body) {
            bundled_warning = "Bundled Open Sans family missing from "
                + path_to_utf8_local(fonts_dir) + "; falling back to Segoe UI.";
        } else if (missing_files > 0u) {
            bundled_warning = "Some optional bundled stock font files were missing from "
                + path_to_utf8_local(fonts_dir) + "; missing roles will use system fallback.";
        }

        // Build explicit font fallback chains so private Open Sans / Roboto Mono seamlessly
        // fall back to bundled Noto Emoji for emoji codepoints AND to the full Windows system
        // font fallback table for CJK, Arabic/Hebrew RTL, Devanagari, combining marks, and symbols.
        ComPtr<IDWriteFactory2> factory2;
        if (SUCCEEDED(factory->QueryInterface(__uuidof(IDWriteFactory2), reinterpret_cast<void**>(factory2.put())))
            && factory2) {
            ComPtr<IDWriteFontFallback> sys_fallback;
            (void)factory2->GetSystemFontFallback(sys_fallback.put());

            static constexpr DWRITE_UNICODE_RANGE kEmojiRanges[] = {
                {0x231Au, 0x231Bu},
                {0x23E9u, 0x23FAu},
                {0x2600u, 0x27BFu},
                {0x2B50u, 0x2B55u},
                {0x1F000u, 0x1FAFFu},
            };
            static constexpr DWRITE_UNICODE_RANGE kBmpRange[1] = {
                {0x0000u, 0xFFFFu},
            };

            auto build_chain = [&](bool include_body_before_emoji, ComPtr<IDWriteFontFallback>& out_fb) {
                ComPtr<IDWriteFontFallbackBuilder> fb_builder;
                if (FAILED(factory2->CreateFontFallbackBuilder(fb_builder.put())) || !fb_builder) {
                    return;
                }
                if (include_body_before_emoji && has_private_body && private_collection) {
                    const wchar_t* body_ptr = body_family_name.c_str();
                    (void)fb_builder->AddMapping(
                        kBmpRange,
                        1u,
                        &body_ptr,
                        1u,
                        private_collection.get(),
                        nullptr,
                        nullptr,
                        1.0f
                    );
                }
                if (has_private_emoji && private_collection) {
                    const wchar_t* emoji_ptr = emoji_family_name.c_str();
                    (void)fb_builder->AddMapping(
                        kEmojiRanges,
                        static_cast<UINT32>(sizeof(kEmojiRanges) / sizeof(kEmojiRanges[0])),
                        &emoji_ptr,
                        1u,
                        private_collection.get(),
                        nullptr,
                        nullptr,
                        1.0f
                    );
                }
                if (sys_fallback) {
                    (void)fb_builder->AddMappings(sys_fallback.get());
                }
                (void)fb_builder->CreateFontFallback(out_fb.put());
            };

            build_chain(false, body_fallback);
            build_chain(true, mono_fallback);
        }
    }

    bool initialize(const std::filesystem::path& explicit_fonts_dir, std::string& out_error) {
        out_error.clear();
        if (factory) {
            return true;
        }

        HRESULT hr = ::DWriteCreateFactory(
            DWRITE_FACTORY_TYPE_SHARED,
            __uuidof(IDWriteFactory),
            reinterpret_cast<IUnknown**>(factory.put())
        );
        if (FAILED(hr) || !factory) {
            hr = ::DWriteCreateFactory(
                DWRITE_FACTORY_TYPE_ISOLATED,
                __uuidof(IDWriteFactory),
                reinterpret_cast<IUnknown**>(factory.put())
            );
        }
        if (FAILED(hr) || !factory) {
            out_error = format_hresult("DWriteCreateFactory", hr);
            return false;
        }

        wchar_t loc_buf[LOCALE_NAME_MAX_LENGTH]{};
        if (::GetUserDefaultLocaleName(loc_buf, LOCALE_NAME_MAX_LENGTH) > 0) {
            locale_name = loc_buf;
        } else {
            locale_name.clear();
        }

        load_private_bundled_fonts(explicit_fonts_dir);
        return true;
    }

    FormatEntry* get_or_create_format(
        const TextStyleSpec& style,
        float font_px,
        std::string& out_error
    ) {
        const int32_t px_eighths = quantized_text_font_eighths(font_px);
        const float quant_px = static_cast<float>(px_eighths) * 0.125f;

        // Body and Heading both resolve to bundled Open Sans; normalize cache role so identical
        // Open Sans weight/style/size formats are shared without duplicate COM objects.
        const TextFontRole norm_role = style.role == TextFontRole::Heading ? TextFontRole::Body : style.role;
        const FormatKey key{norm_role, style.weight, style.style, px_eighths};

        for (size_t i = 0; i < format_cache.size(); ++i) {
            if (format_cache[i].key == key) {
                if (i + 1u < format_cache.size()) {
                    FormatEntry hit = std::move(format_cache[i]);
                    format_cache.erase(format_cache.begin() + static_cast<std::ptrdiff_t>(i));
                    format_cache.push_back(std::move(hit));
                }
                return &format_cache.back();
            }
        }

        const bool monospace = norm_role != TextFontRole::Body;
        const wchar_t* system_mono = norm_role == TextFontRole::SystemMonospace
            ? stock_mono_family(*factory.get()) : nullptr;
        const bool use_private = !system_mono && (monospace ? has_private_mono : has_private_body);
        const wchar_t* family_name = system_mono ? system_mono
            : (monospace ? mono_family_name : body_family_name).c_str();
        IDWriteFontCollection* col = use_private ? private_collection.get() : nullptr;

        ComPtr<IDWriteTextFormat> fmt;
        HRESULT hr = factory->CreateTextFormat(
            family_name,
            col,
            to_dwrite_weight(style.weight),
            to_dwrite_style(style.style),
            DWRITE_FONT_STRETCH_NORMAL,
            quant_px,
            locale_name.c_str(),
            fmt.put()
        );
        if ((FAILED(hr) || !fmt) && col != nullptr) {
            // Graceful fallback to Windows system font if a specific private style fails.
            const wchar_t* sys_name = monospace ? L"Consolas" : L"Segoe UI";
            hr = factory->CreateTextFormat(
                sys_name,
                nullptr,
                to_dwrite_weight(style.weight),
                to_dwrite_style(style.style),
                DWRITE_FONT_STRETCH_NORMAL,
                quant_px,
                locale_name.c_str(),
                fmt.put()
            );
        }
        if (FAILED(hr) || !fmt) {
            out_error = format_hresult("IDWriteFactory::CreateTextFormat", hr);
            return nullptr;
        }

        (void)fmt->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        (void)fmt->SetReadingDirection(DWRITE_READING_DIRECTION_LEFT_TO_RIGHT);
        (void)fmt->SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
        (void)fmt->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR);

        // Attach our explicit private + Noto Emoji + Windows system fallback chain.
        IDWriteFontFallback* fb = system_mono ? nullptr
            : (monospace ? mono_fallback : body_fallback).get();
        if (fb != nullptr) {
            ComPtr<IDWriteTextFormat1> fmt1;
            if (SUCCEEDED(fmt->QueryInterface(__uuidof(IDWriteTextFormat1), reinterpret_cast<void**>(fmt1.put())))
                && fmt1) {
                (void)fmt1->SetFontFallback(fb);
            }
        }

        // Measure reference line metrics ("Ag") and ellipsis width ("...") once per format.
        float ref_baseline = quant_px * 1.07f;
        float ref_line_height = quant_px * 1.36f;
        {
            static constexpr wchar_t kRefSample[] = L"Ag";
            ComPtr<IDWriteTextLayout> ref_layout;
            if (SUCCEEDED(factory->CreateTextLayout(
                    kRefSample, 2u, fmt.get(), kUnconstrainedLayoutExtent, kUnconstrainedLayoutExtent, ref_layout.put()))
                && ref_layout) {
                DWRITE_LINE_METRICS lm{};
                UINT32 lc = 0u;
                if (SUCCEEDED(ref_layout->GetLineMetrics(&lm, 1u, &lc)) && lc > 0u) {
                    ref_baseline = lm.baseline;
                    ref_line_height = lm.height;
                }
            }
        }

        float ellipsis_w = quant_px * 0.75f;
        {
            static constexpr wchar_t kDots[] = L"...";
            ComPtr<IDWriteTextLayout> dots_layout;
            if (SUCCEEDED(factory->CreateTextLayout(
                    kDots, 3u, fmt.get(), kUnconstrainedLayoutExtent, kUnconstrainedLayoutExtent, dots_layout.put()))
                && dots_layout) {
                DWRITE_TEXT_METRICS tm{};
                if (SUCCEEDED(dots_layout->GetMetrics(&tm))) {
                    ellipsis_w = std::max(tm.width, tm.widthIncludingTrailingWhitespace);
                }
            }
        }

        if (format_cache.size() >= kMaxCachedFormats) {
            format_cache.erase(format_cache.begin());
        }

        FormatEntry entry{};
        entry.key = key;
        entry.format = std::move(fmt);
        entry.ref_baseline = ref_baseline;
        entry.ref_line_height = ref_line_height;
        entry.ellipsis_width = ellipsis_w;
        format_cache.push_back(std::move(entry));
        return &format_cache.back();
    }

    struct BuiltLayout {
        ComPtr<IDWriteTextLayout> layout;
        std::wstring utf16;
        float measured_width = 0.0f;
        float line_height = 0.0f;
        float line_baseline = 0.0f;
        float ref_baseline = 0.0f;
        float ref_line_height = 0.0f;
        bool clipped = false;
        bool had_invalid_utf8 = false;
        bool empty = false;
    };

    bool query_layout_metrics(
        IDWriteTextLayout* layout,
        const FormatEntry& fmt,
        float& out_width,
        float& out_height,
        float& out_baseline,
        std::string& out_error
    ) const {
        DWRITE_TEXT_METRICS tm{};
        const HRESULT hr = layout->GetMetrics(&tm);
        if (FAILED(hr)) {
            out_error = format_hresult("IDWriteTextLayout::GetMetrics", hr);
            return false;
        }
        out_width = std::max(tm.width, tm.widthIncludingTrailingWhitespace);
        out_height = std::max(tm.height, fmt.ref_line_height);
        out_baseline = fmt.ref_baseline;

        DWRITE_LINE_METRICS lm{};
        UINT32 lc = 0u;
        const HRESULT lhr = layout->GetLineMetrics(&lm, 1u, &lc);
        if (SUCCEEDED(lhr) && lc > 0u) {
            out_height = lm.height;
            out_baseline = lm.baseline;
        } else if (lhr == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER) && lc > 0u) {
            std::vector<DWRITE_LINE_METRICS> lines(lc);
            if (SUCCEEDED(layout->GetLineMetrics(lines.data(), lc, &lc)) && lc > 0u) {
                out_height = lines[0].height;
                out_baseline = lines[0].baseline;
            }
        }
        return true;
    }

    static constexpr wchar_t kEllipsisCharacter = L'\u2026';

    static Utf8ToUtf16Result decode_text_tail(std::string_view text, size_t max_units) {
        // UTF-8 uses at most three bytes per UTF-16 unit. Decode a bounded suffix
        // so the usual input limit cannot discard the end before width clipping.
        auto tail = text;
        if (tail.size() > 3u * max_units) {
            tail.remove_prefix(tail.size() - 3u * max_units);
            while (!tail.empty() && (static_cast<unsigned char>(tail.front()) & 0xC0u) == 0x80u) {
                tail.remove_prefix(1u);
            }
        }
        auto decoded = decode_utf8_to_utf16_checked(tail, true, tail.size());
        auto& units = decoded.utf16;
        if (tail.size() == text.size() && units.size() <= max_units) return decoded;
        size_t cut = units.size() >= max_units ? units.size() - max_units + 1u : 0u;
        while (cut < units.size() && (is_utf16_low_surrogate(units[cut])
            || is_cluster_extending_codepoint(peek_utf16_codepoint(units, cut)))) ++cut;
        units.erase(0u, cut);
        units.insert(units.begin(), kEllipsisCharacter);
        decoded.truncated = true;
        return decoded;
    }

    bool build_clipped_layout(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float max_width,
        BuiltLayout& out,
        std::string& out_error
    ) {
        out = BuiltLayout{};
        out_error.clear();

        if (!factory) {
            out_error = "TextShaper is not initialized.";
            return false;
        }
        if (utf8_text.empty() || !std::isfinite(font_px) || font_px < kMinTextFontPx) {
            out.empty = true;
            return true;
        }

        const size_t max_u16 = (style.ellipsis == TextEllipsisMode::HardClip || style.ellipsis == TextEllipsisMode::None)
            ? 2048u
            : 512u;
        const bool keep_suffix = style.ellipsis == TextEllipsisMode::Start;
        const bool css_end = style.ellipsis == TextEllipsisMode::CssEnd;
        const bool use_single_ellipsis = keep_suffix || css_end;
        auto decoded = keep_suffix && utf8_text.size() > max_u16
            ? decode_text_tail(utf8_text, max_u16)
            : decode_utf8_to_utf16_checked(utf8_text, true, max_u16);
        if (css_end && decoded.truncated) {
            // The bounded UTF-16 decoder appends three periods; use the same sign
            // as width-based CSS clipping when its input limit is what cut the text.
            decoded.utf16.resize(decoded.utf16.size() - 3u);
            decoded.utf16.push_back(kEllipsisCharacter);
        }
        out.had_invalid_utf8 = decoded.had_invalid_utf8;
        if (decoded.utf16.empty()) {
            out.empty = true;
            return true;
        }

        FormatEntry* fmt = get_or_create_format(style, font_px, out_error);
        if (fmt == nullptr) {
            return false;
        }
        out.ref_baseline = fmt->ref_baseline;
        out.ref_line_height = fmt->ref_line_height;

        ComPtr<IDWriteTextLayout> full_layout;
        HRESULT hr = factory->CreateTextLayout(
            decoded.utf16.data(),
            static_cast<UINT32>(decoded.utf16.size()),
            fmt->format.get(),
            kUnconstrainedLayoutExtent,
            kUnconstrainedLayoutExtent,
            full_layout.put()
        );
        if (FAILED(hr) || !full_layout) {
            out_error = format_hresult("IDWriteFactory::CreateTextLayout", hr);
            return false;
        }

        float full_w = 0.0f;
        float full_h = 0.0f;
        float full_base = 0.0f;
        if (!query_layout_metrics(full_layout.get(), *fmt, full_w, full_h, full_base, out_error)) {
            return false;
        }

        const bool want_ellipsis = (max_width > 0.0f)
            && std::isfinite(max_width)
            && has_text_ellipsis(style.ellipsis);
        if (!want_ellipsis || full_w <= max_width) {
            out.layout = std::move(full_layout);
            out.utf16 = decoded.utf16;
            out.measured_width = full_w;
            out.line_height = full_h;
            out.line_baseline = full_base;
            out.clipped = decoded.truncated || (style.ellipsis == TextEllipsisMode::HardClip && max_width > 0.0f && full_w > max_width);
            return true;
        }

        if (use_single_ellipsis && fmt->single_ellipsis_width < 0.0f) {
            ComPtr<IDWriteTextLayout> dots;
            hr = factory->CreateTextLayout(&kEllipsisCharacter, 1u, fmt->format.get(),
                kUnconstrainedLayoutExtent, kUnconstrainedLayoutExtent, dots.put());
            if (FAILED(hr) || !dots) {
                out_error = format_hresult("IDWriteFactory::CreateTextLayout(ellipsis)", hr);
                return false;
            }
            DWRITE_TEXT_METRICS metrics{};
            hr = dots->GetMetrics(&metrics);
            if (FAILED(hr)) {
                out_error = format_hresult("IDWriteTextLayout::GetMetrics", hr);
                return false;
            }
            fmt->single_ellipsis_width = metrics.widthIncludingTrailingWhitespace;
        }
        const float dots_w = use_single_ellipsis ? fmt->single_ellipsis_width : fmt->ellipsis_width;
        if (dots_w > max_width) {
            out.clipped = true;
            out.empty = true;
            return true;
        }

        UINT32 cluster_count = 0u;
        hr = full_layout->GetClusterMetrics(nullptr, 0u, &cluster_count);
        if (FAILED(hr) && hr != HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)) {
            out_error = format_hresult("IDWriteTextLayout::GetClusterMetrics(count)", hr);
            return false;
        }
        scratch_clusters.resize(cluster_count);
        if (cluster_count > 0u) {
            UINT32 actual = 0u;
            hr = full_layout->GetClusterMetrics(scratch_clusters.data(), cluster_count, &actual);
            if (FAILED(hr)) {
                out_error = format_hresult("IDWriteTextLayout::GetClusterMetrics", hr);
                return false;
            }
            scratch_clusters.resize(actual);
        }

        const float budget_w = std::max(0.0f, max_width - dots_w);
        std::wstring candidate;
        ComPtr<IDWriteTextLayout> clipped_layout;
        float cand_w = 0.0f;
        float cand_h = 0.0f;
        float cand_base = 0.0f;

        if (keep_suffix) {
            // Keep the trailing grapheme clusters and use the CSS ellipsis character.
            float acc_w = 0.0f;
            size_t start_cluster = scratch_clusters.size();
            size_t start_u16 = decoded.utf16.size();

            for (size_t rev = scratch_clusters.size(); rev > 0u; --rev) {
                const size_t idx = rev - 1u;
                const float cw = scratch_clusters[idx].width;
                const size_t clen = static_cast<size_t>(scratch_clusters[idx].length);
                if (acc_w + cw > budget_w + 0.01f) {
                    break;
                }
                acc_w += cw;
                start_u16 = (start_u16 >= clen) ? (start_u16 - clen) : 0u;
                start_cluster = idx;
            }

            auto snap_start_cut = [&](size_t& c_start, size_t& u_start) noexcept {
                while (c_start < scratch_clusters.size() && u_start < decoded.utf16.size()) {
                    const wchar_t w = decoded.utf16[u_start];
                    const uint32_t cp = peek_utf16_codepoint(decoded.utf16, u_start);
                    if (!is_utf16_low_surrogate(w) && !is_cluster_extending_codepoint(cp)) {
                        break;
                    }
                    const size_t clen = static_cast<size_t>(scratch_clusters[c_start].length);
                    u_start = std::min(decoded.utf16.size(), u_start + clen);
                    ++c_start;
                }
                if (u_start < decoded.utf16.size() && is_utf16_low_surrogate(decoded.utf16[u_start])) {
                    ++u_start;
                }
            };
            snap_start_cut(start_cluster, start_u16);

            for (;;) {
                candidate.assign(1u, kEllipsisCharacter);
                if (start_u16 < decoded.utf16.size()) {
                    candidate.append(decoded.utf16.data() + start_u16, decoded.utf16.size() - start_u16);
                }

                hr = factory->CreateTextLayout(
                    candidate.data(),
                    static_cast<UINT32>(candidate.size()),
                    fmt->format.get(),
                    kUnconstrainedLayoutExtent,
                    kUnconstrainedLayoutExtent,
                    clipped_layout.put()
                );
                if (FAILED(hr) || !clipped_layout) {
                    out_error = format_hresult("IDWriteFactory::CreateTextLayout(start-clipped)", hr);
                    return false;
                }
                if (!query_layout_metrics(clipped_layout.get(), *fmt, cand_w, cand_h, cand_base, out_error)) {
                    return false;
                }
                if (cand_w <= max_width + 0.05f || start_cluster >= scratch_clusters.size()) {
                    break;
                }
                const size_t clen = static_cast<size_t>(scratch_clusters[start_cluster].length);
                start_u16 = std::min(decoded.utf16.size(), start_u16 + clen);
                ++start_cluster;
                snap_start_cut(start_cluster, start_u16);
            }
        } else {
            // Clip the end at a shaping cluster boundary.
            float acc_w = 0.0f;
            size_t keep_clusters = 0u;
            size_t keep_u16 = 0u;
            for (size_t i = 0; i < scratch_clusters.size(); ++i) {
                const float cw = scratch_clusters[i].width;
                const size_t clen = static_cast<size_t>(scratch_clusters[i].length);
                if (acc_w + cw > budget_w + 0.01f) {
                    break;
                }
                acc_w += cw;
                keep_u16 = std::min(decoded.utf16.size(), keep_u16 + clen);
                keep_clusters = i + 1u;
            }

            auto snap_end_cut = [&](size_t& clusters_kept, size_t& u16_kept) noexcept {
                while (clusters_kept > 0u && u16_kept < decoded.utf16.size()) {
                    const wchar_t next_w = decoded.utf16[u16_kept];
                    const uint32_t next_cp = peek_utf16_codepoint(decoded.utf16, u16_kept);
                    if (!is_utf16_low_surrogate(next_w) && !is_cluster_extending_codepoint(next_cp)) {
                        break;
                    }
                    --clusters_kept;
                    const size_t clen = static_cast<size_t>(scratch_clusters[clusters_kept].length);
                    u16_kept = (u16_kept >= clen) ? (u16_kept - clen) : 0u;
                }
                if (u16_kept > 0u && is_utf16_high_surrogate(decoded.utf16[u16_kept - 1u])) {
                    --u16_kept;
                }
            };
            snap_end_cut(keep_clusters, keep_u16);

            for (;;) {
                candidate.assign(decoded.utf16.data(), keep_u16);
                if (css_end) candidate.push_back(kEllipsisCharacter);
                else candidate.append(L"...");

                hr = factory->CreateTextLayout(
                    candidate.data(),
                    static_cast<UINT32>(candidate.size()),
                    fmt->format.get(),
                    kUnconstrainedLayoutExtent,
                    kUnconstrainedLayoutExtent,
                    clipped_layout.put()
                );
                if (FAILED(hr) || !clipped_layout) {
                    out_error = format_hresult("IDWriteFactory::CreateTextLayout(clipped)", hr);
                    return false;
                }
                if (!query_layout_metrics(clipped_layout.get(), *fmt, cand_w, cand_h, cand_base, out_error)) {
                    return false;
                }
                if (cand_w <= max_width + 0.05f || keep_clusters == 0u) {
                    break;
                }
                --keep_clusters;
                const size_t clen = static_cast<size_t>(scratch_clusters[keep_clusters].length);
                keep_u16 = (keep_u16 >= clen) ? (keep_u16 - clen) : 0u;
                snap_end_cut(keep_clusters, keep_u16);
            }
        }

        if (cand_w > max_width + 0.05f) {
            out.clipped = true;
            out.empty = true;
            return true;
        }

        out.layout = std::move(clipped_layout);
        out.utf16 = std::move(candidate);
        out.measured_width = cand_w;
        out.line_height = cand_h;
        out.line_baseline = cand_base;
        out.clipped = true;
        return true;
    }

    bool build_unclipped_mapped_layout(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        MappedUtf16& out_mapped,
        ComPtr<IDWriteTextLayout>& out_layout,
        FormatEntry*& out_fmt,
        float& out_baseline_shift_y,
        std::string& out_error
    ) {
        out_error.clear();
        out_layout.reset();
        out_fmt = nullptr;
        out_baseline_shift_y = 0.0f;

        if (!factory) {
            out_error = "TextShaper is not initialized.";
            return false;
        }
        const float safe_px = std::isfinite(font_px) ? std::clamp(font_px, kMinTextFontPx, kMaxTextFontPx) : 12.0f;
        out_fmt = get_or_create_format(style, safe_px, out_error);
        if (out_fmt == nullptr) {
            return false;
        }
        out_mapped = decode_utf8_to_utf16_mapped(utf8_text, true, 2048u);

        const HRESULT hr = factory->CreateTextLayout(
            out_mapped.utf16.data(),
            static_cast<UINT32>(out_mapped.utf16.size()),
            out_fmt->format.get(),
            kUnconstrainedLayoutExtent,
            kUnconstrainedLayoutExtent,
            out_layout.put()
        );
        if (FAILED(hr) || !out_layout) {
            out_error = format_hresult("IDWriteFactory::CreateTextLayout(hittest)", hr);
            return false;
        }

        float w = 0.0f, h = 0.0f, base = out_fmt->ref_baseline;
        if (!query_layout_metrics(out_layout.get(), *out_fmt, w, h, base, out_error)) {
            return false;
        }
        const float max_shift = safe_px * 0.5f;
        out_baseline_shift_y = std::clamp(out_fmt->ref_baseline - base, -max_shift, max_shift);
        return true;
    }

    bool hit_test_point(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float point_x,
        TextHitTestResult& out_hit,
        std::string& out_error
    ) {
        out_hit = TextHitTestResult{};
        if (!std::isfinite(point_x)) point_x = 0.0f;

        MappedUtf16 mapped;
        ComPtr<IDWriteTextLayout> layout;
        FormatEntry* fmt = nullptr;
        float shift_y = 0.0f;
        if (!build_unclipped_mapped_layout(utf8_text, style, font_px, mapped, layout, fmt, shift_y, out_error)) {
            return false;
        }
        if (mapped.utf16.empty()) {
            return true;
        }

        BOOL is_trailing = FALSE;
        BOOL is_inside = FALSE;
        DWRITE_HIT_TEST_METRICS htm{};
        const HRESULT hr = layout->HitTestPoint(point_x, fmt->ref_baseline * 0.5f, &is_trailing, &is_inside, &htm);
        if (FAILED(hr)) {
            out_error = format_hresult("IDWriteTextLayout::HitTestPoint", hr);
            return false;
        }

        const size_t u16_len = mapped.utf16.size();
        const size_t raw_u16 = is_trailing ? (static_cast<size_t>(htm.textPosition) + static_cast<size_t>(htm.length))
                                           : static_cast<size_t>(htm.textPosition);
        const size_t clamped_u16 = std::min(raw_u16, u16_len);
        out_hit.utf8_byte_offset = mapped.u16_to_u8[clamped_u16];
        out_hit.is_trailing = (is_trailing != FALSE);
        out_hit.is_inside = (is_inside != FALSE);
        out_hit.is_rtl = ((htm.bidiLevel & 1u) != 0u);

        FLOAT cx = 0.0f;
        FLOAT cy = 0.0f;
        DWRITE_HIT_TEST_METRICS pos_htm{};
        if (SUCCEEDED(layout->HitTestTextPosition(htm.textPosition, is_trailing, &cx, &cy, &pos_htm))) {
            out_hit.caret_x = cx;
        } else {
            out_hit.caret_x = is_trailing ? (htm.left + htm.width) : htm.left;
        }
        return true;
    }

    bool caret_position_for_byte(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        size_t utf8_byte_offset,
        TextCaretMetrics& out_caret,
        std::string& out_error
    ) {
        out_caret = TextCaretMetrics{};

        MappedUtf16 mapped;
        ComPtr<IDWriteTextLayout> layout;
        FormatEntry* fmt = nullptr;
        float shift_y = 0.0f;
        if (!build_unclipped_mapped_layout(utf8_text, style, font_px, mapped, layout, fmt, shift_y, out_error)) {
            return false;
        }

        out_caret.top = 0.0f;
        out_caret.height = fmt->ref_line_height;
        out_caret.baseline = fmt->ref_baseline;
        if (mapped.utf16.empty()) {
            out_caret.snapped_utf8_offset = 0u;
            out_caret.x = 0.0f;
            return true;
        }

        const size_t clamped_byte = std::min(utf8_byte_offset, utf8_text.size());
        auto it = std::lower_bound(mapped.u16_to_u8.begin(), mapped.u16_to_u8.end(), clamped_byte);
        const size_t u16_pos = (it == mapped.u16_to_u8.end())
            ? mapped.utf16.size()
            : static_cast<size_t>(it - mapped.u16_to_u8.begin());

        out_caret.snapped_utf8_offset = mapped.u16_to_u8[std::min(u16_pos, mapped.utf16.size())];

        FLOAT cx = 0.0f;
        FLOAT cy = 0.0f;
        DWRITE_HIT_TEST_METRICS htm{};
        const HRESULT hr = layout->HitTestTextPosition(
            static_cast<UINT32>(std::min(u16_pos, mapped.utf16.size())),
            FALSE,
            &cx,
            &cy,
            &htm
        );
        if (FAILED(hr)) {
            out_error = format_hresult("IDWriteTextLayout::HitTestTextPosition", hr);
            return false;
        }
        out_caret.x = cx;
        out_caret.top = std::max(0.0f, htm.top + shift_y);
        out_caret.height = std::max(htm.height, fmt->ref_line_height);
        out_caret.is_rtl = ((htm.bidiLevel & 1u) != 0u);
        return true;
    }

    bool selection_rects_for_range(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        size_t start_byte,
        size_t end_byte,
        std::vector<TextSelectionRect>& out_rects,
        std::string& out_error
    ) {
        out_rects.clear();
        if (start_byte == end_byte || utf8_text.empty()) {
            return true;
        }

        MappedUtf16 mapped;
        ComPtr<IDWriteTextLayout> layout;
        FormatEntry* fmt = nullptr;
        float shift_y = 0.0f;
        if (!build_unclipped_mapped_layout(utf8_text, style, font_px, mapped, layout, fmt, shift_y, out_error)) {
            return false;
        }
        if (mapped.utf16.empty()) {
            return true;
        }

        const size_t lo_b = std::min(std::min(start_byte, end_byte), utf8_text.size());
        const size_t hi_b = std::min(std::max(start_byte, end_byte), utf8_text.size());
        auto it_lo = std::lower_bound(mapped.u16_to_u8.begin(), mapped.u16_to_u8.end(), lo_b);
        auto it_hi = std::lower_bound(mapped.u16_to_u8.begin(), mapped.u16_to_u8.end(), hi_b);
        const size_t u16_lo = (it_lo == mapped.u16_to_u8.end())
            ? mapped.utf16.size()
            : static_cast<size_t>(it_lo - mapped.u16_to_u8.begin());
        const size_t u16_hi = (it_hi == mapped.u16_to_u8.end())
            ? mapped.utf16.size()
            : static_cast<size_t>(it_hi - mapped.u16_to_u8.begin());
        if (u16_hi <= u16_lo) {
            return true;
        }

        UINT32 needed = 0u;
        HRESULT hr = layout->HitTestTextRange(
            static_cast<UINT32>(u16_lo),
            static_cast<UINT32>(u16_hi - u16_lo),
            0.0f,
            0.0f,
            nullptr,
            0u,
            &needed
        );
        if (FAILED(hr) && hr != HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)) {
            out_error = format_hresult("IDWriteTextLayout::HitTestTextRange(count)", hr);
            return false;
        }
        if (needed == 0u) {
            return true;
        }
        const UINT32 capped = std::min<UINT32>(needed, 64u);
        std::vector<DWRITE_HIT_TEST_METRICS> hits(capped);
        UINT32 actual = 0u;
        hr = layout->HitTestTextRange(
            static_cast<UINT32>(u16_lo),
            static_cast<UINT32>(u16_hi - u16_lo),
            0.0f,
            0.0f,
            hits.data(),
            capped,
            &actual
        );
        if (FAILED(hr) && hr != HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)) {
            out_error = format_hresult("IDWriteTextLayout::HitTestTextRange", hr);
            return false;
        }
        const UINT32 count = std::min(actual, capped);
        out_rects.reserve(count);
        for (UINT32 i = 0u; i < count; ++i) {
            const auto& h = hits[i];
            if (h.width <= 0.0f || h.height <= 0.0f) continue;
            TextSelectionRect r{};
            r.x0 = h.left;
            r.y0 = std::max(0.0f, h.top + shift_y);
            r.x1 = h.left + h.width;
            r.y1 = r.y0 + std::max(h.height, fmt->ref_line_height);
            out_rects.push_back(r);
        }
        return true;
    }

    bool shape_and_rasterize(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float max_width,
        uint32_t max_raster_width,
        uint32_t max_raster_height,
        ShapedTextBitmap& out_bitmap,
        std::string& out_error,
        bool has_visible_window,
        float visible_x0,
        float visible_x1,
        bool collect_subpixels
    ) {
        out_bitmap = ShapedTextBitmap{};
        out_error.clear();

        BuiltLayout built;
        if (!build_clipped_layout(utf8_text, style, font_px, max_width, built, out_error)) {
            return false;
        }

        out_bitmap.advance_width = built.measured_width;
        out_bitmap.line_height = built.ref_line_height;
        out_bitmap.baseline = built.ref_baseline;
        out_bitmap.clipped = built.clipped;
        out_bitmap.had_invalid_utf8 = built.had_invalid_utf8;
        if (built.empty || !built.layout) {
            return true;
        }

        scratch_runs.clear();
        CoverageCollectorRenderer collector(factory.get(), scratch_runs);
        const HRESULT draw_hr = built.layout->Draw(nullptr, &collector, 0.0f, 0.0f);
        if (FAILED(draw_hr)) {
            scratch_runs.clear();
            out_error = format_hresult("IDWriteTextLayout::Draw", draw_hr);
            return false;
        }

        if (scratch_runs.empty()) {
            return true;
        }

        LONG min_x = std::numeric_limits<LONG>::max();
        LONG min_y = std::numeric_limits<LONG>::max();
        LONG max_x = std::numeric_limits<LONG>::min();
        LONG max_y = std::numeric_limits<LONG>::min();
        for (const auto& r : scratch_runs) {
            min_x = std::min(min_x, r.bounds.left);
            min_y = std::min(min_y, r.bounds.top);
            max_x = std::max(max_x, r.bounds.right);
            max_y = std::max(max_y, r.bounds.bottom);
        }

        if (has_visible_window && std::isfinite(visible_x0) && std::isfinite(visible_x1) && visible_x1 > visible_x0) {
            const LONG win_l = static_cast<LONG>(std::floor(visible_x0)) - 2;
            const LONG win_r = static_cast<LONG>(std::ceil(visible_x1)) + 2;
            min_x = std::max(min_x, win_l);
            max_x = std::min(max_x, win_r);
        } else if (max_width > 0.0f && std::isfinite(max_width)) {
            // Tight guard when max_width is constrained (allow small natural AA overhang).
            const LONG hard_right = static_cast<LONG>(std::ceil(max_width)) + 2;
            max_x = std::min(max_x, hard_right);
        }

        const uint32_t cap_w = std::max(1u, max_raster_width);
        const uint32_t cap_h = std::max(1u, max_raster_height);
        if (max_x <= min_x || max_y <= min_y) {
            scratch_runs.clear();
            return true;
        }

        const uint32_t tile_w = std::min<uint32_t>(static_cast<uint32_t>(max_x - min_x), cap_w);
        const uint32_t tile_h = std::min<uint32_t>(static_cast<uint32_t>(max_y - min_y), cap_h);
        const size_t tile_bytes = static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h);

        out_bitmap.coverage.assign(tile_bytes, 0u);
        if (collect_subpixels) out_bitmap.subpixel_coverage.assign(tile_bytes * 3u, 0u);
        out_bitmap.width = tile_w;
        out_bitmap.height = tile_h;

        // Align fallback script baselines to the primary Open Sans reference baseline so mixed
        // CJK/BiDi/Emoji/Latin rows stay vertically aligned with neighboring English labels.
        const float max_shift = font_px * 0.5f;
        const float baseline_shift_y = std::clamp(built.ref_baseline - built.line_baseline, -max_shift, max_shift);
        out_bitmap.offset_x = static_cast<float>(min_x);
        out_bitmap.offset_y = std::floor(static_cast<float>(min_y) + baseline_shift_y + 0.5f);

        const auto combine_coverage = [](uint8_t& dst, uint8_t coverage) {
            if (dst == 0u || coverage == 255u) {
                dst = coverage;
            } else if (coverage != 0u) {
                const uint32_t inv = 255u - static_cast<uint32_t>(dst);
                dst = static_cast<uint8_t>(static_cast<uint32_t>(dst) + (static_cast<uint32_t>(coverage) * inv + 127u) / 255u);
            }
        };
        for (const auto& run : scratch_runs) {
            const LONG dst_x0 = std::max<LONG>(run.bounds.left, min_x);
            const LONG dst_y0 = std::max<LONG>(run.bounds.top, min_y);
            const LONG dst_x1 = std::min<LONG>(run.bounds.right, min_x + static_cast<LONG>(tile_w));
            const LONG dst_y1 = std::min<LONG>(run.bounds.bottom, min_y + static_cast<LONG>(tile_h));
            if (dst_x1 <= dst_x0 || dst_y1 <= dst_y0) {
                continue;
            }

            // Rasterize ONLY the clipped intersection rect so long scrolled strings never allocate
            // huge intermediate alpha buffers.
            const RECT sub_rect{dst_x0, dst_y0, dst_x1, dst_y1};
            const LONG rw = sub_rect.right - sub_rect.left;
            const LONG rh = sub_rect.bottom - sub_rect.top;
            const uint32_t channels = (run.texture_type == DWRITE_TEXTURE_CLEARTYPE_3x1) ? 3u : 1u;
            const uint64_t need_bytes64 = static_cast<uint64_t>(rw) * static_cast<uint64_t>(rh) * channels;
            if (need_bytes64 == 0u || need_bytes64 > kMaxScratchBytes
                || need_bytes64 > static_cast<uint64_t>(std::numeric_limits<UINT32>::max())) {
                continue;
            }

            scratch_alpha.resize(static_cast<size_t>(need_bytes64));
            const HRESULT tex_hr = run.analysis->CreateAlphaTexture(
                run.texture_type,
                &sub_rect,
                scratch_alpha.data(),
                static_cast<UINT32>(need_bytes64)
            );
            if (FAILED(tex_hr)) {
                scratch_runs.clear();
                out_bitmap = ShapedTextBitmap{};
                out_error = format_hresult("IDWriteGlyphRunAnalysis::CreateAlphaTexture", tex_hr);
                return false;
            }

            for (LONG ly = dst_y0; ly < dst_y1; ++ly) {
                const size_t sy = static_cast<size_t>(ly - sub_rect.top);
                const size_t ty = static_cast<size_t>(ly - min_y);
                const uint8_t* src_row = scratch_alpha.data() + sy * static_cast<size_t>(rw) * channels;
                uint8_t* dst_row = out_bitmap.coverage.data() + ty * tile_w;
                uint8_t* lcd_row = collect_subpixels ? out_bitmap.subpixel_coverage.data() + ty * tile_w * 3u : nullptr;
                for (LONG lx = dst_x0; lx < dst_x1; ++lx) {
                    const size_t sx = static_cast<size_t>(lx - sub_rect.left) * channels;
                    const size_t tx = static_cast<size_t>(lx - min_x);
                    const uint8_t left = src_row[sx];
                    const uint8_t center = channels == 3u ? src_row[sx + 1u] : left;
                    const uint8_t right = channels == 3u ? src_row[sx + 2u] : left;
                    const uint8_t gray = static_cast<uint8_t>((static_cast<uint32_t>(left) + center + right + 1u) / 3u);
                    combine_coverage(dst_row[tx], gray);
                    if (lcd_row) {
                        combine_coverage(lcd_row[tx * 3u], left);
                        combine_coverage(lcd_row[tx * 3u + 1u], center);
                        combine_coverage(lcd_row[tx * 3u + 2u], right);
                    }
                }
            }
        }

        scratch_runs.clear();
        if (scratch_alpha.capacity() > 512u * 1024u) {
            scratch_alpha.clear();
            scratch_alpha.shrink_to_fit();
        }
        return true;
    }
#else
    std::string bundled_warning;
    bool has_private_body = false;

    void shutdown() noexcept {}
    bool initialize(const std::filesystem::path&, std::string& out_error) {
        out_error = "DirectWrite text shaping is only available on Windows.";
        return false;
    }
#endif
};

TextShaper::TextShaper() : impl_(std::make_unique<Impl>()) {}
TextShaper::~TextShaper() noexcept = default;
TextShaper::TextShaper(TextShaper&&) noexcept = default;
TextShaper& TextShaper::operator=(TextShaper&&) noexcept = default;

bool TextShaper::initialize(const std::filesystem::path& fonts_dir, std::string& out_error) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->initialize(fonts_dir, out_error);
}

bool TextShaper::initialize(std::string& out_error) {
    return initialize(std::filesystem::path{}, out_error);
}

void TextShaper::shutdown() noexcept {
    if (impl_) {
        impl_->shutdown();
    }
}

bool TextShaper::is_initialized() const noexcept {
#ifdef _WIN32
    return impl_ && static_cast<bool>(impl_->factory);
#else
    return false;
#endif
}

bool TextShaper::has_bundled_fonts() const noexcept {
    return impl_ && impl_->has_private_body;
}

std::string TextShaper::bundled_font_warning() const {
    return impl_ ? impl_->bundled_warning : std::string{};
}

TextShaper::MaskBlendParams TextShaper::windows_mask_blend_params() const {
#ifdef _WIN32
    if (!impl_ || !impl_->factory) return {};

    // Chromium uses DirectWrite rendering parameters only for a configured primary display.
    DISPLAY_DEVICEW display{};
    display.cb = sizeof(display);
    for (DWORD index = 0; ::EnumDisplayDevicesW(nullptr, index, &display, 0); ++index) {
        if ((display.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) == 0) continue;
        const std::wstring name = std::filesystem::path(display.DeviceName).filename().wstring();
        const std::wstring path = L"SOFTWARE\\Microsoft\\Avalon.Graphics\\" + name;
        HKEY key = nullptr;
        if (::RegOpenKeyExW(HKEY_CURRENT_USER, path.c_str(), 0, KEY_READ, &key) != ERROR_SUCCESS) return {};
        ::RegCloseKey(key);

        ComPtr<IDWriteRenderingParams> params;
        if (FAILED(impl_->factory->CreateRenderingParams(params.put())) || !params) return {};
        const float gamma = std::clamp(params->GetGamma(), 0.0f, 255.0f / 64.0f);
        const float contrast = std::clamp(params->GetEnhancedContrast(), 0.0f, 1.0f);
        return {std::floor(gamma * 64.0f) / 64.0f, std::round(contrast * 255.0f) / 255.0f};
    }
#endif
    return {};
}

TextShaper::SubpixelParams TextShaper::windows_subpixel_params(void* native_monitor) const {
#ifdef _WIN32
    if (!native_monitor || !impl_ || !impl_->factory) return {};
    BOOL smoothing = FALSE;
    UINT smoothing_type = 0;
    if (!::SystemParametersInfoW(SPI_GETFONTSMOOTHING, 0, &smoothing, 0) || !smoothing
        || !::SystemParametersInfoW(SPI_GETFONTSMOOTHINGTYPE, 0, &smoothing_type, 0)
        || smoothing_type != FE_FONTSMOOTHINGCLEARTYPE) return {};

    const auto monitor = static_cast<HMONITOR>(native_monitor);
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    DEVMODEW mode{};
    mode.dmSize = static_cast<WORD>(sizeof(mode));
    if (!::GetMonitorInfoW(monitor, reinterpret_cast<MONITORINFO*>(&info))
        || !::EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode)
        || ((mode.dmFields & DM_DISPLAYORIENTATION) != 0u && mode.dmDisplayOrientation != DMDO_DEFAULT)) return {};

    ComPtr<IDWriteRenderingParams> params;
    if (FAILED(impl_->factory->CreateMonitorRenderingParams(monitor, params.put())) || !params) return {};
    const auto geometry = params->GetPixelGeometry();
    if (geometry != DWRITE_PIXEL_GEOMETRY_RGB && geometry != DWRITE_PIXEL_GEOMETRY_BGR) return {};
    const auto level = std::lround(std::clamp(params->GetClearTypeLevel(), 0.0f, 1.0f) * 255.0f);
    return {static_cast<uint8_t>(level), geometry == DWRITE_PIXEL_GEOMETRY_BGR};
#else
    (void)native_monitor;
    return {};
#endif
}

TextParagraphLayout TextShaper::layout_paragraph(
    std::string_view text, float font_px, float available_width, size_t max_paragraph_bytes, TextWeight weight
) {
    if (text.size() > max_paragraph_bytes) {
        text = text.substr(0, utf8_snap_to_boundary(text, max_paragraph_bytes));
    }
    constexpr std::string_view whitespace = " \t\r\n\f";
    const size_t start = text.find_first_not_of(whitespace);
    if (start == std::string_view::npos) return {};
    text = text.substr(start, text.find_last_not_of(whitespace) - start + 1u);

    const auto single_line = [&] { return TextParagraphLayout{available_width, {text}}; };
#ifdef _WIN32
    if (!is_initialized()) return single_line();
    const auto mapped = decode_utf8_to_utf16_mapped(text, true, text.size());
    if (mapped.utf16.empty()) return {};

    std::string error;
    const auto* fmt = impl_->get_or_create_format({.weight = weight}, font_px, error);
    ComPtr<IDWriteTextLayout> layout;
    float min_width = 0.0f;
    if (!fmt || FAILED(impl_->factory->CreateTextLayout(
            mapped.utf16.data(), static_cast<UINT32>(mapped.utf16.size()), fmt->format.get(),
            available_width, kUnconstrainedLayoutExtent, layout.put()))
        || !layout
        || FAILED(layout->SetWordWrapping(DWRITE_WORD_WRAPPING_WHOLE_WORD))
        || FAILED(layout->DetermineMinWidth(&min_width))) return single_line();

    const float width = std::max(available_width, min_width);
    if (width > available_width && FAILED(layout->SetMaxWidth(width))) return single_line();
    DWRITE_TEXT_METRICS size{};
    if (FAILED(layout->GetMetrics(&size)) || size.lineCount <= 1u) return single_line();

    std::vector<DWRITE_LINE_METRICS> metrics(size.lineCount);
    UINT32 count = 0u;
    if (FAILED(layout->GetLineMetrics(metrics.data(), size.lineCount, &count))) return single_line();
    TextParagraphLayout result{width, {}};
    result.lines.reserve(count);
    size_t offset = 0u;
    for (UINT32 i = 0; i < count; ++i) {
        const auto& line = metrics[i];
        const size_t first = mapped.u16_to_u8[offset];
        const size_t last = mapped.u16_to_u8[offset + line.length - line.trailingWhitespaceLength];
        result.lines.push_back(text.substr(first, last - first));
        offset += line.length;
    }
    return result;
#else
    (void)font_px;
    (void)weight;
    return single_line();
#endif
}

bool TextShaper::measure_and_clip(
    std::string_view utf8_text,
    const TextStyleSpec& style,
    float font_px,
    float max_width,
    TextMeasureResult& out_result,
    std::string& out_error,
    const FontAtlas* fallback_on_error
) {
    out_result = TextMeasureResult{};
    out_error.clear();

    if (utf8_text.empty() || !std::isfinite(font_px) || font_px < kMinTextFontPx) {
        return true;
    }

#ifdef _WIN32
    if (!is_initialized()) {
        if (!initialize(out_error)) {
            if (fallback_on_error != nullptr) {
                const float scale = (fallback_on_error->base_px > 0.0f)
                    ? (font_px / fallback_on_error->base_px)
                    : 1.0f;
                out_result.height = fallback_on_error->line_height * scale;
                out_result.baseline = fallback_on_error->ascent * scale;
                if (max_width > 0.0f && has_text_ellipsis(style.ellipsis)) {
                    out_result.display_utf8 = fallback_on_error->ellipsize(
                        utf8_text, font_px, max_width, style.ellipsis == TextEllipsisMode::Start);
                    out_result.clipped = out_result.display_utf8 != utf8_text;
                } else {
                    out_result.display_utf8.assign(utf8_text);
                }
                out_result.width = fallback_on_error->measure_width(out_result.display_utf8, font_px);
                return true;
            }
            return false;
        }
    }

    Impl::BuiltLayout built;
    if (!impl_->build_clipped_layout(utf8_text, style, font_px, max_width, built, out_error)) {
        return false;
    }
    out_result.width = built.measured_width;
    out_result.height = built.line_height;
    out_result.baseline = built.line_baseline;
    out_result.clipped = built.clipped;
    out_result.had_invalid_utf8 = built.had_invalid_utf8;
    if (!built.empty && !built.utf16.empty()) {
        out_result.display_utf8 = encode_utf16_to_utf8(built.utf16);
    }
    return true;
#else
    (void)style;
    (void)max_width;
    (void)fallback_on_error;
    out_error = "DirectWrite text shaping is only available on Windows.";
    return false;
#endif
}

bool TextShaper::measure_and_clip(
    std::string_view utf8_text,
    float font_px,
    float max_width,
    TextMeasureResult& out_result,
    std::string& out_error,
    const FontAtlas* fallback_on_error
) {
    return measure_and_clip(
        utf8_text,
        TextStyleSpec{},
        font_px,
        max_width,
        out_result,
        out_error,
        fallback_on_error
    );
}

bool TextShaper::hit_test_point(
    std::string_view utf8_text,
    const TextStyleSpec& style,
    float font_px,
    float point_x,
    TextHitTestResult& out_hit,
    std::string& out_error
) {
#ifdef _WIN32
    if (!is_initialized() && !initialize(out_error)) {
        return false;
    }
    return impl_->hit_test_point(utf8_text, style, font_px, point_x, out_hit, out_error);
#else
    (void)utf8_text; (void)style; (void)font_px; (void)point_x;
    out_hit = TextHitTestResult{};
    out_error = "DirectWrite text shaping is only available on Windows.";
    return false;
#endif
}

bool TextShaper::caret_position_for_byte(
    std::string_view utf8_text,
    const TextStyleSpec& style,
    float font_px,
    size_t utf8_byte_offset,
    TextCaretMetrics& out_caret,
    std::string& out_error
) {
#ifdef _WIN32
    if (!is_initialized() && !initialize(out_error)) {
        return false;
    }
    return impl_->caret_position_for_byte(utf8_text, style, font_px, utf8_byte_offset, out_caret, out_error);
#else
    (void)utf8_text; (void)style; (void)font_px; (void)utf8_byte_offset;
    out_caret = TextCaretMetrics{};
    out_error = "DirectWrite text shaping is only available on Windows.";
    return false;
#endif
}

bool TextShaper::selection_rects_for_range(
    std::string_view utf8_text,
    const TextStyleSpec& style,
    float font_px,
    size_t start_byte,
    size_t end_byte,
    std::vector<TextSelectionRect>& out_rects,
    std::string& out_error
) {
#ifdef _WIN32
    if (!is_initialized() && !initialize(out_error)) {
        return false;
    }
    return impl_->selection_rects_for_range(
        utf8_text, style, font_px, start_byte, end_byte, out_rects, out_error
    );
#else
    (void)utf8_text; (void)style; (void)font_px; (void)start_byte; (void)end_byte;
    out_rects.clear();
    out_error = "DirectWrite text shaping is only available on Windows.";
    return false;
#endif
}

bool TextShaper::shape_and_rasterize(
    std::string_view utf8_text,
    const TextStyleSpec& style,
    float font_px,
    float max_width,
    uint32_t max_raster_width,
    uint32_t max_raster_height,
    ShapedTextBitmap& out_bitmap,
    std::string& out_error,
    bool has_visible_window,
    float visible_x0,
    float visible_x1,
    bool collect_subpixels
) {
#ifdef _WIN32
    if (!is_initialized()) {
        if (!initialize(out_error)) {
            return false;
        }
    }
    return impl_->shape_and_rasterize(
        utf8_text,
        style,
        font_px,
        max_width,
        max_raster_width,
        max_raster_height,
        out_bitmap,
        out_error,
        has_visible_window,
        visible_x0,
        visible_x1,
        collect_subpixels
    );
#else
    (void)utf8_text; (void)style; (void)font_px; (void)max_width;
    (void)max_raster_width; (void)max_raster_height;
    (void)has_visible_window; (void)visible_x0; (void)visible_x1;
    (void)collect_subpixels;
    out_bitmap = ShapedTextBitmap{};
    out_error = "DirectWrite text shaping is only available on Windows.";
    return false;
#endif
}

bool TextShaper::shape_and_rasterize(
    std::string_view utf8_text,
    float font_px,
    float max_width,
    uint32_t max_raster_width,
    uint32_t max_raster_height,
    ShapedTextBitmap& out_bitmap,
    std::string& out_error
) {
    return shape_and_rasterize(
        utf8_text,
        TextStyleSpec{},
        font_px,
        max_width,
        max_raster_width,
        max_raster_height,
        out_bitmap,
        out_error,
        false,
        0.0f,
        0.0f
    );
}

bool TextShaper::shape_and_rasterize(
    std::string_view utf8_text,
    float font_px,
    float max_width,
    ShapedTextBitmap& out_bitmap,
    std::string& out_error
) {
    return shape_and_rasterize(
        utf8_text,
        TextStyleSpec{},
        font_px,
        max_width,
        kDefaultMaxRasterWidth,
        kDefaultMaxRasterHeight,
        out_bitmap,
        out_error,
        false,
        0.0f,
        0.0f
    );
}

} // namespace cn::app
