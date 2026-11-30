# Embeds a compiled SPIR-V binary into a 4-byte-aligned C++20 byte array header.
if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED SYMBOL)
    message(FATAL_ERROR "embed_spv.cmake requires INPUT, OUTPUT, and SYMBOL")
endif()

file(READ "${INPUT}" hex_data HEX)
string(LENGTH "${hex_data}" hex_len)
math(EXPR byte_len "${hex_len} / 2")
math(EXPR mod4 "${byte_len} % 4")
if(byte_len EQUAL 0 OR NOT mod4 EQUAL 0)
    message(FATAL_ERROR "SPIR-V binary ${INPUT} has invalid size ${byte_len}")
endif()

string(REGEX REPLACE "([0-9a-fA-F][0-9a-fA-F])" "0x\\1," byte_list "${hex_data}")
string(REGEX REPLACE ",$" "" byte_list "${byte_list}")

file(WRITE "${OUTPUT}"
"#pragma once\n"
"#include <cstddef>\n"
"#include <cstdint>\n\n"
"namespace cn::app::shaders {\n"
"alignas(uint32_t) inline constexpr uint8_t ${SYMBOL}[] = {\n"
"${byte_list}\n"
"};\n"
"inline constexpr size_t ${SYMBOL}_size = sizeof(${SYMBOL});\n"
"} // namespace cn::app::shaders\n"
)
