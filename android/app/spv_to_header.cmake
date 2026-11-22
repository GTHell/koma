# Turn a SPIR-V binary into a C header of 32-bit words.
#
# Invoked by CMake at build time as:
#   cmake -DSPV=<in.spv> -DHDR=<out.h> -DNAME=<shader> -P spv_to_header.cmake
#
# SPIR-V is a sequence of 32-bit little-endian words, so it is emitted as a uint32_t array that
# the Vulkan driver can be handed directly via pCode with no byte swapping or alignment games.

if(NOT EXISTS "${SPV}")
    message(FATAL_ERROR "spv_to_header: missing ${SPV}")
endif()

file(READ "${SPV}" hex HEX)
string(LENGTH "${hex}" hex_len)
math(EXPR word_count "${hex_len} / 8")

set(body "")
set(i 0)
while(i LESS word_count)
    math(EXPR off "${i} * 8")
    string(SUBSTRING "${hex}" ${off} 8 word_hex)
    # SPIR-V words are little-endian; file(READ ... HEX) gives bytes in file order, so reverse them.
    string(SUBSTRING "${word_hex}" 6 2 b0)
    string(SUBSTRING "${word_hex}" 4 2 b1)
    string(SUBSTRING "${word_hex}" 2 2 b2)
    string(SUBSTRING "${word_hex}" 0 2 b3)
    string(APPEND body "0x${b0}${b1}${b2}${b3}u,")
    math(EXPR i "${i} + 1")
    if(i GREATER 0)
        math(EXPR mod "${i} % 8")
        if(mod EQUAL 0)
            string(APPEND body "\n    ")
        endif()
    endif()
endwhile()

file(WRITE "${HDR}"
"// Generated from ${NAME}.comp by glslangValidator. Do not edit.
#pragma once
#include <stdint.h>

static const uint32_t ${NAME}_spv[] = {
    ${body}
};
static const uint32_t ${NAME}_spv_word_count = ${word_count}u;
")
