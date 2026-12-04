#include "simdutf.h"

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && defined(__ILP32__)
static_assert(sizeof(void*) == 4 && sizeof(size_t) == 4,
              "Requires Linux x32 ILP32 (4-byte pointers and size_t)");
#endif

namespace {
// Cache active SIMD implementation once at startup to avoid repeated atomic loads.
const simdutf::implementation* active_impl() noexcept {
  static const simdutf::implementation* const impl =
      simdutf::get_active_implementation();
  return impl;
}
}  // namespace

extern "C" {

struct X32UtfResult {
  uint32_t error_code;  // simdutf::error_code
  size_t count;         // output count or error offset
};

const void* x32_simdutf_active_impl() noexcept {
  return static_cast<const void*>(active_impl());
}

const char* x32_simdutf_active_impl_name() noexcept {
  return active_impl()->name().data();
}

bool x32_simdutf_validate_utf8(const char* buf, size_t len) noexcept {
  return active_impl()->validate_utf8(buf, len);
}

X32UtfResult x32_simdutf_validate_utf8_with_errors(const char* buf,
                                                   size_t len) noexcept {
  auto r = active_impl()->validate_utf8_with_errors(buf, len);
  return {static_cast<uint32_t>(r.error), r.count};
}

size_t x32_simdutf_utf16_len_from_utf8(const char* buf, size_t len) noexcept {
  return active_impl()->utf16_length_from_utf8(buf, len);
}

size_t x32_simdutf_utf8_len_from_utf16le(const uint16_t* buf,
                                         size_t len) noexcept {
  return active_impl()->utf8_length_from_utf16le(
      reinterpret_cast<const char16_t*>(buf), len);
}

X32UtfResult x32_simdutf_utf8_to_utf16le(const char* src, size_t len,
                                         uint16_t* dst) noexcept {
  auto r = active_impl()->convert_utf8_to_utf16le_with_errors(
      src, len, reinterpret_cast<char16_t*>(dst));
  return {static_cast<uint32_t>(r.error), r.count};
}

X32UtfResult x32_simdutf_utf16le_to_utf8(const uint16_t* src, size_t len,
                                         char* dst) noexcept {
  auto r = active_impl()->convert_utf16le_to_utf8_with_errors(
      reinterpret_cast<const char16_t*>(src), len, dst);
  return {static_cast<uint32_t>(r.error), r.count};
}

size_t x32_simdutf_utf8_len_from_latin1(const char* src, size_t len) noexcept {
  return active_impl()->utf8_length_from_latin1(src, len);
}

size_t x32_simdutf_latin1_to_utf8(const char* src, size_t len,
                                  char* dst) noexcept {
  return active_impl()->convert_latin1_to_utf8(src, len, dst);
}

size_t x32_simdutf_latin1_len_from_utf8(const char* src, size_t len) noexcept {
  return active_impl()->latin1_length_from_utf8(src, len);
}

X32UtfResult x32_simdutf_utf8_to_latin1(const char* src, size_t len,
                                        char* dst) noexcept {
  auto r = active_impl()->convert_utf8_to_latin1_with_errors(src, len, dst);
  return {static_cast<uint32_t>(r.error), r.count};
}

size_t x32_simdutf_base64_len_from_binary(size_t len) noexcept {
  return active_impl()->base64_length_from_binary(len);
}

size_t x32_simdutf_binary_to_base64(const char* src, size_t len,
                                    char* dst) noexcept {
  return active_impl()->binary_to_base64(src, len, dst);
}

size_t x32_simdutf_maximal_binary_len_from_base64(const char* src,
                                                  size_t len) noexcept {
  return active_impl()->maximal_binary_length_from_base64(src, len);
}

X32UtfResult x32_simdutf_base64_to_binary(const char* src, size_t len,
                                          char* dst) noexcept {
  auto r = active_impl()->base64_to_binary(src, len, dst);
  return {static_cast<uint32_t>(r.error), r.count};
}

}  // extern "C"
