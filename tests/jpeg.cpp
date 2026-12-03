#include <rstd/test/gtest.hpp>
import lijpeg;
import licolor;
import rstd;

#include "fixtures.hpp"

using namespace rstd::literals;
using namespace rstd::prelude;

namespace
{
void compare_scans(slice<u8>            baseline,
                   slice<u8>            progressive,
                   u32                  width,
                   u32                  height,
                   lijpeg::ColorModel   color,
                   licolor::PixelFormat format) {
    auto baseline_decoder = lijpeg::Decoder::open(baseline);
    ASSERT_TRUE(baseline_decoder.is_ok());
    auto decoder = baseline_decoder.unwrap();
    auto header  = decoder.info();
    EXPECT_EQ(header.width, width);
    EXPECT_EQ(header.height, height);
    EXPECT_TRUE(header.mode == lijpeg::Mode::Baseline);
    EXPECT_TRUE(header.color == color);
    auto baseline_result = rstd::move(decoder).decode();
    ASSERT_TRUE(baseline_result.is_ok());
    auto reused = rstd::move(decoder).decode();
    ASSERT_TRUE(reused.is_err());
    EXPECT_TRUE(reused.unwrap_err().is_InvalidState());

    auto progressive_result = lijpeg::decode(progressive);
    ASSERT_TRUE(progressive_result.is_ok());
    auto original      = baseline_result.unwrap();
    auto reconstructed = progressive_result.unwrap();
    EXPECT_TRUE(reconstructed.header.mode == lijpeg::Mode::Progressive);
    EXPECT_TRUE(reconstructed.header.color == color);
    EXPECT_EQ(reconstructed.pixels.width(), width);
    EXPECT_EQ(reconstructed.pixels.height(), height);
    EXPECT_TRUE(reconstructed.pixels.format() == format);
    EXPECT_TRUE(original.pixels.format() == format);
    EXPECT_EQ(reconstructed.pixels.stride(), original.pixels.stride());
    EXPECT_EQ(reconstructed.pixels.bytes(), original.pixels.bytes());
}

auto copy_bytes(slice<u8> data) -> Vec<u8> {
    Vec<u8> result;
    result.extend_from_slice(data);
    return result;
}

// Offsets in the header are found by skipping complete length-prefixed markers.
auto header_marker(slice<u8> data, u8 marker) -> Option<usize> {
    for (usize pos(2); pos + usize(4) <= data.len();) {
        if (data[pos] != u8(0xff)) return None();
        auto kind = data[pos + usize(1)];
        if (kind == marker) return Some(usize(pos));
        if (kind == u8(0xda)) return None();
        auto length =
            (data[pos + usize(2)].to_primitive() << 8) | data[pos + usize(3)].to_primitive();
        if (length < 2) return None();
        pos += usize(2 + length);
    }
    return None();
}
} // namespace

TEST(Jpeg, GrayscaleBaselineAndProgressive) {
    compare_scans(jpeg_fixtures::gray_baseline,
                  jpeg_fixtures::gray_progressive,
                  u32(23),
                  u32(17),
                  lijpeg::ColorModel::Grayscale,
                  licolor::PixelFormat::Gray8);
    auto one_pixel = lijpeg::decode(jpeg_fixtures::gray_pixel);
    ASSERT_TRUE(one_pixel.is_ok());
    auto image = one_pixel.unwrap();
    EXPECT_EQ(image.pixels.width(), u32(1));
    EXPECT_EQ(image.pixels.height(), u32(1));
    ASSERT_TRUE(! image.pixels.bytes().is_empty());
    EXPECT_EQ(image.pixels.bytes()[usize(0)], u8(0));
}

TEST(Jpeg, ColorSamplingAndScanLayouts) {
    using enum lijpeg::ColorModel;
    using enum licolor::PixelFormat;
    compare_scans(jpeg_fixtures::ycbcr444_baseline,
                  jpeg_fixtures::ycbcr444_progressive,
                  u32(19),
                  u32(15),
                  YCbCr,
                  Rgb8);
    compare_scans(jpeg_fixtures::ycbcr422_multiscan,
                  jpeg_fixtures::ycbcr422_progressive,
                  u32(25),
                  u32(15),
                  YCbCr,
                  Rgb8);
    compare_scans(jpeg_fixtures::ycbcr420_restart,
                  jpeg_fixtures::ycbcr420_progressive,
                  u32(25),
                  u32(23),
                  YCbCr,
                  Rgb8);
}

TEST(Jpeg, AdobeRgbUsesRgbSamples) {
    compare_scans(jpeg_fixtures::rgb_baseline,
                  jpeg_fixtures::rgb_progressive,
                  u32(17),
                  u32(13),
                  lijpeg::ColorModel::Rgb,
                  licolor::PixelFormat::Rgb8);
}

TEST(Jpeg, RejectsInvalidHuffmanAndProgressiveHeaders) {
    auto data   = copy_bytes(jpeg_fixtures::ycbcr420_restart);
    auto marker = header_marker(data.as_slice(), u8(0xc4));
    ASSERT_TRUE(marker.is_some());
    data[marker.unwrap() + usize(5)] = u8(3);
    auto broken_table                = lijpeg::decode(data.as_slice());
    ASSERT_TRUE(broken_table.is_err());
    EXPECT_TRUE(broken_table.unwrap_err().is_InvalidData());

    data   = copy_bytes(jpeg_fixtures::ycbcr420_progressive);
    marker = header_marker(data.as_slice(), u8(0xda));
    ASSERT_TRUE(marker.is_some());
    auto start                         = marker.unwrap();
    auto count                         = data.as_slice()[start + usize(4)].to_primitive();
    data[start + usize(5 + 2 * count)] = u8(1);
    auto broken_scan                   = lijpeg::decode(data.as_slice());
    ASSERT_TRUE(broken_scan.is_err());
    EXPECT_TRUE(broken_scan.unwrap_err().is_InvalidData());
}

TEST(Jpeg, RejectsWrongRestartAndTruncation) {
    auto bytes = copy_bytes(jpeg_fixtures::ycbcr420_restart);
    auto sop   = header_marker(bytes.as_slice(), u8(0xda));
    ASSERT_TRUE(sop.is_some());
    auto pos = sop.unwrap() + usize(2);
    for (; pos + usize(1) < bytes.len(); ++pos) {
        auto data = bytes.as_slice();
        if (data[pos] == u8(0xff) && data[pos + usize(1)] == u8(0xd0)) break;
    }
    ASSERT_TRUE(pos + usize(1) < bytes.len());
    bytes[pos + usize(1)] = u8(0xd5);
    auto wrong_restart    = lijpeg::decode(bytes.as_slice());
    ASSERT_TRUE(wrong_restart.is_err());
    EXPECT_TRUE(wrong_restart.unwrap_err().is_InvalidData());

    auto data       = jpeg_fixtures::ycbcr420_progressive;
    auto header_cut = slice<u8>::from_raw_parts(data.as_raw_ptr(), usize(8));
    auto scan_cut   = slice<u8>::from_raw_parts(data.as_raw_ptr(), data.len() - usize(12));
    for (auto truncated : { header_cut, scan_cut }) {
        auto result = lijpeg::decode(truncated);
        ASSERT_TRUE(result.is_err());
        EXPECT_TRUE(result.unwrap_err().is_UnexpectedEof());
    }
}

TEST(Jpeg, UnsupportedFrameAndDecodeLimits) {
    auto data   = copy_bytes(jpeg_fixtures::gray_baseline);
    auto marker = header_marker(data.as_slice(), u8(0xc0));
    ASSERT_TRUE(marker.is_some());
    data[marker.unwrap() + usize(1)] = u8(0xc3);
    auto unsupported                 = lijpeg::decode(data.as_slice());
    ASSERT_TRUE(unsupported.is_err());
    EXPECT_TRUE(unsupported.unwrap_err().is_Unsupported());

    auto fixture = jpeg_fixtures::ycbcr420_progressive;
    for (int limit = 0; limit < 3; ++limit) {
        lijpeg::DecodeLimits limits;
        if (limit == 0) limits.max_input_bytes = usize(1);
        if (limit == 1) limits.max_coefficient_bytes = usize(1);
        if (limit == 2) limits.max_output_bytes = usize(1);
        auto result = lijpeg::decode(fixture, limits);
        ASSERT_TRUE(result.is_err());
        EXPECT_TRUE(result.unwrap_err().is_LimitExceeded());
    }
}
