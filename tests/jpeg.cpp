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

void append_segment(Vec<u8>& jpeg, unsigned marker, slice<u8> payload) {
    auto length = u16(payload.len().to_primitive() + 2).to_be_bytes();
    jpeg.push(u8(0xff));
    jpeg.push(u8(marker));
    jpeg.extend_from_slice(length.as_slice());
    jpeg.extend_from_slice(payload);
}

void append_quantizer(Vec<u8>& jpeg, unsigned value, bool wide = false) {
    Vec<u8> payload;
    payload.push(u8(wide ? 0x10 : 0));
    for (int coefficient = 0; coefficient < 64; ++coefficient) {
        if (wide) payload.push(u8(value >> 8));
        payload.push(u8(value & 0xff));
    }
    append_segment(jpeg, 0xdb, payload.as_slice());
}

void append_table(Vec<u8>& jpeg, unsigned selector, slice<u8> counts, slice<u8> symbols) {
    Vec<u8> payload;
    payload.push(u8(selector));
    payload.extend_from_slice(counts);
    payload.resize(usize(17), u8(0));
    payload.extend_from_slice(symbols);
    append_segment(jpeg, 0xc4, payload.as_slice());
}

auto gray_frame(unsigned marker    = 0xc0,
                unsigned precision = 8,
                unsigned quantizer = 8,
                bool     wide      = false) -> Vec<u8> {
    auto jpeg = copy_bytes("\xff\xd8"_bytes);
    append_quantizer(jpeg, quantizer, wide);
    auto frame =
        array<u8, 9> { u8(precision), u8(0), u8(1), u8(0), u8(1), u8(1), u8(1), u8(0x11), u8(0) };
    append_segment(jpeg, marker, frame.as_slice());
    return jpeg;
}

void append_gray_scan(Vec<u8>& jpeg,
                      unsigned entropy,
                      unsigned selector          = 0,
                      unsigned first_coefficient = 0,
                      unsigned last_coefficient  = 63) {
    auto scan =
        array<u8, 6> { u8(1), u8(1), u8(selector), u8(first_coefficient), u8(last_coefficient),
                       u8(0) };
    append_segment(jpeg, 0xda, scan.as_slice());
    jpeg.push(u8(entropy));
}

void append_end(Vec<u8>& jpeg) {
    jpeg.extend_from_slice("\xff\xd9"_bytes);
}

auto four_component_frame(Option<u8> adobe_transform, bool progressive) -> Vec<u8> {
    auto jpeg = copy_bytes("\xff\xd8"_bytes);
    if (adobe_transform.is_some()) {
        auto adobe = copy_bytes("Adobe\x00\x64\x00\x00\x00\x00"_bytes);
        adobe.push(adobe_transform.unwrap());
        append_segment(jpeg, 0xee, adobe.as_slice());
    }
    append_quantizer(jpeg, 8);
    append_segment(
        jpeg,
        progressive ? 0xc2 : 0xc0,
        "\x08\x00\x02\x00\x03\x04\x01\x11\x00\x02\x11\x00\x03\x11\x00\x04\x11\x00"_bytes);
    append_table(jpeg, 0x00, "\x00\x03"_bytes, "\x05\x06\x07"_bytes);
    append_table(jpeg, 0x10, "\x01"_bytes, "\x00"_bytes);
    // Constant blocks reconstruct to component samples 149, 91, 207, 53.
    if (progressive) {
        append_segment(jpeg, 0xda, "\x04\x01\x00\x02\x00\x03\x00\x04\x00\x00\x00\x00"_bytes);
        jpeg.extend_from_slice("\x2a\xb5\x4f\x9a\x7f"_bytes);
        for (unsigned component = 1; component <= 4; ++component) {
            auto scan = array<u8, 6> { u8(1), u8(component), u8(0), u8(1), u8(63), u8(0) };
            append_segment(jpeg, 0xda, scan.as_slice());
            jpeg.push(u8(0x7f));
        }
    } else {
        append_segment(jpeg, 0xda, "\x04\x01\x00\x02\x00\x03\x00\x04\x00\x00\x3f\x00"_bytes);
        jpeg.extend_from_slice("\x2a\x5a\x53\xd3\x47"_bytes);
    }
    append_end(jpeg);
    return jpeg;
}

auto subsampled_frame(unsigned horizontal, unsigned vertical, slice<u8> entropy) -> Vec<u8> {
    auto jpeg = copy_bytes("\xff\xd8"_bytes);
    append_quantizer(jpeg, 8);
    auto frame = copy_bytes("\x08\x00\x05\x00\x0d\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00"_bytes);
    frame[usize(7)] = u8(horizontal * 16 + vertical);
    append_segment(jpeg, 0xc0, frame.as_slice());
    append_table(jpeg, 0x00, "\x01"_bytes, "\x00"_bytes);
    append_table(jpeg, 0x10, "\x00\x02"_bytes, "\x00\x06"_bytes);
    append_segment(jpeg, 0xda, "\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00"_bytes);
    // Y and Cr are constant. The first two Cb AC coefficients are 48 and -48.
    jpeg.extend_from_slice(entropy);
    append_end(jpeg);
    return jpeg;
}

auto gray_dc_frame(bool progressive) -> Vec<u8> {
    auto jpeg = copy_bytes("\xff\xd8"_bytes);
    append_quantizer(jpeg, 8);
    append_segment(jpeg, progressive ? 0xc2 : 0xc0, "\x08\x00\x11\x00\x13\x01\x01\x11\x00"_bytes);
    append_table(jpeg, 0x00, "\x00\x02"_bytes, "\x06\x07"_bytes);
    // Both scans reconstruct the same nine DC coefficients and have zero transmitted AC.
    if (progressive) {
        append_segment(jpeg, 0xda, "\x01\x01\x00\x00\x00\x00"_bytes);
        jpeg.extend_from_slice("\x4f\xb3\x1b\x48\x33\x26\xf8\xb0\xc8\x67"_bytes);
    } else {
        append_table(jpeg, 0x10, "\x01"_bytes, "\x00"_bytes);
        append_segment(jpeg, 0xda, "\x01\x01\x00\x00\x3f\x00"_bytes);
        jpeg.extend_from_slice("\x4f\x99\x86\xd1\x06\x32\x37\xc2\xc1\x90\x63"_bytes);
    }
    append_end(jpeg);
    return jpeg;
}

void expect_sample_near(u8 actual, u8 expected) {
    auto difference = int(actual.to_primitive()) - int(expected.to_primitive());
    EXPECT_GE(difference, -3);
    EXPECT_LE(difference, 3);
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

TEST(Jpeg, FullSize420ChromaAtImageAndMcuEdges) {
    struct SizeCase {
        unsigned  width, height;
        slice<u8> top_right, bottom_left_of_edge, bottom_right, above_bottom_right;
    };
    // Exact RGB samples from the generic 4:2:0 interpolation before specialization.
    const SizeCase sizes[] = {
        { 25,
          23,
          "\x4d\x79\x82"_bytes,
          "\x6d\x44\x4c"_bytes,
          "\xba\xb8\x88"_bytes,
          "\x92\xb3\x6e"_bytes },
        { 24,
          22,
          "\x84\x5d\x78"_bytes,
          "\x7c\x8e\x78"_bytes,
          "\xaa\xda\xb2"_bytes,
          "\xb1\xe0\xc0"_bytes },
    };
    for (const auto& size : sizes) {
        auto jpeg = copy_bytes(jpeg_fixtures::ycbcr420_restart);
        auto sof  = header_marker(jpeg.as_slice(), u8(0xc0));
        ASSERT_TRUE(sof.is_some());
        // Crop within the same MCU grid to exercise even and odd chroma edges.
        jpeg[*sof + usize(6)] = u8(size.height);
        jpeg[*sof + usize(8)] = u8(size.width);
        auto decoded          = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto       image  = decoded.unwrap();
        const auto pixels = image.pixels.view();
        ASSERT_EQ(pixels.width, u32(size.width));
        ASSERT_EQ(pixels.height, u32(size.height));
        ASSERT_TRUE(pixels.format == licolor::PixelFormat::Rgb8);
        auto rgb = [&](unsigned x, unsigned y) {
            return pixels.bytes.subslice(usize(y) * pixels.stride + usize(x) * usize(3), usize(3));
        };
        EXPECT_EQ(rgb(0, 0), "\x00\x40\x59"_bytes);
        EXPECT_EQ(rgb(1, 0), "\x12\x4f\x62"_bytes);
        EXPECT_EQ(rgb(2, 0), "\x38\x61\x65"_bytes);
        EXPECT_EQ(rgb(0, 1), "\x16\x60\x79"_bytes);
        EXPECT_EQ(rgb(0, 2), "\x37\x87\xa0"_bytes);
        EXPECT_EQ(rgb(15, 15), "\x98\xa0\xce"_bytes);
        EXPECT_EQ(rgb(16, 16), "\x8b\x9e\xc6"_bytes);
        EXPECT_EQ(rgb(size.width - 1, 0), size.top_right);
        EXPECT_EQ(rgb(size.width - 2, size.height - 1), size.bottom_left_of_edge);
        EXPECT_EQ(rgb(size.width - 1, size.height - 1), size.bottom_right);
        EXPECT_EQ(rgb(size.width - 1, size.height - 2), size.above_bottom_right);
    }
}

TEST(Jpeg, HorizontalTwofoldChromaRoundsAtFullAndHalfSize) {
    struct Case {
        unsigned  width;
        slice<u8> full_tail, half_row;
    };
    // Exact RGB samples from the generic 4:2:2 interpolation before specialization.
    const Case cases[] = {
        { 13,
          "\x80\x8b\x47\x80\x8e\x36\x80\x92\x26"_bytes,
          "\x80\x6b\xee\x80\x6e\xde\x80\x74\xbc\x80\x7c\x97\x80\x84\x69\x80\x8c\x44\x80\x92\x22"_bytes },
        { 12,
          "\x80\x87\x5e\x80\x8b\x47\x80\x8d\x3d"_bytes,
          "\x80\x6b\xee\x80\x6e\xde\x80\x74\xbc\x80\x7c\x97\x80\x84\x69\x80\x89\x54"_bytes },
        { 4,
          "\x80\x69\xf7\x80\x69\xf7\x80\x6d\xe3\x80\x6d\xe3"_bytes,
          "\x80\x6b\xee\x80\x6b\xee"_bytes },
    };
    for (const auto& item : cases) {
        auto jpeg = subsampled_frame(2, 1, "\x00\xe0\x0f"_bytes);
        auto sof  = header_marker(jpeg.as_slice(), u8(0xc0));
        ASSERT_TRUE(sof.is_some());
        jpeg[*sof + usize(8)] = u8(item.width);

        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto       image = decoded.unwrap();
        const auto full  = image.pixels.view().row(u32()).unwrap();
        ASSERT_EQ(full.len(), usize(3 * item.width));
        EXPECT_EQ(full.subslice(full.len() - item.full_tail.len(), item.full_tail.len()),
                  item.full_tail);

        auto opened = lijpeg::StreamDecoder::open(rstd::io::Cursor(jpeg.as_slice()));
        ASSERT_TRUE(opened.is_ok());
        auto decoder = opened.unwrap();
        ASSERT_TRUE(decoder.set_scale(lijpeg::Scale::Half).is_ok());
        EXPECT_EQ(decoder.output_info().width, u32((item.width + 1) / 2));
        Vec<u8> line;
        line.resize(item.half_row.len(), u8());
        ASSERT_TRUE(decoder.read_row(line.deref_mut()).is_ok());
        EXPECT_EQ(line.as_slice(), item.half_row);
        EXPECT_TRUE(decoder.finish().is_ok());
    }
}

TEST(Jpeg, AdobeRgbUsesRgbSamples) {
    compare_scans(jpeg_fixtures::rgb_baseline,
                  jpeg_fixtures::rgb_progressive,
                  u32(17),
                  u32(13),
                  lijpeg::ColorModel::Rgb,
                  licolor::PixelFormat::Rgb8);
}

TEST(Jpeg, HorizontalChromaAcrossOutputBatches) {
    for (unsigned width : { 65u, 66u, 67u }) {
        auto jpeg = copy_bytes("\xff\xd8"_bytes);
        append_quantizer(jpeg, 8);
        auto frame =
            copy_bytes("\x08\x00\x05\x00\x43\x03\x01\x21\x00\x02\x11\x00\x03\x11\x00"_bytes);
        frame[usize(4)] = u8(width);
        append_segment(jpeg, 0xc0, frame.as_slice());
        append_table(jpeg, 0x00, "\x00\x02"_bytes, "\x00\x02"_bytes);
        append_table(jpeg, 0x10, "\x01"_bytes, "\x00"_bytes);
        append_segment(jpeg, 0xda, "\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00"_bytes);
        // The Cb DC samples alternate between 128 and 130 across MCU columns.
        jpeg.extend_from_slice("\x00\x00\x18\x00\x50\x01\x80\x05\x0f"_bytes);
        append_end(jpeg);

        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto       image  = decoded.unwrap();
        const auto row    = image.pixels.view().row(u32()).unwrap();
        const auto tail   = "\x80\x7f\x84\x80\x7f\x84\x80\x80\x82\x80\x80\x80\x80\x80\x80"_bytes;
        const auto length = usize((width - 62) * 3);
        ASSERT_EQ(row.len(), usize(width * 3));
        EXPECT_EQ(row.subslice(usize(62 * 3), length), tail.subslice(usize(), length));
    }
}

TEST(Jpeg, FullSize420ChromaAcrossVectorGroups) {
    for (unsigned width : { 67u, 68u }) {
        auto jpeg = copy_bytes("\xff\xd8"_bytes);
        append_quantizer(jpeg, 8);
        auto frame =
            copy_bytes("\x08\x00\x13\x00\x44\x03\x01\x22\x00\x02\x11\x00\x03\x11\x00"_bytes);
        frame[usize(4)] = u8(width);
        append_segment(jpeg, 0xc0, frame.as_slice());
        append_table(jpeg,
                     0x00,
                     "\x00\x00\x00\x0c"_bytes,
                     "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b"_bytes);
        append_table(jpeg, 0x10, "\x01"_bytes, "\x00"_bytes);
        append_segment(jpeg, 0xda, "\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00"_bytes);
        jpeg.extend_from_slice("\x73\xa5\x99\x38\xb3\x33\x45\xc1\x04\xb3\x27\x16\x62\x88\x04\x12"
                               "\xcc\x9c\x59\x8a\x20\x10\x4b\x32\x71\x66\x6d\x4f\x5c\x82\x59\x93"
                               "\x90\x9e\x28\x80\x6e\x4b\x32\x71\x66\x52\x91\x88\x25\x99\x38\xb3"
                               "\x14\x40\x20\x96\x64\xe2\xcc\x51\x00\x82\x84\xf2\x71\x66\x6d\x4e"
                               "\x4c\x82\x59\x93\x8b\x31\x44\x07"_bytes);
        append_end(jpeg);

        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto       image = decoded.unwrap();
        const auto view  = image.pixels.view();
        const auto above = view.row(u32(15)).unwrap();
        const auto below = view.row(u32(16)).unwrap();
        const auto edge  = usize((width - 63) * 3);
        // Reference RGB samples on either side of both a vector and an MCU boundary.
        EXPECT_EQ(above.subslice(usize(31 * 3), usize(12)),
                  "\x8c\x77\x4a\x93\x8f\x5f\x8e\x92\x5f\x8e\x92\x5f"_bytes);
        EXPECT_EQ(below.subslice(usize(31 * 3), usize(12)),
                  "\xc3\x87\x87\xcc\x9f\x9c\xc7\xa1\x9e\xc7\xa1\x9e"_bytes);
        EXPECT_EQ(above.subslice(usize(63 * 3), edge),
                  ("\xf8\xa0\xf7\xff\xb8\xff\xfb\xba\xff\xfb\xba\xff\xfb\xba\xff"_bytes)
                      .subslice(usize(), edge));
        EXPECT_EQ(below.subslice(usize(63 * 3), edge),
                  ("\x00\x32\x72\x00\x4a\x87\x00\x4c\x88\x00\x4c\x88\x00\x4c\x88"_bytes)
                      .subslice(usize(), edge));
    }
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

TEST(Jpeg, RejectsInvalidSequentialAcSymbolsAtEveryScale) {
    auto bytes = copy_bytes(jpeg_fixtures::gray_pixel);
    auto scan  = header_marker(bytes.as_slice(), u8(0xda)).unwrap();
    ASSERT_EQ(bytes[scan - usize(1)], u8(0));
    for (auto symbol : { u8(0x10), u8(0x0b) }) {
        bytes[scan - usize(1)] = symbol;
        for (auto scale : { lijpeg::Scale::Full,
                            lijpeg::Scale::Half,
                            lijpeg::Scale::Quarter,
                            lijpeg::Scale::Eighth }) {
            auto opened = lijpeg::StreamDecoder::open(rstd::io::Cursor(bytes.as_slice()));
            ASSERT_TRUE(opened.is_ok());
            auto decoder = opened.unwrap();
            ASSERT_TRUE(decoder.set_scale(scale).is_ok());
            array<u8, 1> row {};
            auto         result = decoder.read_row(row.as_mut_slice());
            ASSERT_TRUE(result.is_err());
            auto error = result.unwrap_err();
            EXPECT_TRUE(error.is_InvalidData());
            EXPECT_EQ(error.offset(), bytes.len() - usize(2));
        }
    }
}

TEST(Jpeg, SequentialAcPrefixTableFollowsScanDefinitions) {
    auto bytes = copy_bytes("\xff\xd8"_bytes);
    append_quantizer(bytes, 8);
    append_segment(
        bytes, 0xc0, "\x08\x01\x00\x01\x00\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00"_bytes);
    append_table(bytes, 0x00, "\x01"_bytes, "\x00"_bytes);
    for (unsigned component = 1; component <= 3; ++component) {
        array<u8, 3> counts {};
        counts[usize(component - 1)] = u8(1);
        append_table(bytes, 0x10, counts.as_slice(), "\x00"_bytes);
        array<u8, 6> scan { u8(1), u8(component), u8(0), u8(0), u8(63), u8(0) };
        append_segment(bytes, 0xda, scan.as_slice());
        bytes.resize(bytes.len() + usize(128 * (component + 1)), u8(0));
    }
    append_end(bytes);
    auto decoded = lijpeg::decode(bytes.as_slice());
    ASSERT_TRUE(decoded.is_ok());
    auto image = decoded.unwrap();
    EXPECT_EQ(image.pixels.bytes().len(), usize(256 * 256 * 3));
    for (auto sample : image.pixels.bytes())
        if (sample != u8(128)) {
            EXPECT_EQ(sample, u8(128));
            break;
        }
}

TEST(Jpeg, SequentialAcPrefixTablePreservesRunOverflowOffset) {
    auto bytes              = gray_frame();
    auto frame              = header_marker(bytes.as_slice(), u8(0xc0)).unwrap();
    bytes[frame + usize(7)] = u8(0x20);
    bytes[frame + usize(8)] = u8(0);
    append_table(bytes, 0x00, "\x01"_bytes, "\x00"_bytes);
    append_table(bytes, 0x10, "\x01\x00\x00\x01"_bytes, "\xf0\xf1"_bytes);
    // A zero DC and three ZRLs precede a run that would place its coefficient at index 64.
    append_gray_scan(bytes, 0x08);
    const auto offset = bytes.len();
    bytes.push(u8(0x7f));
    append_end(bytes);

    auto decoded = lijpeg::decode(bytes.as_slice());
    ASSERT_TRUE(decoded.is_err());
    const auto error = decoded.unwrap_err();
    EXPECT_TRUE(error.is_InvalidData());
    EXPECT_EQ(error.offset(), offset);
}

TEST(Jpeg, HuffmanPrefixPagesPreserveUncachedSuffixes) {
    const auto frame = [](slice<u8> counts, slice<u8> symbols, slice<u8> entropy) {
        auto bytes = copy_bytes("\xff\xd8"_bytes);
        append_quantizer(bytes, 8);
        append_segment(bytes, 0xc0, "\x08\x00\x08\x00\x30\x01\x01\x11\x00"_bytes);
        append_table(bytes, 0x00, "\x01"_bytes, "\x00"_bytes);
        append_table(bytes, 0x10, counts, symbols);
        append_segment(bytes, 0xda, "\x01\x01\x00\x00\x3f\x00"_bytes);
        bytes.extend_from_slice(entropy);
        append_end(bytes);
        return lijpeg::decode(bytes.as_slice());
    };

    auto reference = frame(
        "\x01\x00\x00\x05"_bytes, "\x00\x01\x11\x21\x31\x41"_bytes, "\x11\x26\x54\xb9\x97"_bytes);
    ASSERT_TRUE(reference.is_ok());

    // The eight-bit AC codes used by these blocks span five distinct six-bit prefixes.
    auto paged =
        frame("\x00\x00\x00\x00\x00\x00\x00\x12"_bytes,
              "\x00\x02\x03\x04\x01\x05\x06\x07\x11\x08\x09\x0a\x21\x12\x13\x14\x31\x41"_bytes,
              "\x00\x01\x20\x00\x88\x00\x32\x00\x10\x80\x04\x60\x1f"_bytes);
    ASSERT_TRUE(paged.is_ok());
    const auto paged_image     = paged.unwrap();
    const auto reference_image = reference.unwrap();
    EXPECT_EQ(paged_image.pixels.bytes(), reference_image.pixels.bytes());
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
    auto header_cut = data.subslice(usize(), usize(8));
    auto scan_cut   = data.subslice(usize(), data.len() - usize(12));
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

TEST(Jpeg, ExtendedSequentialAcceptsWideQuantizersInEightBitFrames) {
    auto standard = gray_frame(0xc0, 8, 160);
    append_table(standard, 0x00, "\x01"_bytes, "\x02"_bytes);
    append_table(standard, 0x10, "\x01"_bytes, "\x00"_bytes);
    append_gray_scan(standard, 0x4f);
    append_end(standard);
    auto baseline = lijpeg::decode(standard.as_slice());
    ASSERT_TRUE(baseline.is_ok());
    auto baseline_image = baseline.unwrap();
    EXPECT_EQ(baseline_image.pixels.bytes(), "\xa8"_bytes);

    auto frame                 = header_marker(standard.as_slice(), u8(0xc0)).unwrap();
    standard[frame + usize(1)] = u8(0xc1);
    auto ordinary              = lijpeg::decode(standard.as_slice());
    ASSERT_TRUE(ordinary.is_ok());
    auto ordinary_image = ordinary.unwrap();
    EXPECT_TRUE(ordinary_image.header.mode == lijpeg::Mode::ExtendedSequential);
    EXPECT_EQ(ordinary_image.pixels.bytes(), "\xa8"_bytes);

    auto wide = gray_frame(0xc1, 8, 320, true);
    append_table(wide, 0x00, "\x01"_bytes, "\x01"_bytes);
    append_table(wide, 0x10, "\x01"_bytes, "\x00"_bytes);
    append_gray_scan(wide, 0x5f);
    append_end(wide);
    auto opened = lijpeg::Decoder::open(wide.as_slice());
    ASSERT_TRUE(opened.is_ok());
    auto decoder = opened.unwrap();
    EXPECT_TRUE(decoder.info().mode == lijpeg::Mode::ExtendedSequential);
    auto decoded = rstd::move(decoder).decode();
    ASSERT_TRUE(decoded.is_ok());
    auto decoded_image = decoded.unwrap();
    EXPECT_EQ(decoded_image.pixels.bytes(), "\xa8"_bytes);

    frame                  = header_marker(wide.as_slice(), u8(0xc1)).unwrap();
    wide[frame + usize(1)] = u8(0xc0);
    EXPECT_TRUE(lijpeg::decode(wide.as_slice()).is_err());
    wide[frame + usize(1)] = u8(0xc1);
    wide[frame + usize(4)] = u8(12);
    auto twelve_bit        = lijpeg::Decoder::open(wide.as_slice());
    ASSERT_TRUE(twelve_bit.is_err());
    EXPECT_TRUE(twelve_bit.unwrap_err().is_Unsupported());
}

TEST(Jpeg, SequentialScansFillOnlyMissingDefaultHuffmanTables) {
    auto explicit_tables = gray_frame();
    // These shorter DHTs assign the Annex K codes to the symbols used by this block.
    append_table(explicit_tables, 0x00, "\x00\x01"_bytes, "\x00"_bytes);
    append_table(explicit_tables, 0x10, "\x00\x02\x00\x03"_bytes, "\x01\x02\x03\x04\x00"_bytes);
    append_gray_scan(explicit_tables, 0x2b);
    append_end(explicit_tables);
    auto explicit_image = lijpeg::decode(explicit_tables.as_slice());
    ASSERT_TRUE(explicit_image.is_ok());
    auto expected = explicit_image.unwrap();
    EXPECT_EQ(expected.pixels.bytes(), "\x80"_bytes);

    auto missing = gray_frame();
    append_gray_scan(missing, 0x2b);
    append_end(missing);
    auto decoded = lijpeg::decode(missing.as_slice());
    ASSERT_TRUE(decoded.is_ok());
    auto missing_image = decoded.unwrap();
    EXPECT_EQ(missing_image.pixels.bytes(), expected.pixels.bytes());

    auto chroma_tables = gray_frame(0xc1);
    append_gray_scan(chroma_tables, 0x0f, 0x11);
    append_end(chroma_tables);
    auto chroma = lijpeg::decode(chroma_tables.as_slice());
    ASSERT_TRUE(chroma.is_ok());
    auto chroma_image = chroma.unwrap();
    EXPECT_EQ(chroma_image.pixels.bytes(), expected.pixels.bytes());

    auto explicit_dc = gray_frame();
    append_table(explicit_dc, 0x00, "\x01"_bytes, "\x00"_bytes);
    append_gray_scan(explicit_dc, 0x57);
    append_end(explicit_dc);
    auto dc = lijpeg::decode(explicit_dc.as_slice());
    ASSERT_TRUE(dc.is_ok());
    auto dc_image = dc.unwrap();
    EXPECT_EQ(dc_image.pixels.bytes(), expected.pixels.bytes());

    auto explicit_ac = gray_frame();
    append_table(explicit_ac, 0x10, "\x01"_bytes, "\x00"_bytes);
    append_gray_scan(explicit_ac, 0x1f);
    append_end(explicit_ac);
    auto ac = lijpeg::decode(explicit_ac.as_slice());
    ASSERT_TRUE(ac.is_ok());
    auto ac_image = ac.unwrap();
    EXPECT_EQ(ac_image.pixels.bytes(), expected.pixels.bytes());
}

TEST(Jpeg, RejectsMissingOrMalformedHuffmanTablesWithoutDefaults) {
    for (auto selector : { 0x20u, 0x03u }) {
        auto jpeg = gray_frame();
        append_gray_scan(jpeg, 0x2b, selector);
        append_end(jpeg);
        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_err());
        EXPECT_TRUE(decoded.unwrap_err().is_InvalidData());
    }

    auto incomplete = gray_frame(0xc2);
    append_gray_scan(incomplete, 0x3f, 0, 0, 0);
    append_end(incomplete);
    auto missing_dc = lijpeg::decode(incomplete.as_slice());
    ASSERT_TRUE(missing_dc.is_err());
    EXPECT_TRUE(missing_dc.unwrap_err().is_InvalidData());

    auto progressive = gray_frame(0xc2);
    append_table(progressive, 0x00, "\x01"_bytes, "\x00"_bytes);
    append_gray_scan(progressive, 0x7f, 0, 0, 0);
    append_gray_scan(progressive, 0x7f, 0, 1, 63);
    append_end(progressive);
    auto missing_ac = lijpeg::decode(progressive.as_slice());
    ASSERT_TRUE(missing_ac.is_err());
    EXPECT_TRUE(missing_ac.unwrap_err().is_InvalidData());

    auto bad_table = gray_frame();
    append_table(bad_table, 0x00, "\x03"_bytes, "\x00\x01\x02"_bytes);
    append_gray_scan(bad_table, 0x2b);
    append_end(bad_table);
    auto bad = lijpeg::decode(bad_table.as_slice());
    ASSERT_TRUE(bad.is_err());
    EXPECT_TRUE(bad.unwrap_err().is_InvalidData());
}

TEST(Jpeg, CmykAndYcckExposeFourChannelSamplesAndAdobeConvention) {
    struct Sample {
        Option<u8>         transform;
        bool               progressive;
        lijpeg::ColorModel color;
        bool               inverted;
        slice<u8>          expected;
    };
    // JCS_CMYK output confirmed against libjpeg-turbo 3.1.4.1.
    const Sample samples[] = {
        { None(), false, lijpeg::ColorModel::Cmyk, false, "\x95\x5b\xcf\x35"_bytes },
        { Some(u8(0)), false, lijpeg::ColorModel::Cmyk, true, "\x95\x5b\xcf\x35"_bytes },
        { Some(u8(2)), false, lijpeg::ColorModel::Ycck, true, "\x00\x96\xac\x35"_bytes },
        { Some(u8(2)), true, lijpeg::ColorModel::Ycck, true, "\x00\x96\xac\x35"_bytes },
    };
    for (const auto& sample : samples) {
        auto jpeg   = four_component_frame(sample.transform, sample.progressive);
        auto opened = lijpeg::Decoder::open(jpeg.as_slice());
        ASSERT_TRUE(opened.is_ok());
        auto decoder = opened.unwrap();
        EXPECT_TRUE(decoder.info().color == sample.color);
        EXPECT_TRUE(decoder.info().mode ==
                    (sample.progressive ? lijpeg::Mode::Progressive : lijpeg::Mode::Baseline));
        EXPECT_EQ(decoder.info().cmyk_inverted, sample.inverted);
        auto decoded = rstd::move(decoder).decode();
        ASSERT_TRUE(decoded.is_ok());
        auto result = decoded.unwrap();
        EXPECT_EQ(result.pixels.width(), u32(3));
        EXPECT_EQ(result.pixels.height(), u32(2));
        EXPECT_TRUE(result.pixels.format() == licolor::PixelFormat::Cmyk8);
        EXPECT_EQ(result.pixels.stride(), usize(12));
        auto pixels = result.pixels.bytes();
        ASSERT_EQ(pixels.len(), usize(24));
        for (usize offset {}; offset < pixels.len(); offset += usize(4)) {
            auto packed = pixels.subslice(offset, usize(4));
            EXPECT_EQ(packed, sample.expected);
        }
    }

    auto                 jpeg = four_component_frame(Some(u8(2)), false);
    lijpeg::DecodeLimits limits;
    limits.max_output_bytes = usize(23);
    auto output_limit       = lijpeg::decode(jpeg.as_slice(), limits);
    ASSERT_TRUE(output_limit.is_err());
    EXPECT_TRUE(output_limit.unwrap_err().is_LimitExceeded());
    limits.max_output_bytes = usize(24);
    EXPECT_TRUE(lijpeg::decode(jpeg.as_slice(), limits).is_ok());

    auto invalid_transform = four_component_frame(Some(u8(1)), false);
    auto unsupported       = lijpeg::Decoder::open(invalid_transform.as_slice());
    ASSERT_TRUE(unsupported.is_err());
    EXPECT_TRUE(unsupported.unwrap_err().is_Unsupported());
}

TEST(Jpeg, IntegerChromaUpsamplingReplicatesAcrossBothAxes) {
    struct Sampling {
        unsigned  horizontal;
        unsigned  vertical;
        slice<u8> entropy;
        slice<u8> expected;
    };
    struct Point {
        unsigned x, y;
    };
    constexpr Point points[] = { { 0, 0 }, { 3, 1 }, { 4, 2 }, { 12, 0 }, { 12, 4 } };
    // RGB samples from libjpeg-turbo 3.1.4.1 with default upsampling.
    constexpr Sampling samples[] = {
        { 3,
          1,
          "\x00\x1c\x13\xc1"_bytes,
          "\x80\x80\x80\x80\x80\x80\x80\x79\xa2\x80\x9c\x00\x80\x80\x80"_bytes },
        { 4,
          1,
          "\x00\x03\x82\x78\x3f"_bytes,
          "\x80\x80\x80\x80\x7d\x92\x80\x79\xa2\x80\x92\x22\x80\x77\xae"_bytes },
        { 4,
          2,
          "\x00\x00\x00\x38\x27\x83"_bytes,
          "\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x92\x22\x80\x88\x55"_bytes },
    };
    for (const auto& sample : samples) {
        auto jpeg    = subsampled_frame(sample.horizontal, sample.vertical, sample.entropy);
        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto image = decoded.unwrap();
        EXPECT_EQ(image.pixels.width(), u32(13));
        EXPECT_EQ(image.pixels.height(), u32(5));
        ASSERT_TRUE(image.pixels.format() == licolor::PixelFormat::Rgb8);
        auto pixels = image.pixels.bytes();
        ASSERT_EQ(pixels.len(), usize(13 * 5 * 3));
        unsigned index = 0;
        for (auto point : points) {
            auto base = (point.y * 13 + point.x) * 3;
            for (unsigned channel = 0; channel < 3; ++channel)
                expect_sample_near(pixels[usize(base + channel)], sample.expected[usize(index++)]);
        }
        for (unsigned y = 0; y < 5; ++y) {
            for (unsigned x = 0; x < 13; ++x) {
                auto base   = (y * 13 + x) * 3;
                auto source = ((y - y % sample.vertical) * 13 + x - x % sample.horizontal) * 3;
                for (unsigned channel = 0; channel < 3; ++channel)
                    ASSERT_EQ(pixels[usize(base + channel)], pixels[usize(source + channel)]);
            }
        }
    }
}

TEST(Jpeg, VerticalTwofoldChromaRoundsTiesByOutputRow) {
    for (auto height : { 17u, 18u }) {
        auto jpeg = copy_bytes("\xff\xd8"_bytes);
        append_quantizer(jpeg, 8);
        auto frame =
            copy_bytes("\x08\x00\x12\x00\x01\x03\x01\x12\x00\x02\x11\x00\x03\x11\x00"_bytes);
        frame[usize(2)] = u8(height);
        append_segment(jpeg, 0xc0, frame.as_slice());
        append_table(jpeg, 0x00, "\x00\x02"_bytes, "\x00\x02"_bytes);
        append_table(jpeg, 0x10, "\x01"_bytes, "\x00"_bytes);
        append_segment(jpeg, 0xda, "\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00"_bytes);
        // The Cb samples above and below the block boundary are 128 and 130.
        jpeg.extend_from_slice("\x00\x00\x18\x3f"_bytes);
        append_end(jpeg);

        auto decoded = lijpeg::decode(jpeg.as_slice());
        ASSERT_TRUE(decoded.is_ok());
        auto image = decoded.unwrap();
        EXPECT_EQ(image.pixels.width(), u32(1));
        EXPECT_EQ(image.pixels.height(), u32(height));
        ASSERT_TRUE(image.pixels.format() == licolor::PixelFormat::Rgb8);
        const auto pixels = image.pixels.bytes();
        ASSERT_EQ(pixels.len(), usize(3 * height));
        for (unsigned y = 0; y < height; ++y) {
            auto expected = "\x80\x80\x80"_bytes;
            if (y >= 15) expected = "\x80\x80\x82"_bytes;
            if (y == 17) expected = "\x80\x7f\x84"_bytes;
            auto actual = pixels.subslice(usize(3 * y), usize(3));
            EXPECT_EQ(actual, expected);
        }
    }
}

TEST(Jpeg, DcOnlyProgressiveSmoothsNeighborsAndCroppedEdges) {
    struct Sample {
        unsigned x, y;
        unsigned sequential, progressive;
    };
    // Libjpeg-turbo 3.1.4.1 output at corners, block transitions and cropped edges.
    constexpr Sample samples[] = {
        { 0, 0, 0x20, 0x09 },   { 18, 0, 0xc6, 0xbe },  { 0, 16, 0xb2, 0x8d },
        { 18, 16, 0x59, 0x91 }, { 7, 7, 0x20, 0x3d },   { 8, 7, 0x6c, 0x44 },
        { 7, 8, 0x4a, 0x3e },   { 8, 8, 0x7c, 0x4c },   { 10, 10, 0x7c, 0x68 },
        { 15, 15, 0x7c, 0x99 }, { 16, 15, 0xdb, 0x9a }, { 15, 16, 0x8c, 0x8b },
        { 16, 16, 0x59, 0x90 },
    };
    auto sequential      = gray_dc_frame(false);
    auto baseline_result = lijpeg::decode(sequential.as_slice());
    ASSERT_TRUE(baseline_result.is_ok());
    auto baseline = baseline_result.unwrap();
    EXPECT_TRUE(baseline.header.mode == lijpeg::Mode::Baseline);

    auto progressive = gray_dc_frame(true);
    auto dc_result   = lijpeg::decode(progressive.as_slice());
    ASSERT_TRUE(dc_result.is_ok());
    auto dc_only = dc_result.unwrap();
    EXPECT_TRUE(dc_only.header.mode == lijpeg::Mode::Progressive);
    EXPECT_EQ(dc_only.pixels.width(), u32(19));
    EXPECT_EQ(dc_only.pixels.height(), u32(17));
    ASSERT_TRUE(dc_only.pixels.format() == licolor::PixelFormat::Gray8);
    auto before = baseline.pixels.bytes();
    auto after  = dc_only.pixels.bytes();
    ASSERT_EQ(before.len(), usize(19 * 17));
    ASSERT_EQ(after.len(), before.len());
    for (auto sample : samples) {
        auto index = usize(sample.y * 19 + sample.x);
        expect_sample_near(before[index], u8(sample.sequential));
        expect_sample_near(after[index], u8(sample.progressive));
    }

    auto no_eoi     = progressive.as_slice().subslice(usize(), progressive.len() - usize(2));
    auto incomplete = lijpeg::decode(no_eoi);
    ASSERT_TRUE(incomplete.is_err());
    EXPECT_TRUE(incomplete.unwrap_err().is_UnexpectedEof());
}
