#include <rstd/test/gtest.hpp>
import lijpeg;
import rstd;

using namespace rstd::prelude;
using licolor::PixelFormat;
using licolor::PixelView;

namespace
{
auto encode(PixelView view, lijpeg::EncodeOptions options = {}) -> lijpeg::JpegResult<Vec<u8>> {
    auto cursor = rstd::io::Cursor(Vec<u8>());
    auto sink   = dyn<rstd::io::Write>::from_ref(cursor);
    auto result = lijpeg::encode(view, sink, options);
    if (! result) return Err(result.unwrap_err());
    return Ok(cursor.into_inner());
}
} // namespace

TEST(JpegEncoder, OddSizeAndStride) {
    Vec<u8> data;
    data.resize(usize(19 * 72), u8(0));
    for (unsigned y = 0; y < 19; ++y) {
        for (unsigned x = 0; x < 17; ++x) {
            const auto offset       = usize(y * 72 + x * 4);
            data[offset]            = u8(230);
            data[offset + usize(1)] = u8(45);
            data[offset + usize(2)] = u8(87);
            data[offset + usize(3)] = u8(255);
        }
    }
    const PixelView pixels { u32(17), u32(19), PixelFormat::Rgba8, usize(72), data.as_slice() };
    auto            encoded = encode(pixels).unwrap();
    auto            decoded = lijpeg::decode(encoded.as_slice(), { .require_eof = true }).unwrap();
    EXPECT_TRUE(decoded.header.mode == lijpeg::Mode::Baseline);
    EXPECT_TRUE(decoded.header.color == lijpeg::ColorModel::YCbCr);
    EXPECT_EQ(decoded.header.width, u32(17));
    EXPECT_EQ(decoded.header.height, u32(19));
    const auto bytes = decoded.pixels.bytes();
    for (usize i {}; i < bytes.len(); i += usize(3)) {
        EXPECT_LE((i32(bytes[i].to_primitive()) - i32(230)).abs(), i32(3));
        EXPECT_LE((i32(bytes[i + usize(1)].to_primitive()) - i32(45)).abs(), i32(3));
        EXPECT_LE((i32(bytes[i + usize(2)].to_primitive()) - i32(87)).abs(), i32(3));
    }
    data[usize(18 * 72 + 16 * 4 + 3)] = u8(254);
    EXPECT_TRUE(encode(pixels).unwrap_err().is_Unsupported());
    EXPECT_EQ(encode(pixels, { .alpha = lijpeg::AlphaMode::Ignore }).unwrap(), encoded);
}

TEST(JpegEncoder, MultipleWritesAndOutputLimit) {
    Vec<u8>  data;
    unsigned state = 123;
    for (unsigned i = 0; i < 257 * 191 * 3; ++i) {
        state = state * 1664525u + 1013904223u;
        data.push(u8(state >> 24));
    }
    const PixelView pixels {
        u32(257), u32(191), PixelFormat::Rgb8, usize(257 * 3), data.as_slice()
    };
    auto encoded = encode(pixels, { .quality = 100 }).unwrap();
    ASSERT_TRUE(encoded.len() > usize(32768));
    auto decoded = lijpeg::decode(encoded.as_slice(), { .require_eof = true });
    ASSERT_TRUE(decoded.is_ok());
    EXPECT_EQ(decoded->header.width, pixels.width);
    EXPECT_EQ(decoded->header.height, pixels.height);
    auto limited = encode(pixels, { .quality = 100, .max_output_bytes = encoded.len() - usize(1) });
    ASSERT_TRUE(limited.is_err());
    EXPECT_TRUE(limited.unwrap_err().is_LimitExceeded());
    EXPECT_EQ(encode(pixels, { .quality = 100, .max_output_bytes = encoded.len() }).unwrap(),
              encoded);
}

TEST(JpegEncoder, InputBounds) {
    array<u8, 3> data { u8(0), u8(128), u8(255) };
    PixelView    view { u32(1), u32(1), PixelFormat::Rgb8, usize(3), data.as_slice() };
    EXPECT_TRUE(encode(view, { .quality = 0 }).unwrap_err().is_InvalidData());
    EXPECT_TRUE(encode(view, { .quality = 101 }).unwrap_err().is_InvalidData());
    auto tiny = encode(view, { .quality = 1 }).unwrap();
    EXPECT_TRUE(lijpeg::decode(tiny.as_slice(), { .require_eof = true }).is_ok());
    view.height = u32(2);
    EXPECT_TRUE(encode(view).unwrap_err().is_InvalidData());
    view.width = u32(65536);
    EXPECT_TRUE(encode(view).unwrap_err().is_InvalidData());
}

namespace
{
struct ShortWriter {
    Vec<u8> bytes;
    usize   fragment { 7 };
    bool    flushed {};
};
} // namespace

namespace rstd
{
template<>
struct Impl<io::Write, ShortWriter> : ImplBase<ShortWriter> {
    auto write(slice<u8> input) -> io::Result<usize> {
        auto&      output = this->self();
        const auto count  = rstd::cmp::min(input.len(), output.fragment);
        output.bytes.extend_from_slice(input.subslice(usize(), count));
        return Ok(count);
    }
    auto flush() -> io::Result<empty> {
        this->self().flushed = true;
        return Ok(empty {});
    }
};
} // namespace rstd

TEST(JpegEncoder, ShortWritesAndStalledSink) {
    const array<u8, 3> data { u8(255), u8(0), u8(0) };
    const PixelView    pixels { u32(1), u32(1), PixelFormat::Rgb8, usize(3), data.as_slice() };
    ShortWriter        writer;
    auto               sink = dyn<rstd::io::Write>::from_ref(writer);
    ASSERT_TRUE(lijpeg::encode(pixels, sink).is_ok());
    EXPECT_TRUE(writer.flushed);
    EXPECT_EQ(writer.bytes, encode(pixels).unwrap());
    ShortWriter stalled { .fragment = usize() };
    auto        blocked = dyn<rstd::io::Write>::from_ref(stalled);
    auto        failed  = lijpeg::encode(pixels, blocked);
    ASSERT_TRUE(failed.is_err());
    EXPECT_TRUE(failed.unwrap_err().is_Io());
    EXPECT_FALSE(stalled.flushed);
}
