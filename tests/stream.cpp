#include <rstd/test/gtest.hpp>
import lijpeg;

#include "fixtures.hpp"

using namespace rstd::prelude;
using namespace rstd::literals;

namespace
{
struct Fragmented {
    slice<u8> bytes;
    usize*    position;
    usize     fragment;
    usize     fail_at = usize::MAX;
};
} // namespace

namespace rstd
{
template<>
struct Impl<io::Read, Fragmented> : DefaultInImpl<io::Read, Fragmented> {
    auto read(mut_ref<u8[]> output) -> io::Result<usize> {
        auto& reader   = this->self();
        auto& position = *reader.position;
        if (position >= reader.fail_at)
            return Err(io::Error::from_kind({ io::ErrorKind::BrokenPipe }));
        auto n = rstd::min(output.len(), reader.bytes.len() - position);
        n      = rstd::min(n, reader.fragment);
        n      = rstd::min(n, reader.fail_at - position);
        for (usize i {}; i < n; ++i) output[i] = reader.bytes[position + i];
        position += n;
        return Ok(n);
    }
};
} // namespace rstd

namespace
{
auto stream(slice<u8>            bytes,
            usize&               position,
            usize                fragment,
            lijpeg::DecodeLimits limits = {},
            usize fail_at               = usize::MAX) -> lijpeg::JpegResult<lijpeg::StreamDecoder> {
    auto input = Box<dyn<rstd::io::Read>>::make(Fragmented { bytes, &position, fragment, fail_at });
    return lijpeg::StreamDecoder::open(rstd::move(input), limits, usize(16 * 1024));
}
} // namespace

TEST(JpegStream, BaselineRowsMatchFullDecodeAcrossShortReads) {
    using namespace jpeg_fixtures;
    for (auto bytes :
         { gray_baseline, gray_pixel, ycbcr420_restart, ycbcr444_baseline, rgb_baseline }) {
        auto original = lijpeg::decode(bytes);
        ASSERT_TRUE(original.is_ok());
        auto  full = original.unwrap();
        usize position {};
        auto opened = stream(bytes,
                             position,
                             usize(1),
                             { .max_coefficient_bytes = usize(4096), .max_output_bytes = usize() });
        ASSERT_TRUE(opened.is_ok());
        auto reader = opened.unwrap();
        ASSERT_TRUE(reader.supports_rows());
        EXPECT_LT(position, bytes.len());
        const auto header = reader.info();
        auto       output =
            licolor::PixelBuffer::make(header.width, u32(1), header.pixel_format(), usize(1024));
        ASSERT_TRUE(output.is_ok());
        auto row = output.unwrap();
        for (u32 y {}; y < header.height; ++y) {
            ASSERT_TRUE(reader.read_row(row.view_mut().bytes).is_ok());
            EXPECT_EQ(row.bytes(), full.pixels.view().row(y).unwrap());
            const auto usage = reader.buffer_usage();
            EXPECT_LE(usage.coefficient_bytes, usize(4096));
            EXPECT_LE(usage.input_bytes + usage.coefficient_bytes + usage.sample_bytes,
                      usize(16 * 1024));
        }
        ASSERT_TRUE(reader.finish().is_ok());
        EXPECT_TRUE(reader.finish().is_ok());
        EXPECT_EQ(position, bytes.len());
        EXPECT_EQ(reader.buffer_usage().coefficient_bytes, usize());
        EXPECT_EQ(reader.buffer_usage().sample_bytes, usize());
        EXPECT_TRUE(reader.read_row(row.view_mut().bytes).unwrap_err().is_InvalidState());
    }
}

TEST(JpegStream, ProgressiveAndSeparatedBaselineUsePreparedFullDecode) {
    for (auto bytes : { jpeg_fixtures::ycbcr420_progressive, jpeg_fixtures::ycbcr422_multiscan }) {
        auto full = lijpeg::decode(bytes);
        ASSERT_TRUE(full.is_ok());
        auto  expected = full.unwrap();
        usize position {};
        auto  opened = stream(bytes, position, usize(3));
        ASSERT_TRUE(opened.is_ok());
        auto reader = opened.unwrap();
        EXPECT_FALSE(reader.supports_rows());
        EXPECT_LT(position, bytes.len());
        auto decoded = rstd::move(reader).decode();
        ASSERT_TRUE(decoded.is_ok());
        auto output = decoded.unwrap();
        EXPECT_EQ(output.pixels.bytes(), expected.pixels.bytes());
        EXPECT_EQ(position, bytes.len());
    }
}

TEST(JpegStream, FinishDetectsRestartEoiAndReadFailures) {
    const auto bytes = jpeg_fixtures::ycbcr420_restart;
    Vec<u8>    damaged;
    damaged.extend_from_slice(bytes);
    bool changed = false;
    for (usize i(1); i < bytes.len(); ++i) {
        if (bytes[i - usize(1)] == u8(0xff) && bytes[i] == u8(0xd0)) {
            damaged[i] = u8(0xd3);
            changed    = true;
            break;
        }
    }
    ASSERT_TRUE(changed);
    usize position {};
    auto  restarted = stream(damaged.as_slice(), position, usize(1));
    ASSERT_TRUE(restarted.is_ok());
    auto wrong = restarted.unwrap().finish();
    ASSERT_TRUE(wrong.is_err());
    EXPECT_TRUE(wrong.unwrap_err().is_InvalidData());

    position       = usize();
    auto truncated = stream(bytes.subslice(usize(), bytes.len() - usize(2)), position, usize(2));
    ASSERT_TRUE(truncated.is_ok());
    auto no_eoi = truncated.unwrap().finish();
    ASSERT_TRUE(no_eoi.is_err());
    EXPECT_TRUE(no_eoi.unwrap_err().is_UnexpectedEof());

    position           = usize();
    const auto failure = bytes.len() - usize(2);
    auto       broken  = stream(bytes, position, usize(1), {}, failure);
    ASSERT_TRUE(broken.is_ok());
    auto late = broken.unwrap().finish();
    ASSERT_TRUE(late.is_err());
    auto error = late.unwrap_err();
    EXPECT_TRUE(error.is_Io());
    EXPECT_EQ(error.offset(), failure);
}
