#include <rstd/test/gtest.hpp>
import lijpeg;

#include "fixtures.hpp"

using namespace rstd::prelude;
using namespace rstd::literals;

namespace
{
struct Fragmented {
    slice<u8>      bytes;
    mut_ref<usize> position;
    usize          fragment;
    usize          fail_at = usize::MAX;
};
} // namespace

namespace rstd
{
template<>
struct Impl<io::Read, Fragmented> : DefaultInImpl<io::Read, Fragmented> {
    auto read(mut_ref<u8[]> output) -> io::Result<usize> {
        auto& reader   = this->self();
        auto& position = reader.position.get_mut();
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
            lijpeg::DecodeLimits limits  = {},
            usize                fail_at = usize::MAX,
            usize working_bytes = usize(16 * 1024)) -> lijpeg::JpegResult<lijpeg::StreamDecoder> {
    auto input = Box<dyn<rstd::io::Read>>::make(
        Fragmented { bytes, mut_ref<usize>::from_ref(position), fragment, fail_at });
    return lijpeg::StreamDecoder::open(rstd::move(input), limits, working_bytes);
}

auto progressive_refinement_sample() -> Vec<u8> {
    Vec<u8> bytes;
    bytes.extend_from_slice("\xff\xd8\xff\xdb\x00\x43\x00"_bytes);
    bytes.resize(bytes.len() + usize(64), u8(16));
    bytes.extend_from_slice(
        "\xff\xc2\x00\x0b\x08\x00\x08\x00\x18\x01\x01\x11\x00"
        "\xff\xc4\x00\x2b\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        "\x10\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\xf0\x00\x10\x11"
        "\xa1"
        "\xff\xdd\x00\x04\x00\x02"
        "\xff\xda\x00\x08\x01\x01\x00\x00\x00\x00\x3f\xff\xd0\x7f"
        "\xff\xda\x00\x08\x01\x01\x00\x01\x3f\x02\x10\x32\x4d\x2f\xff\xd0\x15"
        "\xff\xda\x00\x08\x01\x01\x00\x01\x3f\x21\x34\x5b\xff\xd0\x5f"
        "\xff\xda\x00\x08\x01\x01\x00\x01\x02\x10\x67\xff\xd0\x4f"
        "\xff\xda\x00\x08\x01\x01\x00\x12\x3f\x10\x6d\xff\xd0\x5f"
        "\xff\xd9"_bytes);
    return bytes;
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

TEST(JpegStream, MultiScanRowsMatchEquivalentScans) {
    using namespace jpeg_fixtures;
    using lijpeg::Scale;
    struct Pair {
        slice<u8> sequential, progressive;
    };
    const Pair cases[] {
        { gray_baseline, gray_progressive },
        { ycbcr444_baseline, ycbcr444_progressive },
        { ycbcr422_multiscan, ycbcr422_progressive },
        { ycbcr420_restart, ycbcr420_progressive },
        { rgb_baseline, rgb_progressive },
    };
    for (const auto& pair : cases) {
        for (auto scale : { Scale::Full, Scale::Half, Scale::Quarter, Scale::Eighth }) {
            usize first_position {}, second_position {};
            auto  first  = stream(pair.sequential, first_position, usize(1)).unwrap();
            auto  second = stream(pair.progressive, second_position, usize(3)).unwrap();
            EXPECT_FALSE(second.supports_rows());
            const auto position = second_position;
            ASSERT_TRUE(first.set_scale(scale).is_ok());
            ASSERT_TRUE(second.set_scale(scale).is_ok());
            EXPECT_EQ(position, second_position);
            EXPECT_TRUE(second.supports_rows());
            const auto header = second.output_info();
            ASSERT_EQ(header.width, first.output_info().width);
            ASSERT_EQ(header.height, first.output_info().height);
            auto row = [&] {
                return licolor::PixelBuffer::make(
                           header.width, u32(1), header.pixel_format(), usize(128))
                    .unwrap();
            };
            auto expected = row(), actual = row();
            for (u32 y {}; y < header.height; ++y) {
                ASSERT_TRUE(first.read_row(expected.view_mut().bytes).is_ok());
                ASSERT_TRUE(second.read_row(actual.view_mut().bytes).is_ok());
                // At 1/8 scale chroma uses the original subsampling in the compact multi-scan path.
                if (scale != Scale::Eighth || pair.sequential != ycbcr420_restart) {
                    EXPECT_EQ(actual.bytes(), expected.bytes());
                }
            }
            EXPECT_TRUE(first.finish().is_ok());
            EXPECT_TRUE(second.finish().is_ok());
            EXPECT_EQ(second.buffer_usage().coefficient_bytes, usize());
        }
    }
}

TEST(JpegStream, ProgressiveEighthRowsKeepOnlyDcAndRefinementPositions) {
    // 10000 x 5000 gray, one zero DC code and one AC EOB per block.
    Vec<u8> bytes;
    bytes.extend_from_slice("\xff\xd8\xff\xdb\x00\x43\x00"_bytes);
    bytes.resize(bytes.len() + usize(64), u8(1));
    bytes.extend_from_slice("\xff\xc2\x00\x0b\x08\x13\x88\x27\x10\x01\x01\x11\x00"
                            "\xff\xc4\x00\x26"_bytes);
    for (const auto table : { u8(0), u8(16) }) {
        bytes.push(u8(table));
        bytes.push(u8(1));
        bytes.resize(bytes.len() + usize(16), u8());
    }
    constexpr usize blocks(1250 * 625);
    for (auto scan : { "\xff\xda\x00\x08\x01\x01\x00\x00\x00\x00"_bytes,
                       "\xff\xda\x00\x08\x01\x01\x00\x01\x3f\x00"_bytes }) {
        bytes.extend_from_slice(scan);
        bytes.resize(bytes.len() + blocks / usize(8), u8());
        bytes.push(u8(0x3f));
    }
    bytes.extend_from_slice("\xff\xd9"_bytes);
    constexpr auto peak = blocks * usize(sizeof(rstd::int32_t) + sizeof(rstd::uint64_t));
    for (const auto shortage : { usize(), usize(1) }) {
        usize position {};
        auto  decoder = stream(bytes.as_slice(),
                               position,
                               usize(3072),
                               { .max_coefficient_bytes = peak - shortage,
                                 .max_output_bytes      = usize(),
                                 .require_eof           = true },
                               usize::MAX,
                               usize(10 * 1024 * 1024))
                            .unwrap();
        ASSERT_TRUE(decoder.set_scale(lijpeg::Scale::Eighth).is_ok());
        ASSERT_EQ(decoder.output_info().width, u32(1250));
        ASSERT_EQ(decoder.output_info().height, u32(625));
        if (shortage != usize()) {
            auto limited = decoder.finish();
            ASSERT_TRUE(limited.is_err());
            EXPECT_TRUE(limited.unwrap_err().is_LimitExceeded());
            continue;
        }
        array<u8, 1250> row;
        for (unsigned y = 0; y < 625; ++y) {
            ASSERT_TRUE(decoder.read_row(row.as_mut_slice()).is_ok());
            EXPECT_EQ(row[usize(y)], u8(128));
        }
        EXPECT_EQ(decoder.buffer_usage().coefficient_bytes, blocks * usize(sizeof(rstd::int32_t)));
        ASSERT_TRUE(decoder.finish().is_ok());
        EXPECT_EQ(position, bytes.len());
    }
}

TEST(JpegStream, Progressive420RowsFitUhdWorkingLimit) {
    Vec<u8> bytes;
    bytes.extend_from_slice("\xff\xd8\xff\xdb\x00\x43\x00"_bytes);
    bytes.resize(bytes.len() + usize(64), u8(1));
    bytes.extend_from_slice(
        "\xff\xc2\x00\x11\x08\x08\x70\x0f\x00\x03\x01\x22\x00\x02\x11\x00\x03\x11\x00"
        "\xff\xc4\x00\x26"_bytes);
    for (const auto table : { u8(0), u8(16) }) {
        bytes.push(u8(table));
        bytes.push(u8(1));
        bytes.resize(bytes.len() + usize(16), u8());
    }
    constexpr usize mcus(240 * 135);
    bytes.extend_from_slice("\xff\xda\x00\x0c\x03\x01\x00\x02\x00\x03\x00\x00\x00\x00"_bytes);
    bytes.resize(bytes.len() + mcus * usize(6) / usize(8), u8());
    for (unsigned c = 1; c <= 3; ++c) {
        bytes.extend_from_slice("\xff\xda\x00\x08\x01"_bytes);
        bytes.push(u8(c));
        bytes.extend_from_slice("\x00\x01\x3f\x00"_bytes);
        bytes.resize(bytes.len() + mcus * usize(c == 1 ? 4 : 1) / usize(8), u8());
    }
    bytes.extend_from_slice("\xff\xd9"_bytes);
    usize position {};
    auto  decoder = stream(bytes.as_slice(),
                           position,
                           usize(3072),
                           { .max_output_bytes = usize(), .account_fixed_working_bytes = true },
                           usize::MAX,
                           usize(64 * 1024 * 1024))
                        .unwrap();
    ASSERT_TRUE(decoder.set_scale(lijpeg::Scale::Half).is_ok());
    ASSERT_TRUE(decoder.reserve_working_bytes(usize(2 * 1024 * 1024)).is_ok());
    ASSERT_EQ(decoder.output_info().width, u32(1920));
    ASSERT_EQ(decoder.output_info().height, u32(1080));
    array<u8, 1920 * 3> row;
    for (unsigned y = 0; y < 1080; ++y) {
        ASSERT_TRUE(decoder.read_row(row.as_mut_slice()).is_ok());
        EXPECT_EQ(row[usize(y)], u8(128));
    }
    EXPECT_EQ(decoder.buffer_usage().coefficient_bytes,
              mcus * usize(6 * 64 * sizeof(rstd::int32_t)));
    ASSERT_TRUE(decoder.finish().is_ok());
}

TEST(JpegStream, MultiScanEighthChecksAllScansAndEoi) {
    auto sample = progressive_refinement_sample();
    for (const auto bytes : { sample.as_slice(), jpeg_fixtures::ycbcr420_progressive }) {
        Vec<u8> extended;
        extended.extend_from_slice(bytes);
        extended.push(u8(0));
        for (const auto length : { bytes.len() - usize(1), bytes.len(), bytes.len() + usize(1) }) {
            usize position {};
            auto  decoder = stream(extended.as_slice().subslice(usize(), length),
                                   position,
                                   usize(1),
                                   { .require_eof = true })
                                .unwrap();
            ASSERT_TRUE(decoder.set_scale(lijpeg::Scale::Eighth).is_ok());
            EXPECT_EQ(decoder.finish().is_ok(), length == bytes.len());
        }
    }
}

TEST(JpegStream, ProgressiveRefinementMasksMatchFallbackAcrossBandsAndRestarts) {
    auto                       bytes             = progressive_refinement_sample();
    constexpr auto             coefficient_bytes = usize(3 * 64 * sizeof(rstd::int32_t));
    const lijpeg::DecodeLimits fallback { .max_coefficient_bytes = coefficient_bytes };
    auto                       indexed = lijpeg::decode(bytes.as_slice());
    ASSERT_TRUE(indexed.is_ok());
    auto scalar = lijpeg::decode(bytes.as_slice(), fallback);
    ASSERT_TRUE(scalar.is_ok());
    EXPECT_EQ(indexed->pixels.bytes(), scalar->pixels.bytes());
    // The first block ends with AC coefficients {1: 6, 2: -5, 20: 7, 21: -3, 63: -6}.
    EXPECT_EQ(indexed->pixels.view().row(u32()).unwrap(),
              "\x8a\x8b\x7f\x82\x72\x74\x69\x6a\x80\x80\x80\x80"
              "\x80\x80\x80\x80\x91\x8e\x89\x83\x7d\x77\x72\x6f"_bytes);

    usize                      position {};
    const lijpeg::DecodeLimits exact { .max_input_bytes = bytes.len(), .require_eof = true };
    auto                       opened = stream(bytes.as_slice(), position, usize(1), exact);
    ASSERT_TRUE(opened.is_ok());
    auto       decoder = opened.unwrap();
    const auto working_bytes =
        decoder.buffer_usage().input_bytes + coefficient_bytes + indexed->pixels.bytes().len();
    ASSERT_TRUE(decoder.reserve_working_bytes(usize(16 * 1024) - working_bytes).is_ok());
    auto streamed = rstd::move(decoder).decode();
    ASSERT_TRUE(streamed.is_ok());
    EXPECT_EQ(streamed->pixels.bytes(), indexed->pixels.bytes());
    EXPECT_EQ(position, bytes.len());

    auto reject = [&](slice<u8> candidate, bool truncated) {
        auto fast = lijpeg::decode(candidate);
        auto slow = lijpeg::decode(candidate, fallback);
        ASSERT_TRUE(fast.is_err());
        ASSERT_TRUE(slow.is_err());
        auto fast_error = fast.unwrap_err();
        auto slow_error = slow.unwrap_err();
        if (truncated) {
            EXPECT_TRUE(fast_error.is_UnexpectedEof());
            EXPECT_TRUE(slow_error.is_UnexpectedEof());
        } else {
            EXPECT_TRUE(fast_error.is_InvalidData());
            EXPECT_TRUE(slow_error.is_InvalidData());
        }
        EXPECT_EQ(fast_error.offset(), slow_error.offset());
    };
    reject(bytes.as_slice().subslice(usize(), usize(177)), true);
    bytes[usize(179)] = u8(0xd3);
    reject(bytes.as_slice(), false);
    bytes[usize(179)] = u8(0xd0);
    bytes[usize(191)] = u8(0x2f);
    reject(bytes.as_slice(), false);
}

TEST(JpegStream, ProgressiveRefinementFallsBackOnMaskAllocationFailure) {
    using rstd::alloc::BudgetAllocator;
    using rstd::alloc::SharedAllocator;

    auto    bytes = progressive_refinement_sample();
    Vec<u8> with_large_marker;
    with_large_marker.extend_from_slice(bytes.as_slice().subslice(usize(), usize(166)));
    with_large_marker.extend_from_slice("\xff\xe0\x10\x06"_bytes);
    with_large_marker.resize(with_large_marker.len() + usize(4100), u8());
    with_large_marker.extend_from_slice(
        bytes.as_slice().subslice(usize(166), bytes.len() - usize(166)));
    auto decode = [](slice<u8>                input,
                     const BudgetAllocator<>& working) -> lijpeg::JpegResult<lijpeg::Image> {
        usize position {};
        auto  opened = lijpeg::StreamDecoder::open(
            Fragmented { input, mut_ref<usize>::from_ref(position), usize(1) },
            { .max_input_bytes = input.len() },
            usize(16 * 1024),
            SharedAllocator::make(working.clone()));
        if (opened.is_err()) return Err(opened.unwrap_err());
        auto decoder  = opened.unwrap();
        auto reserved = decoder.reserve_working_bytes(usize());
        if (reserved.is_err()) return Err(reserved.unwrap_err());
        return rstd::move(decoder).decode();
    };

    for (auto input : { bytes.as_slice(), with_large_marker.as_slice() }) {
        auto generous = BudgetAllocator<>::try_make(usize(128 * 1024)).unwrap();
        auto indexed  = decode(input, generous);
        ASSERT_TRUE(indexed.is_ok());
        auto constrained = BudgetAllocator<>::try_make(generous.statistics().peak_bytes -
                                                       usize(3 * sizeof(rstd::uint64_t)))
                               .unwrap();
        auto fallback    = decode(input, constrained);
        ASSERT_TRUE(fallback.is_ok());
        EXPECT_EQ(constrained.statistics().failures, usize(1));
        EXPECT_EQ(constrained.statistics().live_bytes, usize());
        EXPECT_EQ(fallback->pixels.bytes(), indexed->pixels.bytes());
    }
}

TEST(JpegStream, ReducedIdctRowsRoundUpAndReusePreparedHeader) {
    const auto bytes = jpeg_fixtures::gray_baseline;
    struct Case {
        lijpeg::Scale scale;
        u32           width, height;
        slice<u8>     first_row;
    };
    // First rows from libjpeg-turbo 3.1.4.1 using JDCT_ISLOW.
    const Case cases[] {
        { lijpeg::Scale::Half,
          u32(12),
          u32(9),
          "\x18\x3f\x86\xd5\x61\xb6\x9c\x7a\x5d\x6f\x57\x85"_bytes },
        { lijpeg::Scale::Quarter, u32(6), u32(5), "\x4b\x8f\x94\x8d\x65\x86"_bytes },
        { lijpeg::Scale::Eighth, u32(3), u32(3), "\x88\x9a\x7b"_bytes },
    };
    usize previous_samples = usize::MAX;
    for (const auto& test : cases) {
        usize position {};
        auto  opened = stream(bytes, position, usize(1), { .max_output_bytes = usize() });
        ASSERT_TRUE(opened.is_ok());
        auto       decoder      = opened.unwrap();
        const auto after_header = position;
        ASSERT_TRUE(decoder.set_scale(test.scale).is_ok());
        EXPECT_EQ(position, after_header);
        EXPECT_EQ(decoder.info().width, u32(23));
        EXPECT_EQ(decoder.info().height, u32(17));
        const auto info = decoder.output_info();
        ASSERT_EQ(info.width, test.width);
        ASSERT_EQ(info.height, test.height);
        auto output =
            licolor::PixelBuffer::make(info.width, u32(1), info.pixel_format(), usize(12));
        ASSERT_TRUE(output.is_ok());
        auto row = output.unwrap();
        ASSERT_TRUE(decoder.read_row(row.view_mut().bytes).is_ok());
        for (usize x {}; x < test.first_row.len(); ++x) {
            const auto error =
                int(row.bytes()[x].to_primitive()) - int(test.first_row[x].to_primitive());
            EXPECT_GE(error, -1);
            EXPECT_LE(error, 1);
        }
        const auto samples = decoder.buffer_usage().sample_bytes;
        EXPECT_LT(samples, previous_samples);
        previous_samples = samples;
        auto late        = decoder.set_scale(lijpeg::Scale::Full);
        ASSERT_TRUE(late.is_err());
        EXPECT_TRUE(late.unwrap_err().is_InvalidState());
        for (u32 y(1); y < info.height; ++y)
            ASSERT_TRUE(decoder.read_row(row.view_mut().bytes).is_ok());
        EXPECT_TRUE(decoder.read_row(row.view_mut().bytes).unwrap_err().is_InvalidState());
        EXPECT_TRUE(decoder.finish().is_ok());
        EXPECT_EQ(position, bytes.len());
    }
}

TEST(JpegStream, EighthScaleChargesOnlyRequiredCoefficients) {
    struct Case {
        slice<u8> bytes;
        usize     coefficients;
    };
    const Case cases[] {
        { jpeg_fixtures::gray_baseline, usize(3 * sizeof(rstd::int32_t)) },
        { jpeg_fixtures::ycbcr420_restart, usize((8 + 4 * 64) * sizeof(rstd::int32_t)) },
    };
    for (const auto& test : cases) {
        for (const auto shortage : { usize(), usize(1) }) {
            usize position {};
            auto  opened = stream(test.bytes,
                                  position,
                                  usize(1),
                                  { .max_coefficient_bytes = test.coefficients - shortage });
            ASSERT_TRUE(opened.is_ok());
            auto decoder = opened.unwrap();
            ASSERT_TRUE(decoder.set_scale(lijpeg::Scale::Eighth).is_ok());
            const auto info = decoder.output_info();
            auto       output =
                licolor::PixelBuffer::make(info.width, u32(1), info.pixel_format(), usize(64));
            ASSERT_TRUE(output.is_ok());
            auto row  = output.unwrap();
            auto read = decoder.read_row(row.view_mut().bytes);
            if (shortage != usize()) {
                ASSERT_TRUE(read.is_err());
                EXPECT_TRUE(read.unwrap_err().is_LimitExceeded());
                continue;
            }
            ASSERT_TRUE(read.is_ok());
            EXPECT_EQ(decoder.buffer_usage().coefficient_bytes, test.coefficients);
            ASSERT_TRUE(decoder.finish().is_ok());
            EXPECT_EQ(decoder.buffer_usage().coefficient_bytes, usize());
            EXPECT_EQ(position, test.bytes.len());
        }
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
    auto scaled = truncated.unwrap();
    ASSERT_TRUE(scaled.set_scale(lijpeg::Scale::Quarter).is_ok());
    auto no_eoi = scaled.finish();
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

TEST(JpegStream, EntropyRefillPreservesScanBoundaryAndOffsets) {
    auto verify = [](slice<u8> bytes, usize offset, bool truncated) {
        auto check = [&](const lijpeg::Error& error) {
            EXPECT_EQ(error.offset(), offset);
            EXPECT_TRUE(truncated ? error.is_UnexpectedEof() : error.is_InvalidData());
        };
        auto frame = lijpeg::decode(bytes);
        ASSERT_TRUE(frame.is_err());
        check(frame.unwrap_err());
        for (const auto fragment : { usize(1), usize(4096) }) {
            for (const auto scale : { lijpeg::Scale::Full, lijpeg::Scale::Eighth }) {
                usize position {};
                auto  opened = stream(bytes, position, fragment);
                ASSERT_TRUE(opened.is_ok());
                auto decoder = opened.unwrap();
                ASSERT_TRUE(decoder.set_scale(scale).is_ok());
                auto finished = decoder.finish();
                ASSERT_TRUE(finished.is_err());
                check(finished.unwrap_err());
            }
        }
    };

    const auto pixel = jpeg_fixtures::gray_pixel;
    const auto eoi   = pixel.len() - usize(2);
    for (auto extra :
         { "\x7f\x00\xa5"_bytes, "\x7f\x00\xa5\x11\x22\x33\x44\x55"_bytes, "\xff\x00"_bytes }) {
        Vec<u8> bytes;
        bytes.extend_from_slice(pixel.subslice(usize(), eoi));
        bytes.extend_from_slice(extra);
        bytes.extend_from_slice(pixel.subslice(eoi, usize(2)));
        verify(bytes.as_slice(), eoi, false);
    }

    const auto stuffed = jpeg_fixtures::gray_baseline;
    usize      marker {};
    while (marker + usize(1) < stuffed.len() &&
           (stuffed[marker] != u8(0xff) || stuffed[marker + usize(1)] != u8())) {
        ++marker;
    }
    ASSERT_LT(marker + usize(1), stuffed.len());
    verify(stuffed.subslice(usize(), marker + usize(1)), marker, true);
}

TEST(JpegStream, ExposesIccMarkerAndChecksExactEoi) {
    for (auto bytes : { jpeg_fixtures::gray_baseline, jpeg_fixtures::gray_progressive }) {
        Vec<u8> tagged;
        // APP2 includes a deliberately large payload to exercise skipping it after the prefix.
        tagged.extend_from_slice("\xff\xd8\xff\xe2\x20\x02"_bytes);
        tagged.extend_from_slice("ICC_PROFILE\0"_bytes);
        tagged.resize(usize(8198), u8());
        tagged.extend_from_slice(bytes.subslice(usize(2), bytes.len() - usize(2)));

        const lijpeg::DecodeLimits exact { .max_input_bytes = tagged.len(), .require_eof = true };
        auto                       slice_decoded = lijpeg::decode(tagged.as_slice(), exact);
        ASSERT_TRUE(slice_decoded.is_ok());
        EXPECT_TRUE(slice_decoded.unwrap().header.has_icc_profile);
        usize position {};
        auto  opened = stream(tagged.as_slice(), position, usize(7), exact);
        ASSERT_TRUE(opened.is_ok());
        auto decoder = opened.unwrap();
        EXPECT_TRUE(decoder.info().has_icc_profile);
        EXPECT_LE(decoder.buffer_usage().input_bytes, usize(4096));
        if (decoder.supports_rows()) {
            ASSERT_TRUE(decoder.finish().is_ok());
        } else {
            ASSERT_TRUE(rstd::move(decoder).decode().is_ok());
        }

        tagged.push(u8(1));
        const lijpeg::DecodeLimits trailing { .max_input_bytes = tagged.len(),
                                              .require_eof     = true };
        EXPECT_TRUE(lijpeg::decode(tagged.as_slice()).is_ok());
        EXPECT_TRUE(lijpeg::decode(tagged.as_slice(), trailing).unwrap_err().is_InvalidData());
        position    = usize();
        auto suffix = stream(tagged.as_slice(), position, usize(1), trailing);
        ASSERT_TRUE(suffix.is_ok());
        auto trailing_decoder = suffix.unwrap();
        if (trailing_decoder.supports_rows()) {
            EXPECT_TRUE(trailing_decoder.finish().unwrap_err().is_InvalidData());
        } else {
            EXPECT_TRUE(rstd::move(trailing_decoder).decode().unwrap_err().is_InvalidData());
        }
    }
}

TEST(JpegStream, ProgressiveBandsPreserveSmoothedEdgesAndFitWorkingBudget) {
    Vec<u8> bytes;
    bytes.extend_from_slice("\xff\xd8\xff\xdb\x00\x43\x00"_bytes);
    bytes.resize(bytes.len() + usize(64), u8(8));
    bytes.extend_from_slice(
        "\xff\xc2\x00\x11\x08\x00\x41\x00\x11\x03\x01\x22\x00\x02\x11\x00\x03\x11\x00"
        "\xff\xc4\x00\x1f\x00\x00\x00\x00\x0c\x00\x00\x00\x00\x00\x00\x00\x00"
        "\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b"
        "\xff\xda\x00\x0c\x03\x01\x00\x02\x00\x03\x00\x00\x00\x00"
        "\x72\x2b\x42\x16\xec\xc3\x40\x0b\x42\xd6\xeb\x45\xa3\x16\xba\x46\x5e\x90\x41"
        "\xe5\xd1\x0b\xd5\xba\xdd\xdc\xb4\x08\x0d\x19\x93\x29\x8d\x02\x33\x46\xba\x5d"
        "\x3a\x76\x99\x54\xd4\xa3\x23\x2c\x9a\x64\x08\x4c\x5e\xc2\x03\xf2\x6b\x14\x8d"
        "\x7a\x1c\x68\x41\xdb\x58\xaa\x6b\xda\x08\x43\xff\xd9"_bytes);

    auto original = lijpeg::decode(bytes.as_slice());
    ASSERT_TRUE(original.is_ok());
    ASSERT_EQ(original->header.width, u32(17));
    ASSERT_EQ(original->header.height, u32(65));
    struct Sample {
        unsigned  x, y;
        slice<u8> rgb;
    };
    constexpr Sample expected[] {
        { 0, 15, "\x57\x1a\x00"_bytes },  { 0, 16, "\x59\x1a\x00"_bytes },
        { 8, 31, "\xbf\x2b\x45"_bytes },  { 8, 32, "\xbf\x29\x44"_bytes },
        { 16, 47, "\xde\x90\xce"_bytes }, { 16, 48, "\xd5\x9a\xd4"_bytes },
        { 16, 63, "\x7c\xa7\xeb"_bytes }, { 16, 64, "\x72\x98\xdf"_bytes },
    };
    const auto pixels = original->pixels.bytes();
    for (const auto& sample : expected)
        EXPECT_EQ(pixels.subslice(usize((sample.y * 17 + sample.x) * 3), usize(3)), sample.rgb);

    constexpr usize budget(32 * 1024);
    constexpr usize coefficients(2 * 5 * 6 * 64 * sizeof(rstd::int32_t));
    constexpr usize samples(3 * (17 * 16 + 2 * 9 * 8));
    for (auto shortage : { usize(), usize(1) }) {
        usize position {};
        auto  opened = stream(bytes.as_slice(), position, usize(3), {}, usize::MAX, budget);
        ASSERT_TRUE(opened.is_ok());
        auto       decoder = opened.unwrap();
        const auto needed =
            decoder.buffer_usage().input_bytes + coefficients + samples + pixels.len();
        ASSERT_TRUE(decoder.reserve_working_bytes(budget - needed + shortage).is_ok());
        auto decoded = rstd::move(decoder).decode();
        if (shortage == usize()) {
            ASSERT_TRUE(decoded.is_ok());
            EXPECT_EQ(decoded->pixels.bytes(), pixels);
            EXPECT_EQ(position, bytes.len());
        } else {
            ASSERT_TRUE(decoded.is_err());
            EXPECT_TRUE(decoded.unwrap_err().is_LimitExceeded());
        }
    }
}

TEST(JpegStream, ReservationCountsFullDecodeOutputAndCoefficientsTogether) {
    const auto bytes = jpeg_fixtures::gray_progressive;
    for (auto shortage : { usize(), usize(1) }) {
        usize position {};
        auto  opened = stream(bytes, position, usize(3));
        ASSERT_TRUE(opened.is_ok());
        auto       decoder = opened.unwrap();
        const auto header  = decoder.info();
        const auto width   = usize(header.width.to_primitive());
        const auto height  = usize(header.height.to_primitive());
        const auto blocks  = ((width + usize(7)) / usize(8)) * ((height + usize(7)) / usize(8));
        const auto needed =
            decoder.buffer_usage().input_bytes + blocks * usize(64 * 4) + width * height;
        ASSERT_TRUE(decoder.reserve_working_bytes(usize(16 * 1024) - needed + shortage).is_ok());
        auto decoded = rstd::move(decoder).decode();
        if (shortage == usize()) {
            EXPECT_TRUE(decoded.is_ok());
        } else {
            ASSERT_TRUE(decoded.is_err());
            EXPECT_TRUE(decoded.unwrap_err().is_LimitExceeded());
        }
    }
}

TEST(JpegStream, WorkingLimitCanIncludeDecoderState) {
    const auto bytes = jpeg_fixtures::gray_baseline;
    usize      position {};
    auto       uncharged = stream(bytes, position, usize(1), {}, usize::MAX, usize(1024));
    ASSERT_TRUE(uncharged.is_ok());

    position = usize();
    const lijpeg::DecodeLimits limits { .account_fixed_working_bytes = true };
    auto too_small = stream(bytes, position, usize(1), limits, usize::MAX, usize(1024));
    ASSERT_TRUE(too_small.is_err());
    EXPECT_TRUE(too_small.unwrap_err().is_LimitExceeded());
    EXPECT_EQ(position, usize());

    auto charged = stream(bytes, position, usize(1), limits, usize::MAX, usize(256 * 1024));
    ASSERT_TRUE(charged.is_ok());
    auto decoder = charged.unwrap();
    ASSERT_TRUE(decoder.reserve_working_bytes(usize(1024)).is_ok());
    EXPECT_TRUE(decoder.finish().is_ok());
}

TEST(JpegStream, BaselineMaterializationUsesRowStorageAndSeparateOutputAllocator) {
    using rstd::alloc::BudgetAllocator;
    using rstd::alloc::SharedAllocator;

    const auto bytes = jpeg_fixtures::ycbcr420_restart;
    Vec<u8>    extended;
    extended.extend_from_slice(bytes);
    usize sof {};
    for (usize i(1); i < extended.len(); ++i)
        if (extended[i - usize(1)] == u8(0xff) && extended[i] == u8(0xc0)) {
            sof = i;
            break;
        }
    ASSERT_NE(sof, usize());
    extended[sof]  = u8(0xc1);
    auto reference = lijpeg::decode(extended.as_slice());
    ASSERT_TRUE(reference.is_ok());

    auto slice = lijpeg::decode(bytes);
    ASSERT_TRUE(slice.is_ok());
    EXPECT_EQ(slice->pixels.bytes(), reference->pixels.bytes());

    usize row_peak {};
    for (auto reserve : { false, true }) {
        auto work   = BudgetAllocator<>::try_make(usize(128 * 1024)).unwrap();
        auto output = BudgetAllocator<>::try_make(usize(4096)).unwrap();
        {
            usize position {};
            auto  opened = lijpeg::StreamDecoder::open(
                Fragmented { bytes, mut_ref<usize>::from_ref(position), usize(1) },
                {},
                usize(16 * 1024),
                SharedAllocator::make(work.clone()));
            ASSERT_TRUE(opened.is_ok());
            auto decoder = opened.unwrap();
            ASSERT_TRUE(decoder.supports_rows());
            if (reserve) ASSERT_TRUE(decoder.reserve_working_bytes(usize()).is_ok());
            auto decoded = rstd::move(decoder).decode(SharedAllocator::make(output.clone()));
            ASSERT_TRUE(decoded.is_ok());
            EXPECT_EQ(decoded->pixels.bytes(), reference->pixels.bytes());
            EXPECT_EQ(position, bytes.len());
            EXPECT_EQ(output.statistics().live_bytes, decoded->pixels.bytes().len());
            if (reserve)
                EXPECT_LT(row_peak, work.statistics().peak_bytes);
            else
                row_peak = work.statistics().peak_bytes;
        }
        EXPECT_EQ(work.statistics().live_bytes, usize());
        EXPECT_EQ(output.statistics().live_bytes, usize());
    }
}

TEST(JpegStream, BaselineMaterializationKeepsFullCoefficientLimitAndScanErrorPriority) {
    const auto bytes             = jpeg_fixtures::ycbcr420_restart;
    const auto coefficient_bytes = usize(2 * 2 * 6 * 64 * sizeof(rstd::int32_t));
    const auto exact = lijpeg::DecodeLimits { .max_coefficient_bytes = coefficient_bytes };
    EXPECT_TRUE(lijpeg::decode(bytes, exact).is_ok());
    const auto smaller =
        lijpeg::DecodeLimits { .max_coefficient_bytes = coefficient_bytes - usize(1) };
    auto rejected = lijpeg::decode(bytes, smaller);
    ASSERT_TRUE(rejected.is_err());
    EXPECT_TRUE(rejected.unwrap_err().is_LimitExceeded());
    usize position {};
    auto  opened = stream(bytes, position, usize(1), smaller);
    ASSERT_TRUE(opened.is_ok());
    const auto after_header = position;
    auto       decoder      = opened.unwrap();
    auto       streamed     = rstd::move(decoder).decode();
    ASSERT_TRUE(streamed.is_err());
    EXPECT_TRUE(streamed.unwrap_err().is_LimitExceeded());
    EXPECT_EQ(position, after_header);

    const auto output_limit = lijpeg::DecodeLimits { .max_output_bytes = usize(1) };
    auto       oversized    = lijpeg::decode(bytes, output_limit);
    ASSERT_TRUE(oversized.is_err());
    EXPECT_TRUE(oversized.unwrap_err().is_LimitExceeded());
    const auto truncated = bytes.subslice(usize(), bytes.len() - usize(2));
    auto       malformed = lijpeg::decode(truncated, output_limit);
    ASSERT_TRUE(malformed.is_err());
    EXPECT_TRUE(malformed.unwrap_err().is_UnexpectedEof());
}

TEST(JpegStream, CollectsExifXmpAndIptcDuringHeaderRead) {
    using limediameta::PacketKind;
    Vec<u8> file;
    file.extend_from_slice("\xff\xd8"_bytes);
    auto segment = [&](u8 marker, slice<u8> bytes) {
        file.push(0xff_u8);
        file.push(u8(marker));
        file.extend_from_slice((bytes.len() + 2_usize).as_cast<u16>().to_be_bytes().as_slice());
        file.extend_from_slice(bytes);
    };
    segment(0xe1_u8, "other\0\0"_bytes);
    segment(0xe1_u8,
            "Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0"_bytes);
    segment(0xe1_u8, "http://ns.adobe.com/xap/1.0/\0<x/>"_bytes);
    segment(0xed_u8,
            "Photoshop 3.0\0"
            "8BIM\x04\x01\x02hi\0\0\0\0\x01!\0"
            "8BIM\x04\x04\0\0\0\0\0\x06\x1c\x02\x05\0\x01Q"_bytes);
    const auto jpeg = jpeg_fixtures::gray_pixel;
    file.extend_from_slice(jpeg.subslice(2_usize, jpeg.len() - 2_usize));
    auto  metadata = limediameta::Metadata::collect().unwrap();
    usize position {};
    auto  decoder = stream(file.as_slice(), position, 1_usize, { .metadata = metadata }).unwrap();
    EXPECT_LT(position, file.len());
    auto exif = metadata.exif().unwrap().unwrap();
    EXPECT_EQ(*exif.orientation(), 6_u16);
    EXPECT_EQ(*metadata.bytes(PacketKind::Xmp), "<x/>"_bytes);
    EXPECT_EQ(*metadata.bytes(PacketKind::Iptc), "\x1c\x02\x05\0\x01Q"_bytes);
    ASSERT_TRUE(decoder.finish().is_ok());
    EXPECT_EQ(position, file.len());

    auto copy    = limediameta::Metadata::collect().unwrap();
    auto decoded = lijpeg::decode(file.as_slice(), { .metadata = copy }).unwrap();
    EXPECT_EQ(*copy.bytes(PacketKind::Exif), exif.bytes());
    EXPECT_EQ(decoded.header.width, 1_u32);
    auto small = limediameta::Metadata::collect(25_usize).unwrap();
    EXPECT_TRUE(lijpeg::Decoder::open(file.as_slice(), { .metadata = small })
                    .unwrap_err()
                    .is_LimitExceeded());
}

TEST(JpegStream, CollectsOnlyCompletePhotoshopResourcesAndPreservesIoOffsets) {
    constexpr auto app13       = "\xff\xd8\xff\xed\x00\x1e"
                                 "Photoshop 3.0\0"
                                 "8BIM\x04\x04\0\0\0\0\0\x01Q\0"_bytes;
    auto           missing_pad = app13.subslice(0_usize, app13.len() - 1_usize);
    auto           metadata    = limediameta::Metadata::collect().unwrap();
    auto incomplete = lijpeg::Decoder::open(missing_pad, { .metadata = metadata }).unwrap_err();
    EXPECT_TRUE(incomplete.is_UnexpectedEof());
    EXPECT_EQ(incomplete.offset(), 2_usize);
    EXPECT_TRUE(metadata.bytes(limediameta::PacketKind::Iptc).is_none());

    usize position {};
    auto  failure =
        stream(app13, position, 1_usize, { .metadata = metadata }, missing_pad.len()).unwrap_err();
    EXPECT_TRUE(failure.is_Io());
    EXPECT_EQ(failure.offset(), missing_pad.len());
    EXPECT_TRUE(metadata.bytes(limediameta::PacketKind::Iptc).is_none());
}
