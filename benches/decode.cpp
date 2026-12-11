#include <stddef.h>
#include <stdio.h>
#include <setjmp.h>
#include <jpeglib.h>
#include <rstd/macro.hpp>

import lijpeg;
import rstd.bench;

#include "../tests/fixtures.hpp"

using namespace rstd::prelude;
using namespace rstd::literals;
using namespace rstd::bench;

namespace
{
using lijpeg::Header;
using lijpeg::Scale;
using licolor::PixelBuffer;
using licolor::PixelFormat;

struct Workload {
    slice<u8>     input;
    Header        output;
    Option<Scale> rows;
};

auto make_pixels(const Header& header, u32 height) -> Result<PixelBuffer, String> {
    return PixelBuffer::make(header.width,
                             height,
                             header.pixel_format(),
                             lijpeg::DecodeLimits {}.max_output_bytes)
        .map_err([](licolor::PixelError) {
            return "cannot allocate output pixels"_Str;
        });
}

auto jpeg_error(const lijpeg::Error& error) -> String {
    return rstd::format("{}", error);
}

auto decode_lijpeg(const Workload& work, Option<PixelBuffer>& row) -> Result<empty, String> {
    if (row.is_none()) {
        auto image = rstd_try(lijpeg::decode(work.input).map_err(jpeg_error));
        if (image.pixels.width() != work.output.width ||
            image.pixels.height() != work.output.height ||
            image.pixels.format() != work.output.pixel_format())
            return Err("unexpected lijpeg output layout"_Str);
        rstd::hint::black_box(image.pixels.bytes());
        return Ok(empty {});
    }

    auto decoder =
        rstd_try(lijpeg::StreamDecoder::open(rstd::io::Cursor(work.input)).map_err(jpeg_error));
    rstd_try(decoder.set_scale(*work.rows).map_err(jpeg_error));
    for (u32 y {}; y < work.output.height; ++y)
        rstd_try(decoder.read_row(row->view_mut().bytes).map_err(jpeg_error));
    rstd_try(decoder.finish().map_err(jpeg_error));
    rstd::hint::black_box(row->bytes());
    return Ok(empty {});
}

class LibjpegDecoder {
    struct Error : jpeg_error_mgr {
        jmp_buf target;
        char    message[JMSG_LENGTH_MAX];
    };

    jpeg_decompress_struct codec_ {};
    Error                  error_ {};
    Option<PixelBuffer>    image_;

    static void on_error(j_common_ptr codec) {
        [[unsafe]] {
            auto& error = *static_cast<Error*>(codec->err);
            codec->err->format_message(codec, error.message);
            longjmp(error.target, 1);
        }
    }

public:
    LibjpegDecoder()                                         = default;
    LibjpegDecoder(const LibjpegDecoder&)                    = delete;
    auto operator=(const LibjpegDecoder&) -> LibjpegDecoder& = delete;
    ~LibjpegDecoder() { jpeg_destroy_decompress(&codec_); }

    auto decode(const Workload& work, Option<PixelBuffer>& row) -> Result<empty, String> {
        codec_.err        = jpeg_std_error(&error_);
        error_.error_exit = on_error;
        // Keep decoder and pixel storage outside the frame handling longjmp.
        if (setjmp(error_.target)) {
            [[unsafe]] {
                auto message = rstd::ffi::CStr::from_ptr(error_.message).to_str();
                return Err(message.is_ok() ? String::make(*message) : "libjpeg decode failed"_Str);
            }
        }

        jpeg_create_decompress(&codec_);
        [[unsafe]] {
            jpeg_mem_src(&codec_,
                         reinterpret_cast<const unsigned char*>(work.input.as_raw_ptr()),
                         work.input.len().to_primitive());
        }
        if (jpeg_read_header(&codec_, TRUE) != JPEG_HEADER_OK)
            return Err("libjpeg did not read a complete header"_Str);

        const auto format = work.output.pixel_format();
        switch (format) {
        case PixelFormat::Gray8: codec_.out_color_space = JCS_GRAYSCALE; break;
        case PixelFormat::Rgb8: codec_.out_color_space = JCS_RGB; break;
        case PixelFormat::Cmyk8: codec_.out_color_space = JCS_CMYK; break;
        default: return Err("unsupported libjpeg output format"_Str);
        }
        codec_.scale_num   = 1;
        codec_.scale_denom = static_cast<unsigned>(work.rows.is_some() ? *work.rows : Scale::Full);
        codec_.dct_method  = JDCT_ISLOW;
        codec_.do_fancy_upsampling = TRUE;

        if (! jpeg_start_decompress(&codec_)) return Err("libjpeg did not start decoding"_Str);
        if (codec_.output_width != work.output.width.to_primitive() ||
            codec_.output_height != work.output.height.to_primitive() ||
            usize(codec_.output_components) != licolor::pixel_bytes(format))
            return Err("unexpected libjpeg output layout"_Str);

        if (row.is_none()) image_ = Some(rstd_try(make_pixels(work.output, work.output.height)));
        auto&      pixels = row.is_some() ? *row : *image_;
        const auto stride = row.is_some() ? usize() : pixels.stride();
        static_assert(sizeof(JSAMPLE) == 1);
        // The verified dimensions and format fit the owned frame or the reused row.
        [[unsafe]] {
            auto* output = reinterpret_cast<JSAMPLE*>(pixels.view_mut().bytes.as_raw_ptr());
            while (codec_.output_scanline < codec_.output_height) {
                auto* scanline = output + codec_.output_scanline * stride.to_primitive();
                if (jpeg_read_scanlines(&codec_, &scanline, 1) != 1)
                    return Err("libjpeg did not read a complete scanline"_Str);
            }
        }
        if (! jpeg_finish_decompress(&codec_) || error_.num_warnings != 0)
            return Err("libjpeg did not finish decoding without warnings"_Str);
        rstd::hint::black_box(pixels.bytes());
        return Ok(empty {});
    }
};

#ifdef LIBJPEG_TURBO_VERSION
constexpr auto libjpeg_name = "libjpeg-turbo"_str;
#else
constexpr auto libjpeg_name = "libjpeg"_str;
#endif

template<typename Decode>
auto add_case(Suite&   suite,
              ref<str> dataset,
              ref<str> operation,
              ref<str> implementation,
              Workload work,
              Decode   decode) -> Result<empty, String> {
    CaseDescriptor descriptor { .id = rstd::format("{}/{}/{}", dataset, operation, implementation),
                                .suite          = "jpeg-decode"_Str,
                                .revision       = "1"_Str,
                                .implementation = String::make(implementation) };
    return suite.add_function(rstd::move(descriptor), [work, decode](Bench& bench, ref<str> name) {
        Option<PixelBuffer> row;
        if (work.rows.is_some()) {
            auto buffer = make_pixels(work.output, u32(1));
            if (buffer.is_err()) return failed(buffer.unwrap_err());
            row = Some(buffer.unwrap());
        }
        RunConfig config { .unit                = "image"_Str,
                           .bytes_per_iteration = u64(work.input.len().to_primitive()) };
        config.quantities.push(
            { "pixels"_Str,
              WorkUnit::Count,
              u64(work.output.width.to_primitive()) * u64(work.output.height.to_primitive()) });
        auto measured = bench.run_fallible(
            name,
            [&] {
                return decode(work, row);
            },
            rstd::move(config));
        return complete_measurement(rstd::move(measured), Ok(empty {}));
    });
}

auto add_comparison(Suite& suite, ref<str> name, ref<str> operation, Workload work)
    -> Result<empty, String> {
    rstd_try(add_case(suite,
                      name,
                      operation,
                      "lijpeg"_str,
                      work,
                      [](const Workload& workload, Option<PixelBuffer>& row) {
                          return decode_lijpeg(workload, row);
                      }));
    return add_case(suite,
                    name,
                    operation,
                    libjpeg_name,
                    work,
                    [](const Workload& workload, Option<PixelBuffer>& row) {
                        LibjpegDecoder decoder;
                        return decoder.decode(workload, row);
                    });
}

auto add_input(Suite& suite, ref<str> name, slice<u8> input) -> Result<empty, String> {
    if (input.len() > lijpeg::DecodeLimits {}.max_input_bytes)
        return Err(rstd::format("{}: JPEG input exceeds the decoder limit", name));
    auto decoder = rstd_try(lijpeg::StreamDecoder::open(rstd::io::Cursor(input))
                                .map_err([&](const lijpeg::Error& error) {
                                    return rstd::format("{}: {}", name, error);
                                }));
    rstd_try(add_comparison(suite, name, "frame"_str, { input, decoder.info(), None() }));
    if (decoder.supports_rows()) {
        struct RowCase {
            Scale    scale;
            ref<str> operation;
        };
        for (const auto& test : { RowCase { Scale::Full, "rows-1x"_str },
                                  RowCase { Scale::Half, "rows-1-2"_str },
                                  RowCase { Scale::Quarter, "rows-1-4"_str },
                                  RowCase { Scale::Eighth, "rows-1-8"_str } }) {
            rstd_try(decoder.set_scale(test.scale).map_err(jpeg_error));
            rstd_try(add_comparison(suite,
                                    name,
                                    test.operation,
                                    { input, decoder.output_info(), Some<Scale>(test.scale) }));
        }
    }
    return Ok(empty {});
}

auto run(RunnerOptions options, const Vec<String>& paths) -> Result<bool, String> {
    Vec<Vec<u8>> inputs;
    Suite        suite;
    if (paths.is_empty()) {
        using namespace jpeg_fixtures;
        rstd_try(add_input(suite, "gray-baseline"_str, gray_baseline));
        rstd_try(add_input(suite, "420-baseline-restart"_str, ycbcr420_restart));
        rstd_try(add_input(suite, "420-progressive"_str, ycbcr420_progressive));
    }
    for (const auto& name : paths) {
        auto path = rstd::path::PathBuf::from(name.as_str());
        inputs.push(rstd_try(rstd::fs::read(path.as_path()).map_err([&](const auto& error) {
            return rstd::format("{}: {}", name, error);
        })));
        rstd_try(add_input(suite, name.as_str(), inputs.last().unwrap()->as_slice()));
    }

    ConsoleRenderer renderer;
    for (usize i {}; i < suite.len(); ++i) renderer.include(suite.descriptor(i).id.as_str());
    auto            output = rstd::io::stdout();
    ConsoleReporter reporter { output, rstd::move(renderer) };
    auto            report = rstd_try(Runner(rstd::move(options)).run(suite, reporter));
    return Ok(report.passed());
}
} // namespace

auto main(int argc, const char* const* argv) -> int {
    [[unsafe]] { rstd::env::args_init(argc, argv); }
    RunnerOptions options;
    Vec<String>   paths;
    auto          args = rstd::env::args();
    args.next();
    while (auto arg = args.next()) {
        if (*arg == "--help"_str) {
            rstd::io::println(
                "Usage: lito -C benches bench --profile release -- [--quick] [JPEG ...]\n"
                "Uses built-in JPEGs by default. Local inputs can go in benches/data/\n"
                "and are passed as data/<file>.jpg.");
            return 0;
        }
        if (*arg == "--quick"_str)
            options.quick = true;
        else
            paths.push(arg.unwrap());
    }
    auto result = run(rstd::move(options), paths);
    if (result.is_err()) {
        rstd::io::eprintln("{}", result.unwrap_err());
        return 1;
    }
    return *result ? 0 : 1;
}
