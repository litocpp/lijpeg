module;
#include <rstd/enum.hpp>
export module lijpeg:types;
export import rstd;
export import licolor;
export import limediameta;

using namespace rstd::prelude;

export namespace lijpeg
{
class Error {
    RSTD_ENUM(Error,
              (InvalidData),
              (UnexpectedEof),
              (Unsupported),
              (LimitExceeded),
              (Allocation),
              (InvalidState),
              (Io, (rstd::io::Error cause;)))

private:
    usize offset_ {};

public:
    constexpr auto offset() const noexcept -> usize { return offset_; }
    constexpr auto at(usize offset) && noexcept -> Error {
        offset_ = offset;
        return rstd::move(*this);
    }
};

template<typename T>
using JpegResult = Result<T, Error>;

enum class Mode
{
    Baseline,
    Progressive,
    ExtendedSequential
};

enum class ColorModel
{
    Grayscale,
    YCbCr,
    Rgb,
    Cmyk,
    Ycck
};

struct Header {
    u32        width {};
    u32        height {};
    Mode       mode  = Mode::Baseline;
    ColorModel color = ColorModel::Grayscale;
    // Adobe APP14 signals inverted values in the decoded CMYK output.
    bool cmyk_inverted   = false;
    bool has_icc_profile = false;

    auto pixel_format() const noexcept -> licolor::PixelFormat {
        if (color == ColorModel::Grayscale) return licolor::PixelFormat::Gray8;
        if (color == ColorModel::Cmyk || color == ColorModel::Ycck)
            return licolor::PixelFormat::Cmyk8;
        return licolor::PixelFormat::Rgb8;
    }
};

struct Image {
    Header               header;
    licolor::PixelBuffer pixels;
};

struct DecodeLimits {
    usize                 max_input_bytes { 256 * 1024 * 1024 };
    usize                 max_coefficient_bytes { 256 * 1024 * 1024 };
    usize                 max_output_bytes { 256 * 1024 * 1024 };
    bool                  require_eof                 = false;
    bool                  account_fixed_working_bytes = false;
    limediameta::Metadata metadata {};
};
} // namespace lijpeg

export namespace rstd
{
template<>
struct Impl<fmt::Display, lijpeg::Error> : ImplBase<lijpeg::Error> {
    auto fmt(fmt::Formatter& f) const -> bool {
        using namespace rstd::literals;
        const auto& error = this->self();
        auto        write = [&](ref<str> label) {
            return f.write_fmt(fmt::Arguments::make("JPEG error {} at {}", label, error.offset()));
        };
        RSTD_MATCH(error) {
            RSTD_CASE(InvalidData) {
                return write("invalid data"_str);
            }
            RSTD_CASE(UnexpectedEof) {
                return write("unexpected end of input"_str);
            }
            RSTD_CASE(Unsupported) {
                return write("unsupported JPEG feature"_str);
            }
            RSTD_CASE(LimitExceeded) {
                return write("resource limit exceeded"_str);
            }
            RSTD_CASE(Allocation) {
                return write("allocation failed"_str);
            }
            RSTD_CASE(InvalidState) {
                return write("invalid decoder state"_str);
            }
            RSTD_CASE(Io, cause) {
                return write("I/O failed"_str) && f.write_fmt(fmt::Arguments::make(": {}", cause));
            }
        }
        return false;
    }
};
template<>
struct Impl<fmt::Debug, lijpeg::Error> : Impl<fmt::Display, lijpeg::Error> {};
template<>
struct Impl<error::Error, lijpeg::Error> : DefaultInImpl<error::Error, lijpeg::Error> {
    auto source() const noexcept -> Option<error::ErrorRef> {
        RSTD_MATCH(this->self()) {
            RSTD_CASE(Io, cause) {
                return Some(dyn<error::Error>::from_ref(cause));
            }
        default: return None();
        }
    }
};
} // namespace rstd
