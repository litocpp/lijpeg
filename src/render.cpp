module lijpeg;
import :render;
import :state;
import :types;
import liffto;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
using rstd::byte;
using rstd::size_t;

auto to_sample(double coefficient_result) noexcept -> byte {
    const auto sample = coefficient_result + 128.5;
    if (sample <= 0) return static_cast<byte>(0);
    if (sample >= 255) return static_cast<byte>(255);
    return static_cast<byte>(sample);
}

void reconstruct(const Component& component, byte* destination) noexcept {
    array<f64, 64> coefficients;
    array<f64, 64> samples;
    const auto     width  = component.sample_width.to_primitive();
    const auto     height = component.sample_height.to_primitive();
    const auto     blocks = component.blocks.as_slice();
    for (usize block_y {}; block_y < component.blocks_high; ++block_y) {
        const auto top  = block_y.to_primitive() * 8;
        const auto rows = height - top < 8 ? height - top : 8;
        for (usize block_x {}; block_x < component.blocks_wide; ++block_x) {
            const auto& block = blocks[block_y * component.block_stride + block_x];
            for (usize k {}; k < usize(64); ++k) {
                coefficients[k] =
                    f64(static_cast<double>(block[k]) * component.quantization[k].to_primitive());
            }
            liffto::inverse_dct_8x8(coefficients, samples);

            const auto left    = block_x.to_primitive() * 8;
            const auto columns = width - left < 8 ? width - left : 8;
            for (size_t y = 0; y < rows; ++y) {
                auto* row = destination + (top + y) * width + left;
                for (size_t x = 0; x < columns; ++x) {
                    row[x] = to_sample(samples[usize(y * 8 + x)].to_primitive());
                }
            }
        }
    }
}

struct SampleAxis {
    size_t   lower;
    size_t   upper;
    unsigned upper_weight;
    unsigned denominator;
};

auto axis(size_t pixel, unsigned sampling, unsigned max_sampling, size_t extent) noexcept
    -> SampleAxis {
    if (sampling == max_sampling) return { pixel, pixel, 0, 1 };
    // Match output pixel centers to the component's sample centers.
    const auto scaled = (2 * pixel + 1) * sampling;
    if (scaled <= max_sampling) return { 0, 0, 0, 1 };
    const auto denominator  = 2 * max_sampling;
    const auto displacement = scaled - max_sampling;
    const auto lower        = displacement / denominator;
    if (lower >= extent - 1) return { extent - 1, extent - 1, 0, 1 };
    return { lower, lower + 1, static_cast<unsigned>(displacement % denominator), denominator };
}

auto sample_at(const byte*      plane,
               const Component& component,
               const Frame&     frame,
               size_t           x,
               size_t           y) noexcept -> u8 {
    const auto width = component.sample_width.to_primitive();
    if (component.h == frame.max_h && component.v == frame.max_v)
        return u8(static_cast<rstd::uint8_t>(plane[y * width + x]));

    // Libjpeg replicates samples on the 2x horizontal path for very narrow planes.
    if (component.h * 2 == frame.max_h && width <= 2 &&
        (component.v == frame.max_v || component.v * 2 == frame.max_v)) {
        const auto nearest = (y * component.v / frame.max_v) * width + x / 2;
        return u8(static_cast<rstd::uint8_t>(plane[nearest]));
    }

    const auto horizontal = axis(x, component.h, frame.max_h, width);
    const auto vertical = axis(y, component.v, frame.max_v, component.sample_height.to_primitive());
    auto       blend_row = [&](size_t row) noexcept {
        const auto* samples = plane + row * width;
        return static_cast<unsigned>(samples[horizontal.lower]) *
                   (horizontal.denominator - horizontal.upper_weight) +
               static_cast<unsigned>(samples[horizontal.upper]) * horizontal.upper_weight;
    };
    const auto value = blend_row(vertical.lower) * (vertical.denominator - vertical.upper_weight) +
                       blend_row(vertical.upper) * vertical.upper_weight;
    const auto denominator = horizontal.denominator * vertical.denominator;
    return u8(static_cast<rstd::uint8_t>((value + denominator / 2) / denominator));
}

auto map_pixel_error(licolor::PixelError error) -> Error {
    switch (error) {
    case licolor::PixelError::LimitExceeded: return Error::LimitExceeded();
    case licolor::PixelError::Allocation: return Error::Allocation();
    case licolor::PixelError::InvalidDimensions:
    case licolor::PixelError::InvalidFormat: return Error::InvalidData();
    }
    return Error::InvalidData();
}
} // namespace

auto render(const Frame& frame, usize max_output) -> JpegResult<licolor::PixelBuffer> {
    const auto gray = frame.header.color == ColorModel::Grayscale;
    auto       allocated =
        licolor::PixelBuffer::make(frame.header.width,
                                   frame.header.height,
                                   gray ? licolor::PixelFormat::Gray8 : licolor::PixelFormat::Rgb8,
                                   max_output);
    if (allocated.is_err()) return Err(map_pixel_error(allocated.unwrap_err()));
    auto  pixels      = allocated.unwrap();
    auto* destination = pixels.bytes_mut().as_raw_ptr();
    if (gray) {
        reconstruct(frame.components[0], destination);
        return Ok(rstd::move(pixels));
    }

    Vec<u8>     planes[3];
    const byte* data[3];
    for (unsigned c = 0; c < 3; ++c) {
        const auto& component = frame.components[c];
        auto        size      = component.sample_width.checked_mul(component.sample_height);
        if (size.is_none()) return Err(Error::LimitExceeded());
        const auto sample_count = size.unwrap();
        if (planes[c].try_reserve_exact(sample_count).is_err()) return Err(Error::Allocation());
        planes[c].resize(sample_count, u8());
        auto* plane = planes[c].as_mut_slice().as_raw_ptr();
        reconstruct(component, plane);
        data[c] = plane;
    }

    for (size_t y = 0; y < frame.header.height.to_primitive(); ++y) {
        for (size_t x = 0; x < frame.header.width.to_primitive(); ++x) {
            const auto first  = sample_at(data[0], frame.components[0], frame, x, y);
            const auto second = sample_at(data[1], frame.components[1], frame, x, y);
            const auto third  = sample_at(data[2], frame.components[2], frame, x, y);
            const auto rgb    = frame.header.color == ColorModel::YCbCr
                                    ? licolor::ycbcr601_full_range_to_rgb8(first, second, third)
                                    : licolor::Rgb8 { first, second, third };
            *destination++    = static_cast<byte>(rgb.red.to_primitive());
            *destination++    = static_cast<byte>(rgb.green.to_primitive());
            *destination++    = static_cast<byte>(rgb.blue.to_primitive());
        }
    }
    return Ok(rstd::move(pixels));
}
} // namespace lijpeg
