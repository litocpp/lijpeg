module lijpeg;
import :render;
import :smoothing;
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

auto is_dc_only_progressive(const Frame& frame) noexcept -> bool {
    if (frame.header.mode != Mode::Progressive) return false;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& progression = frame.components[c].progression;
        for (usize k(1); k < usize(64); ++k)
            if (progression[k] >= 0) return false;
    }
    return true;
}

void reconstruct(const Component& component,
                 byte*            destination,
                 usize            first_block_row,
                 usize            block_rows,
                 bool             smooth) noexcept {
    array<f64, 64> coefficients;
    array<f64, 64> samples;
    Block          smoothed;
    const auto     width  = component.sample_width.to_primitive();
    const auto     height = component.sample_height.to_primitive();
    const auto     blocks = component.blocks.as_slice();
    // Coefficient storage starts at first_block_row, while image edges are absolute.
    const auto block_limit = rstd::min(block_rows, component.blocks_high - first_block_row);
    for (usize block_y {}; block_y < block_limit; ++block_y) {
        const auto top       = block_y.to_primitive() * 8;
        const auto remaining = height - first_block_row.to_primitive() * 8 - top;
        const auto rows      = remaining < 8 ? remaining : 8;
        for (usize block_x {}; block_x < component.blocks_wide; ++block_x) {
            const auto* block = &blocks[block_y * component.block_stride + block_x];
            if (smooth) {
                smoothed = smooth_dc_block(component, block_x, first_block_row + block_y);
                block    = &smoothed;
            }
            for (usize k {}; k < usize(64); ++k) {
                coefficients[k] = f64(static_cast<double>((*block)[k]) *
                                      component.quantization[k].to_primitive());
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

template<typename Row>
auto sample_at(const Row&       read_row,
               const Component& component,
               const Frame&     frame,
               size_t           x,
               size_t           y) noexcept -> u8 {
    const auto width = component.sample_width.to_primitive();
    if (component.h == frame.max_h && component.v == frame.max_v)
        return u8(static_cast<rstd::uint8_t>(read_row(y)[x]));

    // Turbo uses its generic replication path for 3x/4x horizontal expansion.
    const auto wide_ratio   = (component.h * 3 == frame.max_h || component.h * 4 == frame.max_h) &&
                              frame.max_v % component.v == 0;
    const auto narrow_plane = component.h * 2 == frame.max_h && width <= 2 &&
                              (component.v == frame.max_v || component.v * 2 == frame.max_v);
    if (wide_ratio || narrow_plane) {
        const auto* row = read_row(y * component.v / frame.max_v);
        return u8(static_cast<rstd::uint8_t>(row[x * component.h / frame.max_h]));
    }

    const auto horizontal = axis(x, component.h, frame.max_h, width);
    const auto vertical = axis(y, component.v, frame.max_v, component.sample_height.to_primitive());
    auto       blend_row = [&](size_t row) noexcept {
        const auto* samples = read_row(row);
        return static_cast<unsigned>(samples[horizontal.lower]) *
                   (horizontal.denominator - horizontal.upper_weight) +
               static_cast<unsigned>(samples[horizontal.upper]) * horizontal.upper_weight;
    };
    const auto value = blend_row(vertical.lower) * (vertical.denominator - vertical.upper_weight) +
                       blend_row(vertical.upper) * vertical.upper_weight;
    const auto denominator = horizontal.denominator * vertical.denominator;
    // Turbo's vertical-only 2x filter rounds ties down on even output rows.
    const auto round_half_down =
        component.h == frame.max_h && component.v * 2 == frame.max_v && y % 2 == 0;
    const auto bias = round_half_down ? (denominator - 1) / 2 : denominator / 2;
    return u8(static_cast<rstd::uint8_t>((value + bias) / denominator));
}

template<typename Rows>
void write_color_row(const Frame& frame, size_t y, byte* destination, const Rows& rows) noexcept {
    const auto color       = frame.header.color;
    const auto ycck        = color == ColorModel::Ycck;
    const auto convert_ycc = color == ColorModel::YCbCr || ycck;
    for (size_t x = 0; x < frame.header.width.to_primitive(); ++x) {
        u8 samples[max_components];
        for (unsigned c = 0; c < frame.count; ++c) {
            auto read_row = [&](size_t row) noexcept {
                return rows(c, row);
            };
            samples[c] = sample_at(read_row, frame.components[c], frame, x, y);
        }
        if (convert_ycc) {
            auto rgb = licolor::ycbcr601_full_range_to_rgb8(samples[0], samples[1], samples[2]);
            if (ycck) rgb = { u8(255) - rgb.red, u8(255) - rgb.green, u8(255) - rgb.blue };
            samples[0] = rgb.red;
            samples[1] = rgb.green;
            samples[2] = rgb.blue;
        }
        for (unsigned c = 0; c < frame.count; ++c)
            *destination++ = static_cast<byte>(samples[c].to_primitive());
    }
}

auto block_rows_per_band(const Frame& frame, const Component& component) noexcept -> usize {
    return usize(frame.count == 1 ? 1u : component.v);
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

auto BandRenderer::make(const Frame& frame, usize max_bytes) -> JpegResult<BandRenderer> {
    BandRenderer renderer;
    const auto   single_component = frame.count == 1;
    renderer.rows_per_band_       = usize(8 * (single_component ? 1u : frame.max_v));
    const auto bands = single_component ? frame.components[0].blocks_high : frame.mcu_rows;
    renderer.slots_  = rstd::min(usize(3), bands);
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component = frame.components[c];
        const auto  rows      = renderer.slots_ * block_rows_per_band(frame, component) * usize(8);
        auto        size      = component.sample_width.checked_mul(rows);
        if (size.is_none()) return Err(Error::LimitExceeded());
        const auto bytes = size.unwrap();
        if (bytes > max_bytes) return Err(Error::LimitExceeded());
        auto& plane = renderer.planes_[c];
        if (plane.try_reserve_exact(bytes).is_err()) return Err(Error::Allocation());
        plane.resize(bytes, u8());
        max_bytes -= bytes;
    }
    return Ok(rstd::move(renderer));
}

auto BandRenderer::buffer_bytes() const noexcept -> usize {
    usize bytes {};
    for (const auto& plane : planes_) bytes += plane.capacity();
    return bytes;
}

void BandRenderer::push(const Frame& frame, usize band) noexcept {
    const auto slot = band % slots_;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component  = frame.components[c];
        const auto  block_rows = block_rows_per_band(frame, component);
        const auto  offset     = slot * block_rows * usize(8) * component.sample_width;
        reconstruct(component,
                    planes_[c].as_mut_slice().as_raw_ptr() + offset.to_primitive(),
                    band * block_rows,
                    block_rows,
                    false);
    }
}

void BandRenderer::render_row(const Frame& frame, usize y, mut_ref<u8[]> output) const noexcept {
    auto row_at = [&](unsigned c, size_t row) noexcept {
        const auto& component = frame.components[c];
        const auto  ring_rows =
            (slots_ * block_rows_per_band(frame, component) * usize(8)).to_primitive();
        const auto ring_row = row % ring_rows;
        return planes_[c].as_slice().as_raw_ptr() +
               ring_row * component.sample_width.to_primitive();
    };
    if (frame.header.color == ColorModel::Grayscale) {
        rstd::mem::memcpy(
            output.as_raw_ptr(), row_at(0, y.to_primitive()), frame.components[0].sample_width);
        return;
    }
    write_color_row(frame, y.to_primitive(), output.as_raw_ptr(), row_at);
}

auto render(const Frame& frame, usize max_output) -> JpegResult<licolor::PixelBuffer> {
    auto allocated = licolor::PixelBuffer::make(
        frame.header.width, frame.header.height, frame.header.pixel_format(), max_output);
    if (allocated.is_err()) return Err(map_pixel_error(allocated.unwrap_err()));
    auto       pixels      = allocated.unwrap();
    auto*      destination = pixels.bytes_mut().as_raw_ptr();
    const auto smooth      = is_dc_only_progressive(frame);
    if (frame.header.color == ColorModel::Grayscale) {
        const auto& component = frame.components[0];
        reconstruct(component, destination, usize(), component.blocks_high, smooth);
        return Ok(rstd::move(pixels));
    }

    Vec<u8>     planes[max_components];
    const byte* data[max_components];
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component = frame.components[c];
        auto        size      = component.sample_width.checked_mul(component.sample_height);
        if (size.is_none()) return Err(Error::LimitExceeded());
        const auto sample_count = size.unwrap();
        if (planes[c].try_reserve_exact(sample_count).is_err()) return Err(Error::Allocation());
        planes[c].resize(sample_count, u8());
        auto* plane = planes[c].as_mut_slice().as_raw_ptr();
        reconstruct(component, plane, usize(), component.blocks_high, smooth);
        data[c] = plane;
    }

    const auto stride = pixels.stride().to_primitive();
    auto       row_at = [&](unsigned c, size_t row) noexcept {
        return data[c] + row * frame.components[c].sample_width.to_primitive();
    };
    for (size_t y = 0; y < frame.header.height.to_primitive(); ++y) {
        write_color_row(frame, y, destination + y * stride, row_at);
    }
    return Ok(rstd::move(pixels));
}
} // namespace lijpeg
