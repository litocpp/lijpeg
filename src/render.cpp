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
using rstd::size_t;

auto to_sample(double coefficient_result) noexcept -> u8 {
    const auto sample = coefficient_result + 128.5;
    if (sample <= 0) return u8();
    if (sample >= 255) return u8(255);
    return u8(static_cast<rstd::uint8_t>(sample));
}

auto is_dc_only_progressive(const Frame& frame) noexcept -> bool {
    if (frame.header.mode != Mode::Progressive) return false;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& progression = frame.components[usize(c)].progression;
        for (usize k(1); k < usize(64); ++k)
            if (progression[k] >= 0) return false;
    }
    return true;
}

template<typename Value>
constexpr auto has_dc_inverse() noexcept -> bool {
    using namespace liffto;
    return requires(Value dc) { inverse_dct_8x8_dc(dc); };
}

template<typename Value>
auto dc_only_sample(Value dc) noexcept -> u8 {
    using namespace liffto;
    return to_sample(inverse_dct_8x8_dc(dc).to_primitive());
}

auto has_only_dc(const Block& block) noexcept -> bool {
    if (block[usize(1)] != 0 || block[usize(8)] != 0) return false;
    using Coefficients = rstd::int32_t __attribute__((ext_vector_type(64)));
    auto coefficients  = rstd::mem::transmute<Coefficients>(block);
    [[unsafe]] { coefficients[0] = 0; }
    return __builtin_reduce_or(coefficients) == 0;
}

template<typename Value>
[[gnu::always_inline]]
inline void write_sample_row(slice<Value> row, mut_ref<u8[]> destination) noexcept {
    using Samples     = double __attribute__((ext_vector_type(8)));
    using Integers    = int __attribute__((ext_vector_type(8)));
    using Bytes       = unsigned char __attribute__((ext_vector_type(8)));
    const auto sample = [&](usize x) noexcept -> double {
        if constexpr (rstd::mtp::same_as<Value, double>)
            return row[x];
        else
            return row[x].to_primitive();
    };
    const Samples source {
        sample(usize(0)), sample(usize(1)), sample(usize(2)), sample(usize(3)),
        sample(usize(4)), sample(usize(5)), sample(usize(6)), sample(usize(7)),
    };
    // JPEG IDCT results are finite. Clamp before narrowing as in to_sample.
    const auto clamped = __builtin_elementwise_min(
        __builtin_elementwise_max(source + Samples(128.5), Samples(0.0)), Samples(255.0));
    const auto values = __builtin_convertvector(clamped, Integers);
    const auto packed = __builtin_convertvector(values, Bytes);
    const auto output = rstd::mem::transmute<array<u8, 8>>(packed);
    rstd::slice_::copy_from_slice(destination, output.as_slice());
}

template<typename Output>
[[gnu::always_inline]]
inline auto reconstruct_rows(const array<f64, 64>& coefficients, const Output& output) noexcept
    -> bool {
    using namespace liffto;
    if constexpr (requires { inverse_dct_8x8_sparse_rows(coefficients, output); })
        return inverse_dct_8x8_sparse_rows(coefficients, output);
    return false;
}

template<unsigned Size, typename Read>
constexpr auto has_reduced_inverse_from() noexcept -> bool {
    using namespace liffto;
    return requires(Read read, array<f64, Size * Size>& samples) {
        inverse_dct_8x8_reduced_from<Size>(read, samples);
    };
}

template<unsigned Size, typename Read>
void reconstruct_reduced_with(Read read, array<f64, Size * Size>& samples) noexcept {
    using namespace liffto;
    inverse_dct_8x8_reduced_from<Size>(read, samples);
}

template<unsigned Size, bool SparseRows = false>
void reconstruct_blocks(const Component&        component,
                        const ComponentSamples& geometry,
                        slice<Block>            blocks,
                        mut_ref<u8[]>           destination,
                        usize                   first_block_row,
                        usize                   block_rows,
                        bool                    smooth = false) noexcept {
    array<f64, 64>          coefficients;
    array<f64, Size * Size> samples;
    Block                   smoothed;
    const auto              width  = geometry.width.to_primitive();
    const auto              height = geometry.height.to_primitive();
    // Coefficient storage starts at first_block_row, while image edges are absolute.
    const auto block_limit = rstd::min(block_rows, component.blocks_high - first_block_row);
    for (usize block_y {}; block_y < block_limit; ++block_y) {
        const auto top       = block_y.to_primitive() * Size;
        const auto remaining = height - first_block_row.to_primitive() * Size - top;
        const auto rows      = rstd::min(remaining, size_t(Size));
        for (usize block_x {}; block_x < component.blocks_wide; ++block_x) {
            if constexpr (Size == 8) {
                if (smooth)
                    smoothed = smooth_dc_block(component, block_x, first_block_row + block_y);
            }
            const auto& block =
                Size == 8 && smooth ? smoothed : blocks[block_y * component.block_stride + block_x];
            const auto left    = block_x.to_primitive() * Size;
            const auto columns = rstd::min(width - left, size_t(Size));
            if constexpr (Size == 8 && has_dc_inverse<f64>()) {
                if (has_only_dc(block)) {
                    const auto dc     = f64(static_cast<double>(block[usize()]) *
                                            component.quantization[usize()].to_primitive());
                    const auto value  = dc_only_sample(dc);
                    const auto pixels = rstd::simd::Simd<u8, 8>::splat(value).to_array();
                    for (size_t y = 0; y < rows; ++y) {
                        rstd::slice_::copy_from_slice(
                            destination.subslice(usize((top + y) * width + left), usize(columns)),
                            pixels.as_slice().subslice(usize(), usize(columns)));
                    }
                    continue;
                }
            }
            const auto read = [&](usize k) noexcept {
                return f64(static_cast<double>(block[k]) *
                           component.quantization[k].to_primitive());
            };
            if constexpr (Size == 2 && has_reduced_inverse_from<Size, decltype(read)>()) {
                reconstruct_reduced_with<Size>(read, samples);
            } else {
                const auto used_coefficients = Size == 1 ? usize(1) : usize(64);
                for (usize k {}; k < used_coefficients; ++k) coefficients[k] = read(k);
                if constexpr (Size == 8) {
                    if constexpr (SparseRows) {
                        if (rows == 8 && columns == 8) {
                            const auto store = [&](unsigned                y,
                                                   const array<double, 8>& row) noexcept {
                                write_sample_row(row.as_slice(),
                                                 destination.subslice(
                                                     usize((top + y) * width + left), usize(8)));
                            };
                            if (reconstruct_rows(coefficients, store)) continue;
                        }
                    }
                    liffto::inverse_dct_8x8(coefficients, samples);
                } else {
                    liffto::inverse_dct_8x8_reduced<Size>(coefficients, samples);
                }
            }

            if constexpr (Size == 8) {
                if (rows == 8 && columns == 8) {
                    for (size_t y = 0; y < 8; ++y) {
                        write_sample_row(
                            samples.as_slice().subslice(usize(y * 8), usize(8)),
                            destination.subslice(usize((top + y) * width + left), usize(8)));
                    }
                    continue;
                }
            }
            for (size_t y = 0; y < rows; ++y) {
                auto row = destination.subslice(usize((top + y) * width + left), usize(columns));
                for (size_t x = 0; x < columns; ++x) {
                    row[usize(x)] = to_sample(samples[usize(y * Size + x)].to_primitive());
                }
            }
        }
    }
}

#if defined(__clang__) && defined(__linux__) && defined(__x86_64__)
[[gnu::target("avx2,no-fma")]]
void reconstruct_avx2(const Component&        component,
                      const ComponentSamples& geometry,
                      slice<Block>            blocks,
                      mut_ref<u8[]>           destination,
                      usize                   first_block_row,
                      usize                   block_rows,
                      bool                    smooth) noexcept {
    [[clang::always_inline]] reconstruct_blocks<8, true>(
        component, geometry, blocks, destination, first_block_row, block_rows, smooth);
}
#endif

template<unsigned Size>
void reconstruct(const Component&        component,
                 const ComponentSamples& geometry,
                 slice<Block>            blocks,
                 mut_ref<u8[]>           destination,
                 usize                   first_block_row,
                 usize                   block_rows,
                 bool                    smooth = false) noexcept {
#if defined(__clang__) && defined(__linux__) && defined(__x86_64__)
    if constexpr (Size == 8) {
        if (__builtin_cpu_supports("avx2")) {
            reconstruct_avx2(
                component, geometry, blocks, destination, first_block_row, block_rows, smooth);
            return;
        }
    }
#endif
    reconstruct_blocks<Size>(
        component, geometry, blocks, destination, first_block_row, block_rows, smooth);
}

auto upsampling(const Frame& frame, const ComponentSamples& plane, unsigned block_size) noexcept
    -> Upsampling {
    const auto same_h   = plane.h == frame.max_h;
    const auto same_v   = plane.v == frame.max_v;
    const auto double_h = plane.h * 2 == frame.max_h;
    const auto double_v = plane.v * 2 == frame.max_v;
    const auto narrow   = plane.width <= usize(2);
    if (same_h && same_v) return Upsampling::Direct;
    if (block_size == 8) {
        // Keep the existing full-size upsampling for fractional and uncommon layouts.
        const auto wide      = (plane.h * 3 == frame.max_h || plane.h * 4 == frame.max_h) &&
                               frame.max_v % plane.v == 0;
        const auto narrow_2x = double_h && narrow && (same_v || double_v);
        return wide || narrow_2x ? Upsampling::Replicate : Upsampling::Interpolate;
    }

    // Turbo uses context rows for 2x vertical interpolation except at 1/8 scale.
    const auto integral = frame.max_h % plane.h == 0 && frame.max_v % plane.v == 0;
    const auto fancy    = (same_h && double_v) || (double_h && ! narrow && (same_v || double_v));
    return ! integral || (block_size > 1 && fancy) ? Upsampling::Interpolate
                                                   : Upsampling::Replicate;
}

template<typename Size>
auto reduced_extent(Size extent, unsigned block_size) noexcept -> Size {
    const auto divisor = Size(8 / block_size);
    return extent / divisor + Size(extent % divisor != Size());
}

auto component_samples(const Frame& frame, const Component& component, unsigned block_size) noexcept
    -> ComponentSamples {
    auto component_size = block_size;
    // A larger component IDCT can replace an integral upsampling pass on both axes.
    while (component_size < 8 &&
           (frame.max_h * block_size) % (component.h * component_size * 2) == 0 &&
           (frame.max_v * block_size) % (component.v * component_size * 2) == 0)
        component_size *= 2;
    const auto component_scale = component_size / block_size;
    auto       plane = ComponentSamples { component_size,
                                          component.h * component_scale,
                                          component.v * component_scale,
                                          reduced_extent(component.sample_width, component_size),
                                          reduced_extent(component.sample_height, component_size) };
    plane.upsampling = upsampling(frame, plane, block_size);
    return plane;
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
auto sample_at(const Row&              read_row,
               const ComponentSamples& plane,
               const Frame&            frame,
               size_t                  x,
               size_t                  y,
               bool                    scaled) noexcept -> u8 {
    if (plane.upsampling == Upsampling::Direct) return read_row(y)[usize(x)];
    if (plane.upsampling == Upsampling::Replicate) {
        const auto row = read_row(y * plane.v / frame.max_v);
        return row[usize(x * plane.h / frame.max_h)];
    }

    const auto horizontal = axis(x, plane.h, frame.max_h, plane.width.to_primitive());
    const auto vertical   = axis(y, plane.v, frame.max_v, plane.height.to_primitive());
    auto       blend_row  = [&](size_t row) noexcept {
        const auto samples = read_row(row);
        return unsigned(samples[usize(horizontal.lower)].to_primitive()) *
                   (horizontal.denominator - horizontal.upper_weight) +
               unsigned(samples[usize(horizontal.upper)].to_primitive()) * horizontal.upper_weight;
    };
    const auto value = blend_row(vertical.lower) * (vertical.denominator - vertical.upper_weight) +
                       blend_row(vertical.upper) * vertical.upper_weight;
    const auto denominator = horizontal.denominator * vertical.denominator;
    // The fancy 2x paths use an alternating tie bias.
    const auto vertical_tie = plane.v * 2 == frame.max_v;
    const auto round_half_down =
        (plane.h == frame.max_h && vertical_tie && y % 2 == 0) ||
        (scaled && plane.h * 2 == frame.max_h &&
         (plane.v == frame.max_v ? x % 2 == 0 : vertical_tie && x % 2 == 1));
    const auto bias = round_half_down ? (denominator - 1) / 2 : denominator / 2;
    return u8(static_cast<rstd::uint8_t>((value + bias) / denominator));
}

[[gnu::always_inline]]
inline void write_rgb_pixel(mut_ref<u8[]>& output, usize& dst, u8 y, u8 cb, u8 cr) noexcept {
    const auto rgb = licolor::ycbcr601_full_range_to_rgb8(y, cb, cr);
    output[dst++]  = rgb.red;
    output[dst++]  = rgb.green;
    output[dst++]  = rgb.blue;
}

struct Chroma {
    unsigned cb;
    unsigned cr;
};

struct ChromaRows {
    slice<u8> near, far;
};

template<unsigned Shift>
[[gnu::always_inline]]
inline auto chroma_sample(ChromaRows rows, usize column) noexcept -> unsigned {
    const auto value = rows.near[column].to_primitive();
    if constexpr (Shift == 4) return 3u * value + rows.far[column].to_primitive();
    return value;
}

constexpr size_t chroma_pairs = 16;
using ChromaBytes             = rstd::simd::Simd<u8, chroma_pairs>;
using ChromaWords             = rstd::simd::Simd<u16, chroma_pairs>;

template<unsigned Shift, bool Avx2>
[[gnu::always_inline]]
inline void expand_chroma_pairs(ChromaRows    rows,
                                usize         column,
                                unsigned      even_bias,
                                mut_ref<u8[]> output) noexcept {
    constexpr usize lanes(chroma_pairs);
    const auto      three   = ChromaWords::splat(u16(3));
    const auto      samples = [&](usize offset) {
        const auto near =
            ChromaBytes::from_slice(rows.near.subslice(offset, lanes)).template cast<u16>();
        if constexpr (Shift == 4) {
            const auto far =
                ChromaBytes::from_slice(rows.far.subslice(offset, lanes)).template cast<u16>();
            return near * three + far;
        } else {
            return near;
        }
    };

    const auto left  = samples(column - usize(1));
    const auto right = samples(column);
    const auto odd   = (left * three + right + ChromaWords::splat(u16(1u << (Shift - 1))))
                           .wrapping_shr(u64(Shift));
    const auto even =
        (right * three + left + ChromaWords::splat(u16(even_bias))).wrapping_shr(u64(Shift));
    if constexpr (Avx2) {
        // On x86, the low byte holds the first phase of each pair.
        const auto pairs = odd | even.wrapping_shl(u64(8));
        using Output     = rstd::simd::Simd<u8, 2 * chroma_pairs>;
        rstd::mem::transmute<Output>(pairs).copy_to_slice(output);
    } else {
        const auto [low, high] = odd.template cast<u8>().interleave(even.template cast<u8>());
        low.copy_to_slice(output.subslice(usize(), lanes));
        high.copy_to_slice(output.subslice(lanes, lanes));
    }
}

template<typename Plane>
constexpr bool has_color_row = requires(Plane plane, mut_ref<u8[]> output) {
    licolor::ycbcr601_full_range_to_rgb8(plane, plane, plane, output);
};

template<typename Plane>
void write_color_samples(Plane luma, Plane cb, Plane cr, mut_ref<u8[]> output) noexcept {
    if constexpr (has_color_row<Plane>) {
        (void)licolor::ycbcr601_full_range_to_rgb8(luma, cb, cr, output).unwrap();
    } else {
        for (usize x {}, dst {}; x < luma.len(); ++x)
            write_rgb_pixel(output, dst, luma[x], cb[x], cr[x]);
    }
}

template<unsigned Shift, bool Avx2>
[[gnu::always_inline]]
inline void write_h2_row_impl(slice<u8>     luma,
                              ChromaRows    cb,
                              ChromaRows    cr,
                              unsigned      even_bias,
                              mut_ref<u8[]> output) noexcept {
    constexpr unsigned odd_bias     = 1u << (Shift - 1);
    const auto         chroma_width = cb.near.len();
    const auto         sample       = [&](usize column) noexcept {
        return Chroma { chroma_sample<Shift>(cb, column), chroma_sample<Shift>(cr, column) };
    };
    usize      x {}, dst {};
    const auto write = [&](unsigned cb, unsigned cr, unsigned bias) noexcept {
        write_rgb_pixel(output, dst, luma[x++], u8((cb + bias) >> Shift), u8((cr + bias) >> Shift));
    };

    auto left = sample(usize());
    // The outer pixels replicate the edge sample. Keep both interpolation axes unrounded.
    write(4 * left.cb, 4 * left.cr, even_bias);
    const auto interpolate = [](Chroma near, Chroma far) noexcept {
        return Chroma { 3 * near.cb + far.cb, 3 * near.cr + far.cr };
    };
    if constexpr (has_color_row<slice<u8>>) {
        constexpr size_t           batch_pairs = Avx2 ? 128 : 32;
        constexpr usize            batch(batch_pairs);
        array<u8, 2 * batch_pairs> blue, red;
        for (usize column(1); column < chroma_width;) {
            const auto      pairs = rstd::min(batch, chroma_width - column);
            constexpr usize lanes(chroma_pairs);
            usize           pair {};
            for (; pairs - pair >= lanes; pair += lanes) {
                const auto slot = pair * usize(2);
                expand_chroma_pairs<Shift, Avx2>(
                    cb,
                    column + pair,
                    even_bias,
                    blue.as_mut_slice().subslice(slot, lanes * usize(2)));
                expand_chroma_pairs<Shift, Avx2>(
                    cr,
                    column + pair,
                    even_bias,
                    red.as_mut_slice().subslice(slot, lanes * usize(2)));
            }
            if (pair != usize()) left = sample(column + pair - usize(1));
            for (; pair < pairs; ++pair) {
                const auto right      = sample(column + pair);
                const auto odd        = interpolate(left, right);
                const auto even       = interpolate(right, left);
                const auto slot       = pair * usize(2);
                blue[slot]            = u8((odd.cb + odd_bias) >> Shift);
                blue[slot + usize(1)] = u8((even.cb + even_bias) >> Shift);
                red[slot]             = u8((odd.cr + odd_bias) >> Shift);
                red[slot + usize(1)]  = u8((even.cr + even_bias) >> Shift);
                left                  = right;
            }
            const auto length = pairs * usize(2);
            write_color_samples(luma.subslice(x, length),
                                blue.as_slice().subslice(usize(), length),
                                red.as_slice().subslice(usize(), length),
                                output.subslice(dst, length * usize(3)));
            column += pairs;
            x += length;
            dst += length * usize(3);
        }
    } else {
        for (usize column(1); column < chroma_width; ++column) {
            const auto right = sample(column);
            const auto odd   = interpolate(left, right);
            const auto even  = interpolate(right, left);
            write(odd.cb, odd.cr, odd_bias);
            write(even.cb, even.cr, even_bias);
            left = right;
        }
    }
    if (x < luma.len()) write(4 * left.cb, 4 * left.cr, odd_bias);
}

#if defined(__clang__) && defined(__linux__) && defined(__x86_64__)
template<unsigned Shift>
[[gnu::target("avx2")]]
void write_h2_row_avx2(slice<u8>     luma,
                       ChromaRows    cb,
                       ChromaRows    cr,
                       unsigned      even_bias,
                       mut_ref<u8[]> output) noexcept {
    write_h2_row_impl<Shift, true>(luma, cb, cr, even_bias, output);
}
#endif

template<unsigned Shift>
void write_h2_row(slice<u8>     luma,
                  ChromaRows    cb,
                  ChromaRows    cr,
                  unsigned      even_bias,
                  mut_ref<u8[]> output) noexcept {
#if defined(__clang__) && defined(__linux__) && defined(__x86_64__)
    if constexpr (has_color_row<slice<u8>>) {
        if (cb.near.len() > usize(chroma_pairs) && __builtin_cpu_supports("avx2")) {
            write_h2_row_avx2<Shift>(luma, cb, cr, even_bias, output);
            return;
        }
    }
#endif
    write_h2_row_impl<Shift, false>(luma, cb, cr, even_bias, output);
}

template<typename Rows>
void write_420_row(const Rows&   rows,
                   size_t        chroma_height,
                   size_t        y,
                   mut_ref<u8[]> output) noexcept {
    const auto near_y = y / 2;
    const auto far_y =
        y % 2 != 0 ? rstd::min(near_y + 1, chroma_height - 1) : near_y - (near_y != 0);
    const auto luma    = rows(0, y);
    const auto cb_near = rows(1, near_y);
    const auto cb_far  = rows(1, far_y);
    const auto cr_near = rows(2, near_y);
    const auto cr_far  = rows(2, far_y);
    write_h2_row<4>(luma, { cb_near, cb_far }, { cr_near, cr_far }, 8, output);
}

void write_422_row(slice<u8>     luma,
                   slice<u8>     cb,
                   slice<u8>     cr,
                   mut_ref<u8[]> output,
                   bool          scaled) noexcept {
    write_h2_row<2>(luma, { cb, {} }, { cr, {} }, scaled ? 1u : 2u, output);
}

template<typename Rows>
void write_color_row(const Frame&                                   frame,
                     const array<ComponentSamples, max_components>& geometry,
                     u32                                            width,
                     size_t                                         y,
                     mut_ref<u8[]>                                  destination,
                     const Rows&                                    rows,
                     bool                                           scaled) noexcept {
    const auto color = frame.header.color;
    if (color == ColorModel::YCbCr && geometry[usize()].upsampling == Upsampling::Direct) {
        const auto& cb = geometry[usize(1)];
        const auto& cr = geometry[usize(2)];
        if (cb.upsampling == Upsampling::Direct && cr.upsampling == Upsampling::Direct) {
            write_color_samples(rows(0, y), rows(1, y), rows(2, y), destination);
            return;
        }
        const auto fancy_h2 = [&](const ComponentSamples& samples) {
            return samples.upsampling == Upsampling::Interpolate && samples.h * 2 == frame.max_h;
        };
        if (fancy_h2(cb) && fancy_h2(cr)) {
            if (cb.v == frame.max_v && cr.v == frame.max_v) {
                write_422_row(rows(0, y), rows(1, y), rows(2, y), destination, scaled);
                return;
            }
            if (! scaled && cb.v * 2 == frame.max_v && cr.v * 2 == frame.max_v) {
                write_420_row(rows, cb.height.to_primitive(), y, destination);
                return;
            }
        }
    }
    const auto ycck        = color == ColorModel::Ycck;
    const auto convert_ycc = color == ColorModel::YCbCr || ycck;
    for (size_t x = 0; x < width.to_primitive(); ++x) {
        array<u8, max_components> samples;
        for (unsigned c = 0; c < frame.count; ++c) {
            auto read_row = [&](size_t row) noexcept {
                return rows(c, row);
            };
            samples[usize(c)] = sample_at(read_row, geometry[usize(c)], frame, x, y, scaled);
        }
        if (convert_ycc) {
            auto rgb = licolor::ycbcr601_full_range_to_rgb8(
                samples[usize(0)], samples[usize(1)], samples[usize(2)]);
            if (ycck) rgb = { u8(255) - rgb.red, u8(255) - rgb.green, u8(255) - rgb.blue };
            samples[usize(0)] = rgb.red;
            samples[usize(1)] = rgb.green;
            samples[usize(2)] = rgb.blue;
        }
        for (unsigned c = 0; c < frame.count; ++c)
            destination[usize(x * frame.count + c)] = samples[usize(c)];
    }
}

auto block_rows_per_band(const Frame& frame, const Component& component) noexcept -> usize {
    return usize(frame.count == 1 ? 1u : component.v);
}

template<typename Coefficient>
void reconstruct_dc_band(const Component&   component,
                         slice<Coefficient> coefficients,
                         usize              width,
                         mut_ref<u8[]>      destination,
                         usize              first_block_row,
                         usize              block_rows) noexcept {
    array<f64, 64> transformed;
    array<f64, 1>  samples;
    const auto     quant       = component.quantization[usize()].to_primitive();
    const auto     block_limit = rstd::min(block_rows, component.blocks_high - first_block_row);
    for (usize y {}; y < block_limit; ++y) {
        auto       row   = destination.subslice(y * width, width);
        const auto input = coefficients.subslice(y * component.block_stride, width);
        for (usize x {}; x < width; ++x) {
            const auto dc = [&]() -> rstd::int32_t {
                if constexpr (rstd::mtp::same_as<Coefficient, Block>)
                    return input[x][usize()];
                else
                    return input[x];
            }();
            transformed[usize()] = f64(static_cast<double>(dc) * quant);
            liffto::inverse_dct_8x8_reduced<1>(transformed, samples);
            row[x] = to_sample(samples[usize()].to_primitive());
        }
    }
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

auto scaled_dimension(u32 size, unsigned block_size) noexcept -> u32 {
    return reduced_extent(size, block_size);
}

auto BandRenderer::prepare(const Frame& frame, unsigned block_size) noexcept -> BandRenderer {
    BandRenderer renderer;
    const auto   single_component = frame.count == 1;
    renderer.rows_per_band_       = usize(block_size * (single_component ? 1u : frame.max_v));
    renderer.width_               = scaled_dimension(frame.header.width, block_size);
    renderer.scaled_              = block_size != 8;
    renderer.needs_next_band_     = ! renderer.scaled_;
    const auto bands = single_component ? frame.components[usize(0)].blocks_high : frame.mcu_rows;
    for (unsigned c = 0; c < frame.count; ++c) {
        auto samples = component_samples(frame, frame.components[usize(c)], block_size);
        if (samples.upsampling == Upsampling::Interpolate && samples.v != frame.max_v)
            renderer.needs_next_band_ = true;
        renderer.samples_[usize(c)] = samples;
    }
    renderer.slots_ = rstd::min(usize(renderer.needs_next_band_ ? 3 : 1), bands);
    return renderer;
}

auto BandRenderer::dc_only_components(const Frame& frame) const noexcept -> DcOnlyComponents {
    DcOnlyComponents components;
    for (unsigned c = 0; c < frame.count; ++c)
        if (samples_[usize(c)].block_size == 1) components.add(c);
    return components;
}

auto BandRenderer::allocate(const Frame& frame, usize max_bytes) -> JpegResult<empty> {
    array<DecodeBuffer<u8>, max_components> planes;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component = frame.components[usize(c)];
        const auto& samples   = samples_[usize(c)];
        const auto  rows =
            slots_ * block_rows_per_band(frame, component) * usize(samples.block_size);
        auto size = samples.width.checked_mul(rows);
        if (size.is_none()) return Err(Error::LimitExceeded());
        const auto bytes = size.unwrap();
        if (bytes > max_bytes) return Err(Error::LimitExceeded());
        auto& plane = planes[usize(c)];
        plane       = DecodeBuffer<u8>(frame.working.clone());
        if (plane.try_reserve_exact(bytes).is_err()) return Err(Error::Allocation());
        plane.resize(bytes, u8());
        max_bytes -= bytes;
    }
    planes_ = rstd::move(planes);
    return Ok(empty {});
}

auto BandRenderer::make(const Frame& frame, unsigned block_size, usize max_bytes)
    -> JpegResult<BandRenderer> {
    auto renderer  = prepare(frame, block_size);
    auto allocated = renderer.allocate(frame, max_bytes);
    if (allocated.is_err()) return Err(allocated.unwrap_err());
    return Ok(rstd::move(renderer));
}

auto BandRenderer::buffer_bytes() const noexcept -> usize {
    usize bytes {};
    for (const auto& plane : planes_) bytes += plane.capacity();
    return bytes;
}

void BandRenderer::push(const Frame& frame, usize band, CoefficientSource source) noexcept {
    const auto slot = band % slots_;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component  = frame.components[usize(c)];
        const auto& samples    = samples_[usize(c)];
        const auto  block_rows = block_rows_per_band(frame, component);
        const auto  length     = block_rows * usize(samples.block_size) * samples.width;
        auto        output     = planes_[usize(c)].deref_mut().subslice(slot * length, length);
        const auto  first      = band * block_rows;
        if (component.coefficients.is_Dc()) {
            reconstruct_dc_band(component,
                                component.coefficients.as_Dc().values.as_slice(),
                                samples.width,
                                output,
                                first,
                                block_rows);
            continue;
        }
        const auto blocks = component.coefficients.as_Blocks().values.as_slice();
        const auto offset =
            source == CoefficientSource::Band ? usize() : first * component.block_stride;
        const auto input = blocks.subslice(offset, blocks.len() - offset);
        switch (samples.block_size) {
        case 1:
            reconstruct_dc_band(component, input, samples.width, output, first, block_rows);
            break;
        case 2: reconstruct<2>(component, samples, input, output, first, block_rows); break;
        case 4: reconstruct<4>(component, samples, input, output, first, block_rows); break;
        case 8:
            reconstruct<8>(component,
                           samples,
                           input,
                           output,
                           first,
                           block_rows,
                           source == CoefficientSource::SmoothedFrame);
            break;
        }
    }
}

void BandRenderer::render_row(const Frame& frame, usize y, mut_ref<u8[]> output) const noexcept {
    auto row_at = [&](unsigned c, size_t row) noexcept {
        const auto& component = frame.components[usize(c)];
        const auto& samples   = samples_[usize(c)];
        const auto  ring_rows =
            (slots_ * block_rows_per_band(frame, component) * usize(samples.block_size))
                .to_primitive();
        const auto ring_row = row % ring_rows;
        return planes_[usize(c)].as_slice().subslice(usize(ring_row) * samples.width,
                                                     samples.width);
    };
    if (frame.header.color == ColorModel::Grayscale) {
        rstd::slice_::copy_from_slice(output, row_at(0, y.to_primitive()));
        return;
    }
    write_color_row(frame, samples_, width_, y.to_primitive(), output, row_at, scaled_);
}

auto make_pixel_buffer(const Header& header, usize max_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer> {
    auto allocated = licolor::PixelBuffer::make(
        header.width, header.height, header.pixel_format(), max_bytes, rstd::move(output));
    if (allocated.is_err()) return Err(map_pixel_error(allocated.unwrap_err()));
    return Ok(allocated.unwrap());
}

auto render(const Frame& frame, usize max_output, usize max_working_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer> {
    auto allocated = make_pixel_buffer(
        frame.header, rstd::min(max_output, max_working_bytes), rstd::move(output));
    if (allocated.is_err()) return Err(allocated.unwrap_err());
    auto pixels = allocated.unwrap();
    max_working_bytes -= pixels.bytes().len();
    const auto smooth = is_dc_only_progressive(frame);
    if (frame.header.color == ColorModel::Grayscale) {
        const auto& component = frame.components[usize(0)];
        const auto  samples   = component_samples(frame, component, 8);
        reconstruct<8>(component,
                       samples,
                       component.coefficients.as_Blocks().values.as_slice(),
                       pixels.view_mut().bytes,
                       usize(),
                       component.blocks_high,
                       smooth);
        return Ok(rstd::move(pixels));
    }

    // For four or more bands, the three ring slots use less space than the full planes.
    if (frame.header.mode == Mode::Progressive && frame.mcu_rows > usize(3)) {
        auto prepared = BandRenderer::make(frame, 8, max_working_bytes);
        if (prepared.is_ok()) {
            auto       bands = prepared.unwrap();
            const auto source =
                smooth ? CoefficientSource::SmoothedFrame : CoefficientSource::Frame;
            auto  view = pixels.view_mut();
            usize next {};
            for (usize y {}; y < usize(view.height.to_primitive()); ++y) {
                const auto needed = bands.required_band(y, frame.mcu_rows);
                for (; next <= needed; ++next) bands.push(frame, next, source);
                auto row = view.bytes.subslice(y * view.stride, view.stride);
                bands.render_row(frame, y, row);
            }
            return Ok(rstd::move(pixels));
        }
    }

    array<DecodeBuffer<u8>, max_components> planes;
    array<ComponentSamples, max_components> samples;
    for (unsigned c = 0; c < frame.count; ++c) {
        const auto& component = frame.components[usize(c)];
        samples[usize(c)]     = component_samples(frame, component, 8);
        auto size             = samples[usize(c)].width.checked_mul(samples[usize(c)].height);
        if (size.is_none() || size.unwrap() > max_working_bytes) return Err(Error::LimitExceeded());
        const auto sample_count = size.unwrap();
        planes[usize(c)]        = DecodeBuffer<u8>(frame.working.clone());
        if (planes[usize(c)].try_reserve_exact(sample_count).is_err())
            return Err(Error::Allocation());
        planes[usize(c)].resize(sample_count, u8());
        max_working_bytes -= sample_count;
        reconstruct<8>(component,
                       samples[usize(c)],
                       component.coefficients.as_Blocks().values.as_slice(),
                       planes[usize(c)].deref_mut(),
                       usize(),
                       component.blocks_high,
                       smooth);
    }

    const auto row_at = [&](unsigned c, size_t row) noexcept {
        const auto width = samples[usize(c)].width;
        return planes[usize(c)].as_slice().subslice(usize(row) * width, width);
    };
    {
        auto destination = pixels.view_mut();
        for (usize y {}; y < usize(frame.header.height.to_primitive()); ++y) {
            auto row = destination.bytes.subslice(y * destination.stride, destination.stride);
            write_color_row(
                frame, samples, frame.header.width, y.to_primitive(), row, row_at, false);
        }
    }
    return Ok(rstd::move(pixels));
}
} // namespace lijpeg
