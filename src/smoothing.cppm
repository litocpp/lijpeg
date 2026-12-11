module lijpeg:smoothing;
import :state;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
constexpr unsigned radius   = 2;
constexpr unsigned diameter = 2 * radius + 1;
using DcWindow              = array<array<rstd::int32_t, diameter>, diameter>;
using WeightRow             = array<int, diameter>;
using Weights               = array<WeightRow, diameter>;

// The DC-only reconstruction kernels in libjpeg-turbo's jdcoefct.c.
constexpr Weights dc_weights {
    WeightRow { -2, -6, -8, -6, -2 },  WeightRow { -6, 6, 42, 6, -6 },
    WeightRow { -8, 42, 152, 42, -8 }, WeightRow { -6, 6, 42, 6, -6 },
    WeightRow { -2, -6, -8, -6, -2 },
};
constexpr Weights ac01_weights {
    WeightRow { -1, -1, 0, 1, 1 },   WeightRow { -3, 13, 0, -13, 3 },
    WeightRow { -3, 38, 0, -38, 3 }, WeightRow { -3, 13, 0, -13, 3 },
    WeightRow { -1, -1, 0, 1, 1 },
};
constexpr Weights ac02_weights {
    WeightRow { 0, 0, 0, 0, 0 },  WeightRow { 0, 2, -5, 2, 0 }, WeightRow { 1, 7, -14, 7, 1 },
    WeightRow { 0, 2, -5, 2, 0 }, WeightRow { 0, 0, 0, 0, 0 },
};
constexpr Weights ac11_weights {
    WeightRow { -1, 0, 0, 0, 1 }, WeightRow { 0, 9, 0, -9, 0 }, WeightRow { 0, 0, 0, 0, 0 },
    WeightRow { 0, -9, 0, 9, 0 }, WeightRow { 1, 0, 0, 0, -1 },
};
constexpr Weights ac03_weights {
    WeightRow { 0, 0, 0, 0, 0 },  WeightRow { 0, 1, 0, -1, 0 }, WeightRow { 0, 2, 0, -2, 0 },
    WeightRow { 0, 1, 0, -1, 0 }, WeightRow { 0, 0, 0, 0, 0 },
};
constexpr Weights ac12_weights {
    WeightRow { 0, 0, 0, 0, 0 },   WeightRow { 0, 1, -3, 1, 0 }, WeightRow { 0, 0, 0, 0, 0 },
    WeightRow { 0, -1, 3, -1, 0 }, WeightRow { 0, 0, 0, 0, 0 },
};

struct Kernel {
    const Weights& weights;
    bool           transposed = false;
};

constexpr array<Kernel, 10> kernels {
    Kernel { dc_weights },         Kernel { ac01_weights }, Kernel { ac01_weights, true },
    Kernel { ac02_weights, true }, Kernel { ac11_weights }, Kernel { ac02_weights },
    Kernel { ac03_weights },       Kernel { ac12_weights }, Kernel { ac12_weights, true },
    Kernel { ac03_weights, true },
};

auto window_coordinate(usize center, usize extent, unsigned index) noexcept -> usize {
    const auto shifted = center + usize(index);
    if (shifted < usize(radius)) return usize();
    const auto coordinate = shifted - usize(radius);
    return coordinate < extent ? coordinate : extent - usize(1);
}

void collect_dc_window(const Component& component,
                       usize            block_x,
                       usize            block_y,
                       DcWindow&        window) noexcept {
    const auto sampling  = usize(component.v);
    const auto mcu_start = block_y / sampling * sampling;
    const auto mcu_rows  = component.padded_rows / sampling;
    // Turbo uses the padded row count until the final iMCU row, where it uses
    // the number of real block rows in that group for its edge checks.
    const auto rows_in_group = mcu_start + sampling == component.padded_rows
                                   ? component.blocks_high - mcu_start
                                   : sampling;
    const auto edge_y        = mcu_start / sampling * rows_in_group + (block_y - mcu_start);
    const auto edge_height   = mcu_rows * rows_in_group;
    const auto y_bias        = block_y - edge_y;
    const auto blocks        = component.coefficients.as_Blocks().values.as_slice();
    for (unsigned y = 0; y < diameter; ++y) {
        const auto row =
            (y_bias + window_coordinate(edge_y, edge_height, y)) * component.block_stride;
        for (unsigned x = 0; x < diameter; ++x)
            window[usize(y)][usize(x)] =
                blocks[row + window_coordinate(block_x, component.blocks_wide, x)][usize()];
    }
}

auto estimate(const DcWindow& window, const Kernel& kernel, u16 dc_quant, u16 quant) noexcept
    -> rstd::int32_t {
    rstd::int64_t weighted_dc = 0;
    for (unsigned y = 0; y < diameter; ++y) {
        for (unsigned x = 0; x < diameter; ++x) {
            const auto weight = kernel.transposed ? kernel.weights[usize(x)][usize(y)]
                                                  : kernel.weights[usize(y)][usize(x)];
            weighted_dc += static_cast<rstd::int64_t>(window[usize(y)][usize(x)]) * weight;
        }
    }
    const auto numerator   = weighted_dc * dc_quant.to_primitive();
    const auto denominator = 256 * quant.to_primitive();
    const auto rounded =
        (numerator < 0 ? numerator - denominator / 2 : numerator + denominator / 2) / denominator;
    constexpr rstd::int64_t max = 2147483647;
    constexpr rstd::int64_t min = -max - 1;
    if (rounded > max) return static_cast<rstd::int32_t>(max);
    if (rounded < min) return static_cast<rstd::int32_t>(min);
    return static_cast<rstd::int32_t>(rounded);
}
} // namespace

auto smooth_dc_block(const Component& component, usize block_x, usize block_y) noexcept -> Block {
    DcWindow window;
    collect_dc_window(component, block_x, block_y, window);
    Block result {};
    for (usize index {}; index < kernels.len(); ++index) {
        const auto coefficient = usize(zigzag[index]);
        result[coefficient]    = estimate(window,
                                          kernels[index],
                                          component.quantization[usize()],
                                          component.quantization[coefficient]);
    }
    return result;
}
} // namespace lijpeg
