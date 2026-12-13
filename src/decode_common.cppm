module lijpeg:decode_common;
import :input;
import :state;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
auto read_header(State& state, Input& input) -> JpegResult<empty>;
auto read_until_scan(State& state, Input& input, Option<usize> input_limit_without_masks = {})
    -> JpegResult<bool>;
auto latch_quantization(State& state) -> JpegResult<empty>;
auto allocate_coefficients(Frame&           frame,
                           usize            maximum,
                           bool             row_storage = false,
                           DcOnlyComponents dc_only     = {}) -> JpegResult<empty>;
auto coefficient_bytes(const Frame& frame) noexcept -> usize;
auto decode_coefficients(State& state, Input& input, Option<usize> max_working_bytes, bool dc_only)
    -> JpegResult<usize>;
auto decode_baseline_rows(State& state, Input& input, SharedAllocator output) -> JpegResult<Image>;
auto decode_frame(State&          state,
                  Input&          input,
                  Option<usize>   max_working_bytes = {},
                  SharedAllocator output            = {}) -> JpegResult<Image>;
} // namespace lijpeg
