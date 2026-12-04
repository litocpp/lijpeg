module lijpeg:decode_common;
import :input;
import :state;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
auto read_header(State& state, Input& input) -> JpegResult<empty>;
auto read_until_scan(State& state, Input& input) -> JpegResult<bool>;
auto latch_quantization(State& state) -> JpegResult<empty>;
auto allocate_coefficients(Frame& frame, usize maximum, bool row_storage = false)
    -> JpegResult<empty>;
auto decode_frame(State& state, Input& input, DecodeLimits limits) -> JpegResult<Image>;
} // namespace lijpeg
