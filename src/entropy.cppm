module lijpeg:entropy;
import :state;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
auto decode_scan(State& state, slice<u8> input) -> JpegResult<empty>;
} // namespace lijpeg
