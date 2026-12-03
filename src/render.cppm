module lijpeg:render;
import :types;
import :state;

using namespace rstd::prelude;

namespace lijpeg
{
auto render(const Frame& frame, usize max_output) -> JpegResult<licolor::PixelBuffer>;
}
