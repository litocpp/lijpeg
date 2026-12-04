module lijpeg:render;
import :types;
import :state;

using namespace rstd::prelude;

namespace lijpeg
{
class BandRenderer {
    Vec<u8> planes_[max_components];
    usize   rows_per_band_ {};
    usize   slots_ {};

public:
    static auto make(const Frame& frame, usize max_bytes) -> JpegResult<BandRenderer>;
    auto        rows_per_band() const noexcept -> usize { return rows_per_band_; }
    auto        buffer_bytes() const noexcept -> usize;
    void        push(const Frame& frame, usize band) noexcept;
    void        render_row(const Frame& frame, usize y, mut_ref<u8[]> output) const noexcept;
};

auto render(const Frame& frame, usize max_output) -> JpegResult<licolor::PixelBuffer>;
} // namespace lijpeg
