module lijpeg:render;
import :types;
import :state;

using namespace rstd::prelude;

namespace lijpeg
{
enum class Upsampling
{
    Direct,
    Replicate,
    Interpolate
};

struct ComponentSamples {
    unsigned   block_size {}, h {}, v {};
    usize      width {}, height {};
    Upsampling upsampling = Upsampling::Direct;
};

auto scaled_dimension(u32 size, unsigned block_size) noexcept -> u32;

enum class CoefficientSource
{
    Band,
    Frame,
    SmoothedFrame
};

class BandRenderer {
    array<DecodeBuffer<u8>, max_components> planes_;
    array<ComponentSamples, max_components> samples_;
    usize                                   rows_per_band_ {};
    usize                                   slots_ {};
    u32                                     width_ {};
    bool                                    scaled_ {}, needs_next_band_ {};

public:
    static auto prepare(const Frame& frame, unsigned block_size) noexcept -> BandRenderer;
    auto        allocate(const Frame& frame, usize max_bytes) -> JpegResult<empty>;
    auto        dc_only_components(const Frame& frame) const noexcept -> DcOnlyComponents;
    auto        has_buffers() const noexcept -> bool { return ! planes_[usize()].is_empty(); }
    static auto make(const Frame& frame, unsigned block_size, usize max_bytes)
        -> JpegResult<BandRenderer>;
    auto required_band(usize row, usize bands) const noexcept -> usize {
        const auto current = row / rows_per_band_;
        return rstd::min(current + usize(needs_next_band_ ? 1 : 0), bands - usize(1));
    }
    auto buffer_bytes() const noexcept -> usize;
    void push(const Frame&      frame,
              usize             band,
              CoefficientSource source = CoefficientSource::Band) noexcept;
    void render_row(const Frame& frame, usize y, mut_ref<u8[]> output) const noexcept;
};

auto make_pixel_buffer(const Header& header, usize max_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer>;
auto render(const Frame& frame, usize max_output, usize max_working_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer>;
} // namespace lijpeg
