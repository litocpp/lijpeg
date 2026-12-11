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

class BandRenderer {
    array<DecodeBuffer<u8>, max_components> planes_;
    array<ComponentSamples, max_components> samples_;
    usize                                   rows_per_band_ {};
    usize                                   slots_ {};
    u32                                     width_ {};
    bool                                    scaled_ {}, needs_next_band_ {};

public:
    static auto make(const Frame& frame, unsigned block_size, usize max_bytes)
        -> JpegResult<BandRenderer>;
    auto rows_per_band() const noexcept -> usize { return rows_per_band_; }
    auto needs_next_band() const noexcept -> bool { return needs_next_band_; }
    auto buffer_bytes() const noexcept -> usize;
    void push(const Frame& frame, usize band) noexcept;
    void render_row(const Frame& frame, usize y, mut_ref<u8[]> output) const noexcept;
};

auto make_pixel_buffer(const Header& header, usize max_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer>;
auto render(const Frame& frame, usize max_output, usize max_working_bytes, SharedAllocator output)
    -> JpegResult<licolor::PixelBuffer>;
} // namespace lijpeg
