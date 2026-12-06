export module lijpeg:stream_decoder;
export import :types;

using namespace rstd::prelude;

namespace lijpeg
{
struct StreamDecoderState;
}

export namespace lijpeg
{
struct BufferUsage {
    usize input_bytes {};
    usize coefficient_bytes {};
    usize sample_bytes {};
};

enum class Scale
{
    Full    = 1,
    Half    = 2,
    Quarter = 4,
    Eighth  = 8
};

class StreamDecoder {
    Option<Box<StreamDecoderState>> state_;
    explicit StreamDecoder(Box<StreamDecoderState> state) noexcept;

public:
    StreamDecoder(StreamDecoder&& other) noexcept;
    auto operator=(StreamDecoder&& other) noexcept -> StreamDecoder&;
    ~StreamDecoder();

    // Takes ownership of the reader and parses through the first scan header.
    // The working limit covers retained input and row buffers. max_output_bytes limits decode().
    // account_fixed_working_bytes also charges the decoder state allocation.
    static auto open(Box<dyn<rstd::io::Read>> input,
                     DecodeLimits             limits            = {},
                     usize                    max_working_bytes = usize(256 * 1024 * 1024))
        -> JpegResult<StreamDecoder>;
    auto info() const& noexcept [[clang::lifetimebound]] -> const Header&;
    auto info() const&& -> const Header& = delete;
    auto supports_rows() const noexcept -> bool;
    // Configures single-scan baseline row output before decoding starts.
    auto set_scale(Scale scale) -> JpegResult<empty>;
    // Scaled row dimensions round up. info() retains the encoded dimensions.
    auto output_info() const noexcept -> Header;
    // Byte capacities currently retained by this row session, excluding caller output.
    auto buffer_usage() const noexcept -> BufferUsage;
    // Deducts caller-owned buffers before reading pixels and applies the remaining limit to full decode.
    auto reserve_working_bytes(usize bytes) -> JpegResult<empty>;
    auto read_row(mut_ref<u8[]> output) -> JpegResult<empty>;
    // Verifies remaining scan data and markers through EOI in a row session.
    auto finish() -> JpegResult<empty>;
    // Uses full-frame coefficient reconstruction with Scale::Full before reading rows.
    auto decode() && -> JpegResult<Image>;
};
} // namespace lijpeg
