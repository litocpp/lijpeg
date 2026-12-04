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

class StreamDecoder {
    StreamDecoderState* state_;
    explicit StreamDecoder(StreamDecoderState* state) noexcept: state_(state) {}

public:
    StreamDecoder(StreamDecoder&& other) noexcept;
    auto operator=(StreamDecoder&& other) noexcept -> StreamDecoder&;
    ~StreamDecoder();

    // Takes ownership of the reader and parses through the first scan header.
    // The working limit covers retained input and row buffers. max_output_bytes limits decode().
    static auto open(Box<dyn<rstd::io::Read>> input,
                     DecodeLimits             limits            = {},
                     usize                    max_working_bytes = usize(256 * 1024 * 1024))
        -> JpegResult<StreamDecoder>;
    auto info() const& noexcept [[clang::lifetimebound]] -> const Header&;
    auto info() const&& -> const Header& = delete;
    auto supports_rows() const noexcept -> bool;
    // Byte capacities currently retained by this row session, excluding caller output.
    auto buffer_usage() const noexcept -> BufferUsage;
    auto read_row(mut_ref<u8[]> output) -> JpegResult<empty>;
    // Verifies remaining scan data and markers through EOI in a row session.
    auto finish() -> JpegResult<empty>;
    // Uses full-frame coefficient reconstruction before any rows have been read.
    auto decode() && -> JpegResult<Image>;
};
} // namespace lijpeg
