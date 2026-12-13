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
    using Storage = Box<StreamDecoderState, rstd::alloc::SharedAllocator>;
    Option<Storage> state_;
    explicit StreamDecoder(Storage state) noexcept;

public:
    template<typename Reader>
        requires rstd::Impled<Reader, rstd::io::Read>
    static auto open(Reader                       input,
                     DecodeLimits                 limits            = {},
                     usize                        max_working_bytes = usize(256 * 1024 * 1024),
                     rstd::alloc::SharedAllocator working = {}) -> JpegResult<StreamDecoder> {
        using ReadBox = Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator>;
        auto owned    = ReadBox::try_make_in(working.clone(), rstd::move(input));
        if (owned.is_err()) return Err(Error::Allocation());
        return open(owned.unwrap(), limits, max_working_bytes, rstd::move(working));
    }

    StreamDecoder(StreamDecoder&& other) noexcept;
    auto operator=(StreamDecoder&& other) noexcept -> StreamDecoder&;
    ~StreamDecoder();

    // Takes ownership of the reader and parses through the first scan header.
    // The working limit covers retained input and row buffers. max_output_bytes limits decode().
    // account_fixed_working_bytes also charges the decoder state allocation.
    static auto open(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> input,
                     DecodeLimits                                           limits = {},
                     usize                        max_working_bytes = usize(256 * 1024 * 1024),
                     rstd::alloc::SharedAllocator working = {}) -> JpegResult<StreamDecoder>;
    auto        info() const& noexcept [[clang::lifetimebound]] -> const Header&;
    auto        info() const&& -> const Header& = delete;
    auto        supports_rows() const noexcept -> bool;
    // Enables row output. Multiple scans retain coefficients through EOI, reduced to
    // DC values and AC presence masks at eighth scale.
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
    // Materializes the frame at Scale::Full before any rows have been read.
    auto decode(rstd::alloc::SharedAllocator output = {}) && -> JpegResult<Image>;
};
} // namespace lijpeg
