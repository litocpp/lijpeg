export module lijpeg:decoder;
export import :types;
import :state;

using namespace rstd::prelude;

export namespace lijpeg
{
class Decoder {
    slice<u8>    input_;
    DecodeLimits limits_;
    State        state_;
    bool         consumed_ = false;

    Decoder(slice<u8> input, DecodeLimits limits): input_(input), limits_(limits) {}

public:
    Decoder(const Decoder&)                    = delete;
    auto operator=(const Decoder&) -> Decoder& = delete;
    Decoder(Decoder&& other) noexcept;
    auto operator=(Decoder&& other) noexcept -> Decoder&;

    // Reads through the first scan header. The input must outlive decoding.
    static auto open(slice<u8> input, DecodeLimits limits = {}) -> JpegResult<Decoder>;
    auto        info() const noexcept -> const Header& { return state_.frame.header; }
    auto        decode() && -> JpegResult<Image>;
};

auto matches_signature(slice<u8> prefix) noexcept -> bool;
auto decode(slice<u8> input, DecodeLimits limits = {}) -> JpegResult<Image>;
} // namespace lijpeg
