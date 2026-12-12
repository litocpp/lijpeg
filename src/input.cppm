module lijpeg:input;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
class Input {
    slice<u8>                                                      bytes_;
    Option<Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator>> reader_;
    ::alloc::vec::Vec<u8, rstd::alloc::SharedAllocator>            buffer_;
    usize                                                          position_ {}, begin_ {}, end_ {};
    usize input_limit_ {}, buffer_limit_ {};
    bool  eof_ = false;

    auto transfer(usize count, Option<mut_ref<u8[]>> output) -> JpegResult<empty>;
    auto available(usize count, bool read_ahead) -> JpegResult<slice<u8>>;

public:
    explicit Input(slice<u8> bytes, usize position = {}): bytes_(bytes), position_(position) {}
    Input(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> reader,
          usize                                                  max_input_bytes,
          usize                                                  max_buffer_bytes,
          rstd::alloc::SharedAllocator                           working)
        : reader_(Some(rstd::move(reader))),
          buffer_(rstd::move(working)),
          input_limit_(max_input_bytes),
          buffer_limit_(rstd::min(max_input_bytes, max_buffer_bytes)) {}

    auto position() const noexcept -> usize { return position_; }
    auto buffer_bytes() const noexcept -> usize { return buffer_.capacity(); }
    auto set_buffer_limit(usize limit) noexcept -> JpegResult<empty>;
    auto peek(usize ahead = {}) -> JpegResult<u8>;
    void consume(usize count) noexcept;
    // Already available bytes, valid until the next read.
    [[gnu::always_inline]]
    inline auto buffered_window() const noexcept -> slice<u8> {
        if (reader_.is_none()) return bytes_.subslice(position_, bytes_.len() - position_);
        return buffer_.as_slice().subslice(begin_, end_ - begin_);
    }
    auto window(usize minimum) -> JpegResult<slice<u8>>;
    auto take(usize count) -> JpegResult<slice<u8>>;
    auto discard(usize count) -> JpegResult<empty> { return transfer(count, {}); }
    auto read_exact(mut_ref<u8[]> output) -> JpegResult<empty> {
        return transfer(output.len(), Some(output));
    }
    auto require_eof() -> JpegResult<empty>;
};

auto next_marker(Input& input) -> JpegResult<unsigned>;
} // namespace lijpeg
