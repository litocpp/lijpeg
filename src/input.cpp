module lijpeg;
import :input;
import :types;

using namespace rstd::prelude;

namespace lijpeg
{
namespace
{
auto preferred_buffer_size(usize budget) noexcept -> usize {
    // Leave room for row buffers when the decoder has a small working limit.
    return rstd::min(budget, rstd::min(usize(4096), rstd::cmp::max(usize(2), budget / usize(4))));
}
} // namespace

auto Input::set_buffer_limit(usize limit) noexcept -> JpegResult<empty> {
    if (buffer_bytes() > limit) return Err(Error::LimitExceeded().at(position_));
    buffer_limit_ = rstd::min(limit, input_limit_);
    return Ok(empty {});
}

auto Input::available(usize count, bool read_ahead) -> JpegResult<slice<u8>> {
    if (count == usize()) return Ok(slice<u8> {});
    if (reader_.is_none()) {
        if (count > bytes_.len() - position_) return Err(Error::UnexpectedEof().at(position_));
        return Ok(bytes_.subslice(position_, count));
    }
    if (count > input_limit_ - position_ || count > buffer_limit_)
        return Err(Error::LimitExceeded().at(position_));
    if (end_ - begin_ >= count) return Ok(buffer_.as_slice().subslice(begin_, count));
    if (eof_) return Err(Error::UnexpectedEof().at(position_));

    auto capacity = rstd::cmp::max(count, preferred_buffer_size(buffer_limit_));
    if (capacity > buffer_.len()) {
        if (buffer_.try_reserve_exact(capacity - buffer_.len()).is_err())
            return Err(Error::Allocation().at(position_));
        buffer_.resize(capacity, u8());
    }
    if (begin_ != usize()) {
        end_ -= begin_;
        if (end_ != usize()) {
            auto bytes = buffer_.deref_mut();
            rstd::slice_::copy_from_slice(bytes.subslice(usize(), end_),
                                          bytes.as_ref().subslice(begin_, end_));
        }
        begin_ = usize();
    }
    while (end_ < count) {
        auto maximum = rstd::min(buffer_.len(), input_limit_ - position_);
        auto amount  = (read_ahead ? maximum : count) - end_;
        auto target  = buffer_.deref_mut().subslice(end_, amount);
        auto read    = (*reader_)->read(target);
        if (read.is_err()) {
            auto error = read.unwrap_err();
            if (error.kind() == rstd::io::ErrorKind { rstd::io::ErrorKind::Interrupted }) continue;
            return Err(Error::Io(rstd::move(error)).at(position_ + end_));
        }
        auto size = read.unwrap();
        if (size == usize()) {
            eof_ = true;
            return Err(Error::UnexpectedEof().at(position_));
        }
        if (size > amount) return Err(Error::InvalidData().at(position_ + end_));
        end_ += size;
    }
    return Ok(buffer_.as_slice().subslice(usize(), count));
}

auto Input::peek(usize ahead) -> JpegResult<u8> {
    if (ahead == usize::MAX) return Err(Error::LimitExceeded().at(position_));
    auto found = available(ahead + usize(1), true);
    if (found.is_err()) return Err(found.unwrap_err());
    return Ok(found.unwrap()[ahead]);
}

void Input::consume(usize count) noexcept {
    position_ += count;
    begin_ += count;
}

auto Input::window(usize minimum) -> JpegResult<slice<u8>> {
    auto found = available(minimum, true);
    if (found.is_err()) return Err(found.unwrap_err());
    if (reader_.is_none()) return Ok(bytes_.subslice(position_, bytes_.len() - position_));
    return Ok(buffer_.as_slice().subslice(begin_, end_ - begin_));
}

auto Input::take(usize count) -> JpegResult<slice<u8>> {
    auto found = available(count, false);
    if (found.is_ok()) consume(count);
    return found;
}

auto Input::discard(usize count) -> JpegResult<empty> {
    if (reader_.is_none()) {
        auto discarded = take(count);
        if (discarded.is_err()) return Err(discarded.unwrap_err());
        return Ok(empty {});
    }
    if (count > input_limit_ - position_ || (count != usize() && buffer_limit_ == usize()))
        return Err(Error::LimitExceeded().at(position_));
    const auto window = preferred_buffer_size(buffer_limit_);
    while (count != usize()) {
        auto amount    = rstd::min(count, window);
        auto discarded = take(amount);
        if (discarded.is_err()) return Err(discarded.unwrap_err());
        count -= amount;
    }
    return Ok(empty {});
}

auto Input::require_eof() -> JpegResult<empty> {
    if (reader_.is_none()) {
        if (position_ != bytes_.len()) return Err(Error::InvalidData().at(position_));
        return Ok(empty {});
    }
    if (begin_ != end_) return Err(Error::InvalidData().at(position_));
    if (eof_) return Ok(empty {});
    array<u8, 1> probe {};
    for (;;) {
        auto read = (*reader_)->read(probe.as_mut_slice());
        if (read.is_ok()) {
            if (read.unwrap() != usize()) return Err(Error::InvalidData().at(position_));
            eof_ = true;
            return Ok(empty {});
        }
        auto error = read.unwrap_err();
        if (error.kind() == rstd::io::ErrorKind { rstd::io::ErrorKind::Interrupted }) continue;
        return Err(Error::Io(rstd::move(error)).at(position_));
    }
}

auto next_marker(Input& input) -> JpegResult<unsigned> {
    const auto start       = input.position();
    auto       marker_byte = [&]() -> JpegResult<u8> {
        auto read = input.take(usize(1));
        if (read.is_err()) {
            auto error = read.unwrap_err();
            if (error.is_UnexpectedEof()) return Err(rstd::move(error).at(start));
            return Err(rstd::move(error));
        }
        return Ok(read.unwrap()[usize()]);
    };
    auto first = marker_byte();
    if (first.is_err()) return Err(first.unwrap_err());
    if (first.unwrap() != u8(0xff)) return Err(Error::InvalidData().at(start));
    for (;;) {
        auto next = marker_byte();
        if (next.is_err()) return Err(next.unwrap_err());
        auto code = next.unwrap().to_primitive();
        if (code == 0) return Err(Error::InvalidData().at(start));
        if (code != 0xff) return Ok(unsigned(code));
    }
}
} // namespace lijpeg
