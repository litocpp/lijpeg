module lijpeg;
import :decode_common;
import :entropy;
import :input;
import :render;
import :state;
import :stream_decoder;

using namespace rstd::prelude;

namespace lijpeg
{
struct StreamDecoderState {
    Input                input;
    State                state;
    DecodeLimits         limits;
    usize                max_working_bytes;
    Option<ScanReader>   scan;
    Option<BandRenderer> bands;
    usize                output_row {};
    unsigned             block_size          = 8;
    bool                 failed              = false;
    bool                 complete            = false;
    bool                 full_working_budget = false;

    StreamDecoderState(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> reader,
                       DecodeLimits                                           limits,
                       usize                                                  max_working_bytes,
                       SharedAllocator                                        working)
        : input(rstd::move(reader), limits.max_input_bytes, max_working_bytes, working.clone()),
          limits(limits),
          max_working_bytes(max_working_bytes) {
        state.frame.working = rstd::move(working);
    }

    auto supports_rows() const noexcept -> bool {
        return state.frame.header.mode == Mode::Baseline && state.scan.count == state.frame.count;
    }

    auto output_info() const noexcept -> Header {
        auto header   = state.frame.header;
        header.width  = scaled_dimension(header.width, block_size);
        header.height = scaled_dimension(header.height, block_size);
        return header;
    }

    auto buffer_usage() const noexcept -> BufferUsage {
        return { input.buffer_bytes(),
                 coefficient_bytes(state.frame),
                 bands.is_some() ? bands->buffer_bytes() : usize() };
    }

    auto prepare_scan() -> JpegResult<empty> {
        if (scan.is_some()) return Ok(empty {});
        auto quantization = latch_quantization(state);
        if (quantization.is_err()) return quantization;
        const auto remaining = max_working_bytes - input.buffer_bytes();
        auto       allocated = allocate_coefficients(
            state.frame, rstd::min(limits.max_coefficient_bytes, remaining), true);
        if (allocated.is_err()) return Err(rstd::move(allocated.unwrap_err()).at(input.position()));
        auto input_limit =
            input.set_buffer_limit(max_working_bytes - coefficient_bytes(state.frame));
        if (input_limit.is_err()) return input_limit;
        auto opened = ScanReader::open(state, input, true);
        if (opened.is_err()) return Err(opened.unwrap_err());
        scan = Some(opened.unwrap());
        return Ok(empty {});
    }

    auto read_row(mut_ref<u8[]> output) -> JpegResult<empty> {
        auto prepared = prepare_scan();
        if (prepared.is_err()) return prepared;
        if (bands.is_none()) {
            const auto usage = buffer_usage();
            auto       allocated =
                BandRenderer::make(state.frame,
                                   block_size,
                                   max_working_bytes - usage.input_bytes - usage.coefficient_bytes);
            if (allocated.is_err())
                return Err(rstd::move(allocated.unwrap_err()).at(input.position()));
            bands            = Some(allocated.unwrap());
            auto input_limit = input.set_buffer_limit(max_working_bytes - usage.coefficient_bytes -
                                                      bands->buffer_bytes());
            if (input_limit.is_err()) return input_limit;
        }
        const auto current = output_row / bands->rows_per_band();
        const auto required =
            rstd::min(current + usize(bands->needs_next_band() ? 1 : 0), scan->rows() - usize(1));
        while (scan->rows_read() <= required) {
            const auto band = scan->rows_read();
            auto       read = scan->read_row();
            if (read.is_err()) return read;
            bands->push(state.frame, band);
        }
        bands->render_row(state.frame, output_row, output);
        ++output_row;
        return Ok(empty {});
    }

    auto finish() -> JpegResult<empty> {
        auto prepared = prepare_scan();
        if (prepared.is_err()) return prepared;
        bands = None();
        auto input_limit =
            input.set_buffer_limit(max_working_bytes - coefficient_bytes(state.frame));
        if (input_limit.is_err()) return input_limit;
        while (scan->rows_read() < scan->rows()) {
            auto read = scan->read_row();
            if (read.is_err()) return read;
        }
        auto done = scan->finish();
        if (done.is_err()) return done;
        scan = None();
        for (unsigned c = 0; c < state.frame.count; ++c)
            state.frame.components[usize(c)].blocks = {};
        input_limit = input.set_buffer_limit(max_working_bytes);
        if (input_limit.is_err()) return input_limit;
        auto next = read_until_scan(state, input);
        if (next.is_err()) return Err(next.unwrap_err());
        if (next.unwrap()) return Err(Error::InvalidData().at(input.position()));
        if (limits.require_eof) {
            auto end = input.require_eof();
            if (end.is_err()) return end;
        }
        complete = true;
        return Ok(empty {});
    }
};

StreamDecoder::StreamDecoder(Storage state) noexcept: state_(Some(rstd::move(state))) {
}

StreamDecoder::StreamDecoder(StreamDecoder&& other) noexcept: state_(other.state_.take()) {
}

auto StreamDecoder::operator=(StreamDecoder&& other) noexcept -> StreamDecoder& {
    if (this != &other) state_ = other.state_.take();
    return *this;
}

StreamDecoder::~StreamDecoder() = default;

auto StreamDecoder::open(Box<dyn<rstd::io::Read>, rstd::alloc::SharedAllocator> input,
                         DecodeLimits                                           limits,
                         usize                                                  max_working_bytes,
                         SharedAllocator working) -> JpegResult<StreamDecoder> {
    if (limits.account_fixed_working_bytes) {
        const auto state_bytes = usize(sizeof(StreamDecoderState));
        if (state_bytes > max_working_bytes) return Err(Error::LimitExceeded());
        max_working_bytes -= state_bytes;
    }
    auto control   = working.clone();
    auto allocated = Storage::try_make_in(
        rstd::move(control), rstd::move(input), limits, max_working_bytes, rstd::move(working));
    if (allocated.is_err()) return Err(Error::Allocation());
    auto state  = allocated.unwrap();
    auto header = read_header(state->state, state->input);
    if (header.is_err()) return Err(header.unwrap_err());
    return Ok(StreamDecoder(rstd::move(state)));
}

auto StreamDecoder::info() const& noexcept -> const Header& {
    static constexpr Header empty_header {};
    return state_.is_some() ? (*state_)->state.frame.header : empty_header;
}

auto StreamDecoder::supports_rows() const noexcept -> bool {
    return state_.is_some() && (*state_)->supports_rows();
}

auto StreamDecoder::set_scale(Scale scale) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->scan.is_some())
        return Err(Error::InvalidState());
    switch (scale) {
    case Scale::Full:
    case Scale::Half:
    case Scale::Quarter:
    case Scale::Eighth: break;
    default: return Err(Error::Unsupported());
    }
    if (scale != Scale::Full && ! (*state_)->supports_rows()) return Err(Error::Unsupported());
    (*state_)->block_size = 8 / static_cast<unsigned>(scale);
    return Ok(empty {});
}

auto StreamDecoder::output_info() const noexcept -> Header {
    return state_.is_some() ? (*state_)->output_info() : Header {};
}

auto StreamDecoder::buffer_usage() const noexcept -> BufferUsage {
    return state_.is_some() ? (*state_)->buffer_usage() : BufferUsage {};
}

auto StreamDecoder::reserve_working_bytes(usize bytes) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->scan.is_some())
        return Err(Error::InvalidState());
    auto& state = **state_;
    if (bytes > state.max_working_bytes)
        return Err(Error::LimitExceeded().at(state.input.position()));
    auto limit       = state.max_working_bytes - bytes;
    auto input_limit = state.input.set_buffer_limit(limit);
    if (input_limit.is_err()) return input_limit;
    state.max_working_bytes   = limit;
    state.full_working_budget = true;
    return Ok(empty {});
}

auto StreamDecoder::read_row(mut_ref<u8[]> output) -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete)
        return Err(Error::InvalidState());
    if (! (*state_)->supports_rows()) return Err(Error::Unsupported());
    const auto header = (*state_)->output_info();
    if ((*state_)->output_row >= usize(header.height.to_primitive()))
        return Err(Error::InvalidState());
    if (output.len() !=
        usize(header.width.to_primitive()) * licolor::pixel_bytes(header.pixel_format()))
        return Err(Error::InvalidData());
    auto read = (*state_)->read_row(output);
    if (read.is_err()) (*state_)->failed = true;
    return read;
}

auto StreamDecoder::finish() -> JpegResult<empty> {
    if (state_.is_none() || (*state_)->failed) return Err(Error::InvalidState());
    if ((*state_)->complete) return Ok(empty {});
    if (! (*state_)->supports_rows()) return Err(Error::Unsupported());
    auto finished = (*state_)->finish();
    if (finished.is_err()) (*state_)->failed = true;
    return finished;
}

auto StreamDecoder::decode(SharedAllocator output) && -> JpegResult<Image> {
    if (state_.is_none() || (*state_)->failed || (*state_)->complete || (*state_)->scan.is_some())
        return Err(Error::InvalidState());
    if ((*state_)->block_size != 8) return Err(Error::Unsupported());
    auto& state    = **state_;
    state.complete = true;
    auto working = state.full_working_budget ? Some(usize(state.max_working_bytes)) : None<usize>();
    return decode_frame(state.state, state.input, state.limits, working, rstd::move(output));
}
} // namespace lijpeg
